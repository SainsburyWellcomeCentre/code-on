"""Real OpenSSH against a user-level sshd on 127.0.0.1: ssh and slurm targets, jump chains,
tunnels through the ControlMaster, and recovery when the connection drops. No root needed."""
import json
import shutil
import subprocess
import time

import httpx
import pytest

from conftest import TESTS, fake_engine_command

FAKE_SLURM = TESTS / "fake_slurm"


def ssh_config_with_aliases(sshd, tmp_path) -> str:
    """Alias host names so code-on treats 127.0.0.1 as a remote machine."""
    cfg = tmp_path / "ssh_config"
    cfg.write_text(f"""
Host fakeremote fakejump fakegw
  HostName 127.0.0.1
  Port {sshd['port']}
  HostKeyAlias fake-sshd
Host *
  IdentityFile {sshd['dir']}/client_key
  IdentitiesOnly yes
  UserKnownHostsFile {tmp_path}/known_hosts
  StrictHostKeyChecking yes
  PasswordAuthentication no
  KbdInteractiveAuthentication no
""")
    pub = (sshd["dir"] / "host_key.pub").read_text().split()
    (tmp_path / "known_hosts").write_text(f"fake-sshd {pub[0]} {pub[1]}\n")
    return str(cfg)


def profile(models_dir, tmp_path, cfg, *, kind="ssh", jumps="[]", chain="direct", auth="key", extra=""):
    return f'''
type = "{kind}"
[access]
host = "{'fakegw' if kind == 'slurm' else 'fakeremote'}"
jump_hosts = {jumps}
chain = "{chain}"
auth = "{auth}"
ssh_config = "{cfg}"
[paths]
model_dir = "{models_dir}"
run_dir = "{tmp_path}/remote-run"
env_root = "{tmp_path}/envs"
env_fallback = "{tmp_path}/fallback-envs"  # the sshd logs in as you: never default to the real ~/python_envs
[engine]
name = "custom"
command = {fake_engine_command(tmp_path / "engine.jsonl")}
fixed_context = 32768
{extra}
'''


def ask(base, token):
    return httpx.post(f"{base}/v1/messages", headers={"x-api-key": token},
                      json={"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]},
                      timeout=60)


@pytest.fixture
def ssh_setup(code_on, models_dir, tmp_path, sshd):
    code_on("setup", "--defaults")
    return ssh_config_with_aliases(sshd, tmp_path)


@pytest.mark.parametrize("jumps,chain", [("[]", "direct"), ('["fakejump"]', "proxyjump"), ('["fakejump"]', "proxycommand")])
def test_ssh_target_through_chain(code_on, models_dir, tmp_path, ssh_setup, jumps, chain):
    if chain == "proxycommand" and not shutil.which("nc"):
        pytest.skip("nc not installed")
    code_on.write_profile("box", profile(models_dir, tmp_path, ssh_setup, jumps=jumps, chain=chain))
    r = code_on("up", "box", "-m", "qwen3-tiny")
    assert "ready: Qwen3-Tiny" in r.stdout
    st = code_on.status()
    assert st["kind"] == "ssh" and st["state"] == "ready"
    base, token = code_on.gateway()
    r = ask(base, token)
    assert r.status_code == 200 and "Hello from qwen3-tiny" in r.text   # through the -L tunnel
    code_on("switch", "llama-3-mini", "--no-wait")
    code_on.wait_state("ready")
    assert "Hello from llama-3-mini" in ask(base, token).text
    code_on("down")
    state = json.loads((tmp_path / "remote-run" / "sessions" / f"{st['session']}.state.json").read_text())
    assert state["state"] == "stopped"


def test_connection_drop_needs_auth_then_recovers(code_on, models_dir, tmp_path, ssh_setup):
    code_on.write_profile("box", profile(models_dir, tmp_path, ssh_setup, auth="prompt"))
    code_on("up", "box", "-m", "qwen3-tiny")  # key auth works without a terminal here
    base, token = code_on.gateway()
    assert ask(base, token).status_code == 200
    # Drop the shared connection, as a laptop sleep would
    from code_on import paths
    import os
    env_home = code_on.env["CODE_ON_HOME"]
    os.environ["CODE_ON_HOME"] = env_home
    try:
        ctl = paths.ssh_control_dir() / "box.sock"
    finally:
        del os.environ["CODE_ON_HOME"]
    subprocess.run(["ssh", "-o", f"ControlPath={ctl}", "-O", "exit", "fakeremote"], capture_output=True)
    st = code_on.wait_state("needs-auth", timeout=40)
    assert "code-on auth box" in st["error"]
    r = ask(base, token)
    assert r.status_code == 503 and "code-on auth box" in r.json()["error"]["message"]
    code_on("auth", "box")
    code_on.wait_state("ready", timeout=40)
    assert ask(base, token).status_code == 200


def test_slurm_target_with_fake_scheduler(code_on, models_dir, tmp_path, ssh_setup):
    state = FAKE_SLURM / "state"
    shutil.rmtree(state, ignore_errors=True)
    extra = f'''
[target]
path_prefix = "{FAKE_SLURM}"
bind = "127.0.0.1"
[slurm]
cpus = 4
mem_gb = 16
walltime = "0:30:00"
[[slurm.gpu_types]]
gres = "tiny_gpu"
vram_gb = 10
compute_cap = "8.9"
partitions = ["gpu"]
'''
    code_on.write_profile("cluster", profile(models_dir, tmp_path, ssh_setup, kind="slurm",
                                             jumps='["fakejump"]', chain="proxyjump", extra=extra))
    state.mkdir(parents=True)
    (state / "pending").touch()   # job waits in the queue first
    code_on("up", "cluster", "-m", "qwen3-tiny", "--no-wait")
    st = code_on.wait_state("queued", timeout=20)
    job = st["job"]
    assert st["detail"] == "Priority" and st["start"] == "2099-01-01T12:00:00"
    assert "queued: other jobs are ahead of it" in code_on("status").stdout
    assert st["gpu_type"] == "tiny_gpu" and st["partition"] == "gpu"
    args = (state / f"{job}.args").read_text()
    script = (state / f"{job}.script").read_text()
    assert "--parsable" in args
    assert "#SBATCH --gres=gpu:tiny_gpu:1" in script and "#SBATCH --time=0:30:00" in script
    (state / "pending").unlink()
    st = code_on.wait_state("ready", timeout=40)
    assert st["host"] == "127.0.0.1"
    base, token = code_on.gateway()
    assert "Hello from qwen3-tiny" in ask(base, token).text
    # Switching within the same allocation: no new job
    code_on("switch", "llama-3-mini", "--no-wait")
    st = code_on.wait_state("ready", timeout=40)
    assert st["job"] == job and "Hello from llama-3-mini" in ask(base, token).text
    code_on("down")
    assert job in (state / "cancelled").read_text()
    time.sleep(1)
    r = subprocess.run([str(FAKE_SLURM / "squeue"), "-h", "-j", job, "-o", "%T"], capture_output=True, text=True)
    assert r.stdout.strip() == ""


def test_doctor_over_ssh(code_on, models_dir, tmp_path, ssh_setup):
    code_on.write_profile("box", profile(models_dir, tmp_path, ssh_setup, jumps='["fakejump"]', chain="proxyjump"))
    r = code_on("doctor", "box", check=False)
    assert "login" in r.stdout and "fakejump → fakeremote" in r.stdout
    assert "2 found" in r.stdout


def test_route_auto_skips_the_gateway_when_host_answers(code_on, models_dir, tmp_path, ssh_setup):
    """On the office network or VPN the workstation answers directly, so the gateway isn't used."""
    text = profile(models_dir, tmp_path, ssh_setup, jumps='["fakejump"]', chain="proxyjump")
    code_on.write_profile("box", text.replace('chain = "proxyjump"', 'chain = "proxyjump"\nroute = "auto"'))
    r = code_on("doctor", "box", check=False)
    assert "fakejump" not in r.stdout.split("login", 1)[1].splitlines()[0]
    assert "fakeremote (route = auto)" in r.stdout


def test_uninstall_cleans_an_ssh_target(code_on, models_dir, tmp_path, ssh_setup):
    envs = tmp_path / "envs"
    (envs / "code-on-vllm-20261112-0000" / "bin").mkdir(parents=True)
    (envs / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    (envs / "someone-elses-env").mkdir()
    code_on.write_profile("box", profile(models_dir, tmp_path, ssh_setup, jumps='["fakejump"]', chain="proxyjump"))
    code_on("up", "box", "-m", "qwen3-tiny")
    r = code_on("uninstall", "--target", "box", "--keep-program", "-y")
    assert "box:" in r.stdout and "removed" in r.stdout, r.stdout + r.stderr
    assert not (envs / "code-on-vllm").exists() and (envs / "someone-elses-env").is_dir()
    assert not (tmp_path / "remote-run").exists() and not code_on.home.exists()


def test_uninstall_cancels_leftover_code_on_jobs(code_on, models_dir, tmp_path, ssh_setup):
    state = FAKE_SLURM / "state"
    shutil.rmtree(state, ignore_errors=True)
    state.mkdir(parents=True)
    extra = f'''
[target]
path_prefix = "{FAKE_SLURM}"
[[slurm.gpu_types]]
gres = "tiny_gpu"
vram_gb = 10
compute_cap = "8.9"
partitions = ["gpu"]
'''
    code_on.write_profile("cluster", profile(models_dir, tmp_path, ssh_setup, kind="slurm",
                                             jumps='["fakejump"]', chain="proxyjump", extra=extra))
    job = tmp_path / "orphan.sbatch"
    job.write_text("#!/bin/bash\n#SBATCH --job-name=code-on-orphan\nsleep 60\n")
    other = tmp_path / "mine.sbatch"
    other.write_text("#!/bin/bash\n#SBATCH --job-name=my-analysis\nsleep 60\n")
    orphan = subprocess.run([str(FAKE_SLURM / "sbatch"), str(job)], capture_output=True, text=True).stdout.strip()
    mine = subprocess.run([str(FAKE_SLURM / "sbatch"), str(other)], capture_output=True, text=True).stdout.strip()
    try:
        r = code_on("uninstall", "--target", "cluster", "--keep-program", "--dry-run")
        assert f"would cancel job {orphan}" in r.stdout and mine not in r.stdout.split("would cancel")[-1]
        r = code_on("uninstall", "--target", "cluster", "--keep-program", "-y")
        assert f"cancelled job {orphan}" in r.stdout, r.stdout + r.stderr
        cancelled = (state / "cancelled").read_text().split()
        assert orphan in cancelled and mine not in cancelled   # the user's own jobs are left alone
    finally:
        subprocess.run([str(FAKE_SLURM / "scancel"), mine])
        shutil.rmtree(state, ignore_errors=True)


def test_pull_on_slurm_runs_as_a_cpu_job(code_on, models_dir, tmp_path, ssh_setup):
    from test_pull import CONFIG, TINY, Hub, fake_hf
    state = FAKE_SLURM / "state"
    shutil.rmtree(state, ignore_errors=True)
    real = tmp_path / "envs" / "code-on-vllm-20261112-0000"
    fake_hf(real / "bin")
    (tmp_path / "envs" / "code-on-vllm").symlink_to(real.name)
    hub = Hub()
    hub.repos["Org/Tiny-Chat"] = {"files": TINY, "config": CONFIG}
    extra = f'''
[target]
path_prefix = "{FAKE_SLURM}"
[[slurm.gpu_types]]
gres = "tiny_gpu"
vram_gb = 10
compute_cap = "8.9"
partitions = ["gpu"]
'''
    code_on.write_profile("cluster", profile(models_dir, tmp_path, ssh_setup, kind="slurm",
                                             jumps='["fakejump"]', chain="proxyjump", extra=extra))
    try:
        r = code_on("pull", "cluster", "Org/Tiny-Chat", "-y", env={"HF_ENDPOINT": hub.url})
    finally:
        hub.server.shutdown()
    assert "Submitted download job" in r.stdout and "Org/Tiny-Chat downloaded" in r.stdout, r.stdout + r.stderr
    assert "fits on tiny_gpu" in r.stdout and "as a CPU job" in r.stdout
    assert "downloading Org/Tiny-Chat" in r.stdout                           # the job's log lines are shown
    script = next(state.glob("*.script")).read_text()
    assert "#SBATCH --job-name=code-on-pull" in script and "#SBATCH --partition=cpu" in script
    assert "--gres" not in script                                           # no GPU for a download
    assert (models_dir / "Org/Tiny-Chat/model.safetensors").exists()
    assert list((tmp_path / "remote-run" / "sessions").glob("pull-*.out"))  # in run_dir, which uninstall removes
