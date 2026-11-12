"""Whole pipeline on the local target with the fake engine: CLI -> daemon -> watchdog -> engine."""
import json
import os
import signal
import time

import httpx

from conftest import fake_engine_command


def anthropic(base, token, model="claude-sonnet-4", stream=False, content="hi", max_tokens=32000):
    return httpx.post(f"{base}/v1/messages", headers={"x-api-key": token, "anthropic-version": "2023-06-01"},
                      json={"model": model, "max_tokens": max_tokens, "stream": stream,
                            "messages": [{"role": "user", "content": content}]}, timeout=60)


def chat(base, token, model="code-on", stream=False, messages=None):
    return httpx.post(f"{base}/v1/chat/completions", headers={"Authorization": f"Bearer {token}"},
                      json={"model": model, "stream": stream, "max_tokens": 100000,
                            "messages": messages or [{"role": "user", "content": "hi"}]}, timeout=60)


def requests_log(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_up_request_switch_down(code_on, local_profile):
    log = local_profile
    r = code_on("up", "fake", "-m", "qwen3-tiny")
    assert "ready: Qwen3-Tiny" in r.stdout
    base, token = code_on.gateway()

    # Claude-style request: any claude-* name maps to the served model, max_tokens is clamped
    r = anthropic(base, token)
    assert r.status_code == 200 and "Hello from qwen3-tiny" in r.text
    sent = requests_log(log)[-1]["body"]
    assert sent["model"] == "qwen3-tiny" and sent["max_tokens"] == 8192

    # Streaming, both dialects
    r = anthropic(base, token, stream=True)
    assert "event: message_stop" in r.text
    r = chat(base, token, stream=True)
    assert "data: [DONE]" in r.text

    # Reasoning history stripped for Qwen3 on chat completions
    chat(base, token, messages=[{"role": "user", "content": "a"},
                                {"role": "assistant", "content": "<think>x</think>ok", "reasoning_content": "x"},
                                {"role": "user", "content": "b"}])
    sent = requests_log(log)[-1]["body"]
    assert sent["messages"][1] == {"role": "assistant", "content": "ok"}

    # Wrong token is refused
    assert anthropic(base, "nope").status_code == 401

    # /v1/models lists what's on the target
    ids = {m["id"] for m in httpx.get(f"{base}/v1/models", headers={"Authorization": f"Bearer {token}"}).json()["data"]}
    assert ids == {"qwen3-tiny", "llama-3-mini"}

    st = code_on.status()
    assert st["stats"]["requests"] >= 4 and st["stats"]["prompt_tokens"] > 0

    # Out-of-band switch
    code_on("switch", "llama-3-mini", "--no-wait")
    code_on.wait_state("ready")
    assert code_on.status()["model"] == "Llama-3-Mini"
    r = anthropic(base, token)
    assert "Hello from llama-3-mini" in r.text

    out = code_on("status").stdout
    assert "Llama-3-Mini" in out and "ready" in out

    code_on("down")
    assert not (code_on.home / "state" / "daemon.json").exists()
    assert "Nothing running" in code_on("status").stdout


def test_requests_are_held_while_loading_and_switching(code_on, local_profile, models_dir):
    # slow engine start: requests sent during loading must wait, not fail
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace('"--delay", "0.5"', '"--delay", "3"'))
    code_on("up", "fake", "-m", "qwen3-tiny", "--no-wait")
    base, token = code_on.gateway()
    t0 = time.time()
    r = anthropic(base, token, stream=True)
    assert '"text": "Hello "' in r.text and '"text": "qwen3-tiny. "' in r.text
    assert time.time() - t0 > 1
    assert r.text.startswith(": code-on:")  # keep-alive comments while held

    # In-harness switch: the harness asks for another known model by name
    r = chat(base, token, model="llama-3-mini")
    assert r.status_code == 200 and "Hello from llama-3-mini" in r.text
    # Asking for that same model again doesn't switch back after an out-of-band switch
    code_on("switch", "qwen3-tiny", "--no-wait")
    code_on.wait_state("ready")
    r = chat(base, token, model="llama-3-mini")
    assert "Hello from qwen3-tiny" in r.text


def test_context_overflow_message(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace("fixed_context = 32768", "fixed_context = 1000")
                    .replace("[session]", "[session]\nmin_context = 512"))
    code_on("up", "fake", "-m", "qwen3-tiny")
    base, token = code_on.gateway()
    r = anthropic(base, token, content="x" * 20000)
    assert r.status_code == 400
    assert "longer than qwen3-tiny's context" in r.json()["error"]["message"]


def test_idle_stop_then_restart_on_request(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace("idle_timeout_min = 30", "idle_timeout_min = 0.05"))
    code_on.env["CODE_ON_IDLE_POLL"] = "0.5"
    code_on("up", "fake", "-m", "qwen3-tiny")
    code_on.wait_state("stopped", timeout=30)  # watchdog stopped the engine after ~3 s idle
    base, token = code_on.gateway()
    r = anthropic(base, token)  # brings the last model back
    assert r.status_code == 200 and "Hello from qwen3-tiny" in r.text


def test_daemon_restart_adopts_running_backend(code_on, local_profile):
    code_on("up", "fake", "-m", "qwen3-tiny")
    st = code_on.status()
    info = code_on.daemon_info()
    os.kill(info["pid"], signal.SIGKILL)
    time.sleep(0.5)
    code_on("up", "fake")  # new daemon finds the engine still running
    st2 = code_on.wait_state("ready")
    assert st2["session"] == st["session"]
    base, token = code_on.gateway()
    assert "Hello from qwen3-tiny" in anthropic(base, token).text


def test_engine_failure_is_reported(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace('"--delay"', '"--no-such-flag-crash", "--port", "x", "--delay"'))
    r = code_on("up", "fake", "-m", "qwen3-tiny", check=False)
    assert r.returncode != 0 and "didn't start" in r.stderr
    logs = code_on("logs", "--engine").stdout
    assert "starting Qwen3-Tiny" in logs


def test_picker_needs_a_terminal(code_on, local_profile):
    r = code_on("up", "fake", check=False)
    assert r.returncode == 2 and "pass -m MODEL" in r.stderr
    assert "Qwen3-Tiny" in r.stdout


def test_models_and_doctor(code_on, local_profile):
    out = code_on("models", "fake").stdout
    assert "Qwen3-Tiny" in out and "Llama-3-Mini" in out
    r = code_on("doctor", "fake", check=False)
    assert "models" in r.stdout and "2 found" in r.stdout


def test_dry_run_launch_env(code_on, local_profile):
    code_on("up", "fake", "-m", "qwen3-tiny")
    r = code_on("fake", "claude", "-p", "hi", env={"CODE_ON_DRY_RUN": "1"})
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["argv"][-2:] == ["-p", "hi"]
    assert out["env"]["ANTHROPIC_MODEL"] == "qwen3-tiny"                       # /model shows the real name
    assert out["argv"][1] == "--settings" and '"label": "Qwen3-Tiny"' in out["argv"][2]
    r = code_on("fake", "opencode", "run", "x", env={"CODE_ON_DRY_RUN": "1"})
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["argv"][1:3] == ["-m", "code-on/qwen3-tiny"]


# ---------- freeing the GPU when the session ends ----------
FAKE_CLAUDE = """#!/usr/bin/env python3
import os, sys, urllib.request, json
req = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/v1/messages", method="POST",
    data=json.dumps({"model": "claude-x", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}).encode(),
    headers={"x-api-key": os.environ["ANTHROPIC_AUTH_TOKEN"], "content-type": "application/json"})
print(urllib.request.urlopen(req, timeout=60).read().decode())
sys.exit(7)
"""


def fake_claude(tmp_path):
    b = tmp_path / "fakebin"
    b.mkdir(exist_ok=True)
    (b / "claude").write_text(FAKE_CLAUDE)
    (b / "claude").chmod(0o755)
    return {"PATH": f"{b}:{os.environ['PATH']}"}


def test_model_stops_when_the_last_session_ends(code_on, local_profile, tmp_path):
    r = code_on("fake", "claude", "-m", "qwen3-tiny", check=False, env=fake_claude(tmp_path))
    assert "Hello from qwen3-tiny" in r.stdout
    assert r.returncode == 7  # the harness's own exit code comes back
    assert "Session ended" in r.stdout and "GPU freed" in r.stdout
    assert not (code_on.home / "state" / "daemon.json").exists()  # gateway gone, model stopped


def test_model_stays_up_while_another_session_uses_it(code_on, local_profile, tmp_path):
    import subprocess
    other = subprocess.Popen(["sleep", "60"])
    try:
        clients = code_on.home / "state" / "clients"
        clients.mkdir(parents=True, exist_ok=True)
        (clients / f"{other.pid}.json").write_text(json.dumps({"profile": "fake"}))
        r = code_on("fake", "claude", "-m", "qwen3-tiny", check=False, env=fake_claude(tmp_path))
        assert r.returncode == 7 and "left running for 1 other" in r.stdout
        assert code_on.status()["state"] == "ready"
    finally:
        other.kill()


def test_daemon_stops_model_when_sessions_vanish(tmp_path, models_dir):
    """A terminal killed without cleanup: the gateway notices nobody is left and frees the GPU."""
    import subprocess
    from conftest import CodeOn, fake_engine_command, free_port
    c = CodeOn(tmp_path / "home", free_port(), {"CODE_ON_CLIENT_POLL": "0.5", "CODE_ON_CLIENT_GRACE": "1"})
    try:
        c("setup", "--defaults")
        c.write_profile("fake", f'''
type = "local"
[paths]
model_dir = "{models_dir}"
[engine]
name = "custom"
command = {fake_engine_command()}
fixed_context = 32768
''')
        c("up", "fake", "-m", "qwen3-tiny")
        gone = subprocess.Popen(["sleep", "30"])
        clients = c.home / "state" / "clients"
        clients.mkdir(parents=True, exist_ok=True)
        (clients / f"{gone.pid}.json").write_text(json.dumps({"profile": "fake"}))
        time.sleep(1.5)  # the daemon sees the session
        gone.kill()
        gone.wait()
        for _ in range(40):
            if not (c.home / "state" / "daemon.json").exists():
                break
            time.sleep(0.25)
        assert not (c.home / "state" / "daemon.json").exists()
    finally:
        c.down()


def test_without_any_session_the_model_waits_for_idle_timeout(code_on, local_profile):
    """`code-on up` with no harness never registered a session, so only idle_timeout_min stops it."""
    code_on("up", "fake", "-m", "qwen3-tiny")
    time.sleep(1)
    assert code_on.status()["state"] == "ready"


def test_engine_install_does_nothing_when_an_env_is_there(code_on, local_profile, tmp_path):
    env = tmp_path / "fast" / "code-on-vllm-20261112-0000" / "bin"
    env.mkdir(parents=True)
    (env / "vllm").write_text("#!/bin/sh\n")
    (env / "vllm").chmod(0o755)
    (tmp_path / "fast" / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    code_on.write_profile("box", f'type = "local"\n[paths]\nenv_root = "{tmp_path}/fast"\nenv_fallback = "{tmp_path}/home-envs"\n')
    r = code_on("engine", "install", "box")
    assert "already installed" in r.stdout and "--upgrade" in r.stdout
    assert not (tmp_path / "home-envs").exists()


# ---------- uninstall ----------
def _fake_env(root):
    b = root / "code-on-vllm-20261112-0000" / "bin"
    b.mkdir(parents=True)
    (b / "vllm").write_text("#!/bin/sh\n")
    (b / "vllm").chmod(0o755)
    (root / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    (root / ".code-on-uv" / "cache").mkdir(parents=True)


def test_uninstall_removes_only_what_code_on_made(code_on, local_profile, tmp_path):
    fast, fallback, run = tmp_path / "fast", tmp_path / "home-envs", tmp_path / "run"
    _fake_env(fast)
    (fast / "my-own-env" / "bin").mkdir(parents=True)          # the user's other env: must survive
    (fast / "code-on").mkdir()                                  # a name that only looks similar: must survive
    run.mkdir()
    (run / "watchdog.py").write_text("")
    code_on.write_profile("box", f'type = "local"\n[paths]\nenv_root = "{fast}"\nenv_fallback = "{fallback}"\n'
                                 f'run_dir = "{run}"\n')
    code_on("up", "fake", "-m", "qwen3-tiny")                   # a running model gets stopped first

    r = code_on("uninstall", "--target", "box", "--keep-program", "--dry-run")
    assert "would remove" in r.stdout and "code-on-vllm" in r.stdout and "Not touched" in r.stdout
    assert (fast / "code-on-vllm").exists() and (code_on.home / "config").exists()  # dry run changed nothing

    r = code_on("uninstall", "--target", "box", "--keep-program", "-y")
    assert "Removed code-on's files" in r.stdout, r.stdout + r.stderr
    assert not (fast / "code-on-vllm").exists() and not (fast / "code-on-vllm-20261112-0000").exists()
    assert not (fast / ".code-on-uv").exists() and not run.exists()
    assert (fast / "my-own-env").is_dir() and (fast / "code-on").is_dir() and fast.is_dir()
    assert not code_on.home.exists()                            # config, state and data all gone


def test_uninstall_keep_config(code_on, local_profile):
    code_on("uninstall", "--keep-config", "--keep-program", "-y")
    assert (code_on.home / "config" / "profiles" / "fake.toml").exists()
    assert not (code_on.home / "state").exists()


def test_engine_remove_leaves_everything_else(code_on, local_profile, tmp_path):
    fast, run = tmp_path / "fast", tmp_path / "run"
    _fake_env(fast)
    run.mkdir()
    code_on.write_profile("box", f'type = "local"\n[paths]\nenv_root = "{fast}"\nenv_fallback = "{tmp_path}/fb"\n'
                                 f'run_dir = "{run}"\n')
    r = code_on("engine", "remove", "box", "-y")
    assert "Engine env removed" in r.stdout
    assert not (fast / "code-on-vllm").exists() and run.is_dir() and (code_on.home / "config").exists()
    assert "No code-on engine env" in code_on("engine", "remove", "box", "-y").stdout


# ---------- using a vLLM that's already installed (engine.vllm) ----------
def test_engine_install_skips_when_engine_vllm_points_at_an_existing_vllm(code_on, local_profile, tmp_path):
    exe = tmp_path / "existing" / "vllm"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    code_on.write_profile("box", f'type = "local"\n[paths]\nenv_root = "{tmp_path}/fast"\n'
                                 f'env_fallback = "{tmp_path}/fb"\n[engine]\nvllm = "{exe}"\n')
    r = code_on("engine", "install", "box")
    assert "nothing to install" in r.stdout and str(exe) in r.stdout
    assert not (tmp_path / "fb").exists()                       # no second copy built
    assert f"{exe} (engine.vllm)" in code_on("doctor", "box", check=False).stdout
    exe.unlink()
    r = code_on("engine", "install", "box", check=False)
    assert r.returncode != 0 and "isn't there" in r.stderr


def test_setup_defaults_never_adopts_a_vllm_by_itself(code_on, tmp_path):
    b = tmp_path / "bin-with-vllm"
    b.mkdir()
    (b / "vllm").write_text("#!/bin/sh\n")
    (b / "vllm").chmod(0o755)
    code_on("setup", "--defaults", env={"PATH": f"{b}:{os.environ['PATH']}"})
    import tomllib
    prof = tomllib.loads((code_on.profiles / "workstation.toml").read_text())
    assert prof.get("engine", {}).get("vllm", "auto") == "auto"


# ---------- precompiled kernels and loading stages ----------
def _env_without_kernels(root):
    """An engine env whose python fails the kernel check until its vllm's download-kernels has run."""
    b = root / "code-on-vllm-20261112-0000" / "bin"
    b.mkdir(parents=True)
    (b / "python").write_text('#!/bin/sh\nd=$(dirname "$0")\n'
                              '[ "$1 $2" = "-m flashinfer" ] && { touch "$d/../kernels"; exit 0; }\n'
                              'case "$*" in *flashinfer-cubin*) [ -e "$d/../kernels" ]; '
                              'exit $?;; *install-cubin-wheel*) echo install-cubin-wheel; exit 0;; esac\necho vllm fake\n')
    (b / "vllm").write_text('#!/bin/sh\necho "RuntimeError: Failed to infer device type" >&2; exit 1\n')
    for f in ("python", "vllm"):
        (b / f).chmod(0o755)
    (root / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    return b.parent


def test_engine_install_adds_missing_kernels_and_doctor_shows_them(code_on, local_profile, tmp_path):
    env = _env_without_kernels(tmp_path / "fast")
    code_on.write_profile("box", f'type = "local"\n[paths]\nenv_root = "{tmp_path}/fast"\nenv_fallback = "{tmp_path}/fb"\n')
    d = code_on("doctor", "box", check=False).stdout
    assert "kernels" in d and "missing" in d
    r = code_on("engine", "install", "box", "--no-kernels")
    assert "already installed" in r.stdout and not (env / "kernels").exists()
    r = code_on("engine", "install", "box")
    assert "adding FlashInfer" in r.stdout and "Engine ready" in r.stdout, r.stdout + r.stderr
    assert (env / "kernels").exists() and not (tmp_path / "fb").exists()
    assert "precompiled kernels installed" in code_on("doctor", "box", check=False).stdout
    assert "already installed" in code_on("engine", "install", "box").stdout


def test_status_shows_the_loading_stage(code_on, models_dir, tmp_path):
    code_on("setup", "--defaults")
    code_on.write_profile("slow", f'''
type = "local"
[paths]
model_dir = "{models_dir}"
[engine]
name = "custom"
command = {fake_engine_command(delay=6)}
fixed_context = 32768
''')
    code_on("up", "slow", "-m", "qwen3-tiny", "--no-wait")
    t0, seen = time.time(), set()
    while time.time() - t0 < 30:
        st = code_on.status()
        if st.get("state") == "loading" and st.get("detail"):
            seen.add(st["detail"])
        if st.get("state") == "ready":
            break
        time.sleep(0.2)
    assert "loading weights 1/2" in seen, seen
    assert st["state"] == "ready" and not st.get("detail")
    assert "loading weights 1/2" not in code_on("status").stdout
