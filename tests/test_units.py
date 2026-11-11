"""Unit tests: config, credentials, askpass, fit, scan, gateway fixes, sbatch, harness configs."""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from conftest import make_model

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CODE_ON_HOME", str(tmp_path / "home"))
    for k in ("CODE_ON_USERNAME", "CODE_ON_PROFILE", "CODE_ON_PORT"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path / "home"


# ---------- config ----------
def test_shipped_profiles_load_and_validate():
    from code_on import config
    for name in config.SHIPPED:
        config.write_shipped_profile(name)
    hpc = config.load_profile("hpc")
    assert hpc.kind == "slurm" and hpc["access"]["chain"] == "proxyjump"
    assert hpc["access"]["jump_hosts"] == ["ssh.swc.ucl.ac.uk"]
    assert {g["gres"] for g in hpc.gpu_types()} >= {"l40s", "a100", "h100"}
    ws = config.load_profile("workstation")
    assert ws.kind == "local"  # empty host means this machine


def test_set_toml_value_keeps_comments():
    from code_on import config
    text = config.set_toml_value(config.HPC_PROFILE, "access.username", "alice")
    text = config.set_toml_value(text, "paths.model_dir", "/data/models")
    text = config.set_toml_value(text, "session.new_key", 5)
    data = tomllib.loads(text)
    assert data["access"]["username"] == "alice"
    assert data["paths"]["model_dir"] == "/data/models"
    assert data["session"]["new_key"] == 5
    assert "# stored only on this machine" in text
    assert len(data["slurm"]["gpu_types"]) == 8


def test_precedence_flag_env_credentials_profile(home, monkeypatch):
    from code_on import config, paths
    config.write_shipped_profile("hpc", {"access.username": "from-profile"})
    assert config.load_profile("hpc").username == "from-profile"
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[hpc]\nusername = "from-creds"\n')
    cf.chmod(0o600)
    assert config.load_profile("hpc").username == "from-creds"
    monkeypatch.setenv("CODE_ON_USERNAME", "from-env")
    assert config.load_profile("hpc").username == "from-env"
    assert config.load_profile("hpc", username="from-flag").username == "from-flag"


def test_validation_errors():
    from code_on import config, paths
    paths.profiles_dir().mkdir(parents=True)
    (paths.profiles_dir() / "bad.toml").write_text(
        'type = "slurm"\n[access]\nhost = "x"\nauth = "magic"\n[slurm]\ncpus = 99\nwalltime = "8h"\n')
    with pytest.raises(config.ConfigError) as e:
        config.load_profile("bad")
    msg = str(e.value)
    assert "access.auth" in msg and "slurm.cpus" in msg and "walltime" in msg


def test_unknown_profile_lists_known():
    from code_on import config
    config.write_shipped_profile("hpc")
    with pytest.raises(config.ConfigError, match="hpc"):
        config.load_profile("nope")


# ---------- credentials and askpass ----------
def test_credentials_permissions_enforced(home):
    from code_on import credentials, paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[hpc]\npassword = "pw"\n')
    cf.chmod(0o644)
    with pytest.raises(credentials.CredentialsError, match="chmod 600"):
        credentials.load()
    cf.chmod(0o600)
    assert credentials.password("hpc") == "pw"


def test_password_command():
    from code_on import credentials, paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[hpc]\npassword_command = "echo secret-from-cmd"\n')
    cf.chmod(0o600)
    assert credentials.password("hpc") == "secret-from-cmd"


@pytest.mark.parametrize("prompt,is_pw,host", [
    ("(alice@hpc-gw2) Password: ", True, "hpc-gw2"),
    ("alice@ssh.swc.ucl.ac.uk's password: ", True, "ssh.swc.ucl.ac.uk"),
    ("Password:", True, None),
    ("Verification code: ", False, None),
    ("Are you sure you want to continue connecting (yes/no/[fingerprint])? ", False, None),
])
def test_askpass_prompt_parsing(prompt, is_pw, host):
    from code_on import askpass
    assert askpass.parse_prompt(prompt) == (is_pw, host)


def _askpass(home, prompt, hosts="ssh.swc.ucl.ac.uk,hpc-gw2"):
    env = {**os.environ, "CODE_ON_HOME": str(home), "CODE_ON_ASKPASS_PROFILE": "hpc",
           "CODE_ON_ASKPASS_HOSTS": hosts, "CODE_ON_ASKPASS_STATE": str(home)}
    return subprocess.run([sys.executable, "-m", "code_on", "_askpass", prompt], env=env, capture_output=True,
                          text=True, stdin=subprocess.DEVNULL, start_new_session=True, timeout=20)


def test_askpass_answers_once_and_never_retries(home):
    from code_on import paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[hpc]\npassword = "pw1"\nentry_password = "pw2"\n')
    cf.chmod(0o600)
    r = _askpass(home, "(alice@ssh.swc.ucl.ac.uk) Password: ")
    assert r.returncode == 0 and r.stdout == "pw1\n"
    r = _askpass(home, "(alice@hpc-gw2) Password: ")
    assert r.returncode == 0 and r.stdout == "pw2\n"
    r = _askpass(home, "(alice@hpc-gw2) Password: ")  # same host again: wrong password, don't retry
    assert r.returncode == 1 and "not retrying" in r.stderr


def test_askpass_ignores_other_hosts_and_prompts(home):
    from code_on import paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[hpc]\npassword = "pw1"\n')
    cf.chmod(0o600)
    # No terminal in tests, so anything not ours fails instead of leaking the password.
    assert _askpass(home, "(alice@evil.example.com) Password: ").stdout == ""
    assert _askpass(home, "Verification code: ").stdout == ""


# ---------- fit ----------
QWEN3_4B = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "hidden_size": 2560, "max_position_embeddings": 40960, "torch_dtype": "bfloat16"}
GPU = 73415 * 1024 * 1024


def test_kv_bytes_qwen3_4b():
    from code_on import fit
    assert fit.kv_bytes_per_token(QWEN3_4B) == 147456


def test_fit_matches_measured_vllm_capacity():
    """vLLM 0.28 measured 42,768 tokens at util 0.20 and 10,352 at 0.14 for Qwen3-4B (8.04 GB).
    Our plan must stay at or below those, or vLLM refuses to start."""
    from code_on import fit
    w, kv = 8_044_000_000, 147456
    p = fit.plan(w, kv, GPU, GPU, mem_fraction=0.20, max_context=131072, min_context=8192, model_max=40960)
    assert p["fits"] and p["context"] <= 40960 and p["gpu_util"] <= 0.20
    p = fit.plan(w, kv, GPU, GPU, mem_fraction=0.14, max_context=131072, min_context=4096)
    assert p["fits"] and p["context"] <= 10352
    p = fit.plan(w, kv, GPU, GPU, mem_fraction=0.14, max_context=131072, min_context=16384)
    assert not p["fits"] and "needs" in p["reason"]


def test_fit_respects_free_memory():
    from code_on import fit
    p = fit.plan(4_000_000_000, 114688, GPU, 3 * 1024 ** 3, mem_fraction=0.9, max_context=65536, min_context=8192)
    assert not p["fits"]


def test_slurm_picks_smallest_gpu_that_fits():
    from code_on import config, models
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    small = models.Model("Qwen/Qwen3-4B", "/x", 8_044_000_000, QWEN3_4B)
    big = models.Model("big-50b", "/x", 100_000_000_000, {**QWEN3_4B, "num_hidden_layers": 80})
    assert models.pick_gpu_type(p, small)["gres"] in ("nvidia_rtx_4000_ada_generation", "a4500")
    assert models.pick_gpu_type(p, big) is None  # h200 is gpu_lowp only, and lowp is off
    p.data["slurm"]["lowp"] = True
    assert models.pick_gpu_type(p, big)["gres"] == "h200"


def test_model_ids_and_catalog():
    from code_on import models
    m = models.Model("Qwen/Qwen3-4B", "/x", 1, {})
    assert m.id == "qwen3-4b"
    fam = m.family()
    assert fam["tool_parser"] == "hermes" and fam["reasoning_parser"] == "qwen3" and fam["strip_reasoning_history"]
    assert models.Model("Qwen2.5-1.5B-Instruct", "/x", 1, {}).family()["reasoning_parser"] == ""
    assert models.Model("mystery", "/x", 1, {}).family()["tool_parser"] == "hermes"


# ---------- scan ----------
def test_scan_folders_and_hf_cache(tmp_path):
    root = tmp_path / "models"
    make_model(root, "Plain-Model")
    make_model(root, "org/Nested-Model")
    # HF cache layout with symlinked blobs
    snap = tmp_path / "hf" / "hub" / "models--Org--Cached-1B" / "snapshots" / "abc123"
    blobs = tmp_path / "hf" / "hub" / "models--Org--Cached-1B" / "blobs"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (blobs / "w").write_bytes(b"x" * 1234)
    (snap / "model.safetensors").symlink_to(blobs / "w")
    (snap / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    (snap.parent.parent / "refs").mkdir()
    (snap.parent.parent / "refs" / "main").write_text("abc123")
    # Incomplete download: dangling symlink, must be skipped
    bad = tmp_path / "hf" / "hub" / "models--Org--Partial" / "snapshots" / "def"
    bad.mkdir(parents=True)
    (bad / "config.json").write_text("{}")
    (bad / "model.safetensors").symlink_to(tmp_path / "missing")
    out = subprocess.run([sys.executable, str(ROOT / "code_on/remote/scan.py"),
                          json.dumps({"dirs": [str(root), str(tmp_path / "hf")], "no_gpus": True})],
                         capture_output=True, text=True, check=True).stdout
    names = {m["name"]: m for m in json.loads(out)["models"]}
    assert set(names) == {"Plain-Model", "org/Nested-Model", "Org/Cached-1B"}
    assert names["Org/Cached-1B"]["weights_bytes"] == 1234
    assert names["Plain-Model"]["chat_tools"] is True


# ---------- gateway request fixes ----------
def test_strip_reasoning_history():
    from code_on.gateway import strip_reasoning_history
    body = {"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>long\nthoughts</think>\n\nanswer", "reasoning_content": "x"},
        {"role": "assistant", "content": "plain", "reasoning": "y"},
    ]}
    assert strip_reasoning_history(body) == 3
    assert body["messages"][1] == {"role": "assistant", "content": "answer"}
    assert body["messages"][2] == {"role": "assistant", "content": "plain"}


def test_messages_fixes():
    from code_on.gateway import fix_messages_request
    body = {"max_tokens": 32000, "tools": [{"name": "Read", "input_schema": {}},
                                           {"type": "web_search_20250305", "name": "web_search"}],
            "context_management": {"x": 1}}
    fix_messages_request(body, 4096)
    assert body["max_tokens"] == 4096
    assert [t["name"] for t in body["tools"]] == ["Read"]
    assert "context_management" not in body


def test_chat_fixes_and_errors():
    from code_on.gateway import error_body, fix_chat_request, sse_error
    body = {"max_tokens": 99999, "messages": [{"role": "assistant", "content": "a", "reasoning": "r"}]}
    fix_chat_request(body, 2048, strip=False)
    assert body["max_tokens"] == 2048 and "reasoning" in body["messages"][0]
    assert error_body("anthropic", "m")["error"]["message"] == "m"
    assert error_body("openai", "m")["error"]["message"] == "m"
    assert sse_error("anthropic", "m").startswith(b"event: error")


# ---------- sbatch ----------
def test_sbatch_rendering_respects_limits():
    from code_on import config
    from code_on.targets.slurm import render_sbatch
    config.write_shipped_profile("hpc", {"slurm.cpus": 4, "slurm.mem_gb": 16})
    p = config.load_profile("hpc")
    s = render_sbatch(p, "abcd", "/home/u/.code-on", "/home/u/.code-on/sessions/abcd.spec.json",
                      {"gpu_type": "l40s", "partition": "gpu"})
    assert "#SBATCH --gres=gpu:l40s:1" in s and "#SBATCH --partition=gpu" in s
    assert "#SBATCH --cpus-per-task=4" in s and "#SBATCH --mem=16G" in s and "--time=8:00:00" in s
    assert "api" not in s.lower()  # the key never goes on the batch script


# ---------- harness configs ----------
def test_claude_env_is_private_and_complete(home):
    from code_on import harness, models
    m = models.Model("Qwen3-Tiny", "/x", 1, {})
    argv, env = harness.claude(4000, "tok", m, 32768, 4096, "fake")
    assert argv == ["claude"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4000" and env["ANTHROPIC_AUTH_TOKEN"] == "tok"
    assert env["CLAUDE_CONFIG_DIR"].startswith(str(home))
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"
    assert "ANTHROPIC_API_KEY" not in env
    switch = Path(env["CLAUDE_CONFIG_DIR"]) / "commands" / "switch.md"
    assert "switch $ARGUMENTS" in switch.read_text()


def test_opencode_config(home):
    from code_on import harness, models
    a = models.Model("Qwen3-Tiny", "/a", 1, {})
    b = models.Model("Huge", "/b", 1, {})
    fits = {"Qwen3-Tiny": {"fits": True, "context": 32768, "output": 4096}, "Huge": {"fits": False}}
    cfg = harness.opencode_config(4000, [a, b], fits, a)
    prov = cfg["provider"]["code-on"]
    assert prov["options"]["baseURL"] == "http://127.0.0.1:4000/v1"
    assert prov["options"]["apiKey"] == "{env:CODE_ON_TOKEN}"
    assert set(prov["models"]) == {"code-on", "qwen3-tiny"}
    assert cfg["model"] == "code-on/qwen3-tiny" and cfg["small_model"] == "code-on/code-on"
    argv, env = harness.opencode(4000, "tok", [a, b], fits, a, "fake")
    assert env["OPENCODE_CONFIG"].startswith(str(home)) and env["XDG_DATA_HOME"].startswith(str(home))
    assert argv == ["opencode", "-m", "code-on/qwen3-tiny"]


def test_project_override_warning(tmp_path):
    from code_on import harness
    (tmp_path / "opencode.json").write_text('{"model": "anthropic/claude"}')
    (tmp_path / "sub").mkdir()
    assert "opencode.json" in harness.project_override_warning(tmp_path / "sub")


def test_redaction():
    from code_on import ui
    ui.add_redaction("alice")
    assert ui.redact("ssh alice@hpc-gw2 as alice") == "ssh $U@hpc-gw2 as $U"
    assert ui.redact("malice and alice2") == "malice and alice2"


# ---------- engine install script ----------
def _fake_uv(bindir: Path):
    bindir.mkdir(parents=True)
    uv = bindir / "uv"
    uv.write_text('#!/bin/bash\n'
                  'if [ "$1" = venv ]; then mkdir -p "${@: -1}/bin"; fi\n'
                  'if [ "$1" = pip ]; then mkdir -p "$(dirname "$4")" && touch "$(dirname "$4")/vllm"; fi\n')
    uv.chmod(0o755)


def _run_install(tmp_path, uv_module, with_module_fn):
    from code_on import envbuild
    _fake_uv(tmp_path / "modbin")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    if with_module_fn:  # what Lmod provides: a shell function that edits PATH
        env["BASH_FUNC_module%%"] = f'() {{ [ "$1" = load ] && [ "$2" = uv ] && export PATH={tmp_path}/modbin:$PATH; }}'
    s = envbuild.script(str(tmp_path / "envs"), "8.0", uv_module=uv_module)
    s = s.replace("curl -LsSf", "false && curl")  # never download in tests
    return subprocess.run(["bash", "-c", s], env=env, capture_output=True, text=True, timeout=30)


def test_engine_install_uses_uv_module(tmp_path):
    r = _run_install(tmp_path, "uv", with_module_fn=True)
    assert r.returncode == 0, r.stderr
    assert "using uv from module uv" in r.stdout
    assert "vllm ready:" in r.stdout and (tmp_path / "envs/code-on-vllm-sm80/bin/vllm").exists()


def test_engine_install_without_module_falls_back_to_download(tmp_path):
    r = _run_install(tmp_path, "uv", with_module_fn=False)
    assert "installing uv into" in r.stdout and "using uv from module" not in r.stdout
    assert r.returncode != 0  # the download is disabled in the test


def test_hpc_profile_loads_uv_module():
    from code_on import config
    config.write_shipped_profile("hpc")
    config.write_shipped_profile("workstation")
    assert config.load_profile("hpc")["target"]["uv_module"] == "uv"
    assert config.load_profile("workstation")["target"]["uv_module"] == ""


# ---------- credentials location, default login, private folders ----------
def test_credentials_file_location(home, monkeypatch):
    from code_on import config, paths
    assert paths.credentials_file() == home / "data" / "credentials.toml"  # not in the config folder
    cfg = config.load_config()
    cfg["credentials_file"] = str(home / "elsewhere" / "creds.toml")
    config.save_config(cfg)
    assert paths.credentials_file() == home / "elsewhere" / "creds.toml"
    monkeypatch.setenv("CODE_ON_CREDENTIALS", str(home / "env.toml"))
    assert paths.credentials_file() == home / "env.toml"


def test_save_section_is_private_and_merges(home):
    import stat
    from code_on import credentials, paths
    credentials.save_section("hpc", {"password_command": "echo a"})
    credentials.save_section("workstation", {"password": "b"})
    credentials.save_section("hpc", {"password": "c", "password_command": ""})
    cf = paths.credentials_file()
    assert stat.S_IMODE(cf.stat().st_mode) == 0o600
    assert stat.S_IMODE(cf.parent.stat().st_mode) == 0o700
    assert credentials.load() == {"hpc": {"password": "c"}, "workstation": {"password": "b"}}


def test_default_auth_for_new_profiles(home):
    from code_on import config, setup_wizard
    cfg = config.load_config()
    cfg["default_auth"] = "key"
    config.save_config(cfg)
    setup_wizard.run(interactive=False)
    assert config.load_profile("workstation")["access"]["auth"] == "key"
    assert config.load_profile("hpc")["access"]["auth"] == "prompt"  # SWC has no key login
    cfg["default_auth"] = "nonsense"
    config.save_config(cfg)
    with pytest.raises(config.ConfigError, match="default_auth"):
        config.load_config()


def test_profile_add_uses_default_auth(home):
    from typer.testing import CliRunner
    from code_on import cli, config
    cfg = config.load_config()
    cfg["default_auth"] = "credentials"
    config.save_config(cfg)
    r = CliRunner().invoke(cli.app, ["profile", "add", "lab", "--like", "workstation"])
    assert r.exit_code == 0, r.output
    assert config.load_profile("lab")["access"]["auth"] == "credentials"


def test_config_folders_are_private(home):
    import stat
    from code_on import config, paths
    config.write_shipped_profile("hpc")
    for d in (paths.config_dir(), paths.profiles_dir()):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700
