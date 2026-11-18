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
    for k in ("CODE_ON_USERNAME", "CODE_ON_PROFILE", "CODE_ON_PORT", "CODE_ON_ROUTE", "CODE_ON_CREDENTIALS"):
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
    assert "stored only on this machine" in text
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


def _askpass(home, prompt, hosts="ssh.swc.ucl.ac.uk,hpc-gw2", accounts="swc,swc"):
    env = {**os.environ, "CODE_ON_HOME": str(home), "CODE_ON_ASKPASS_PROFILE": "hpc",
           "CODE_ON_ASKPASS_HOSTS": hosts, "CODE_ON_ASKPASS_ACCOUNTS": accounts, "CODE_ON_ASKPASS_STATE": str(home)}
    return subprocess.run([sys.executable, "-m", "code_on", "_askpass", prompt], env=env, capture_output=True,
                          text=True, stdin=subprocess.DEVNULL, start_new_session=True, timeout=20)


def _creds(text):
    from code_on import paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(text)
    cf.chmod(0o600)


def test_askpass_answers_once_and_never_retries(home):
    _creds('[swc]\npassword = "pw1"\n')
    r = _askpass(home, "(alice@ssh.swc.ucl.ac.uk) Password: ")  # one SWC account for both hops
    assert r.returncode == 0 and r.stdout == "pw1\n"
    r = _askpass(home, "(alice@hpc-gw2) Password: ")
    assert r.returncode == 0 and r.stdout == "pw1\n"
    r = _askpass(home, "(alice@hpc-gw2) Password: ")  # same host again: wrong password, don't retry
    assert r.returncode == 1 and "not retrying" in r.stderr


def test_askpass_bare_prompt_with_one_account(home):
    _creds('[swc]\npassword = "pw1"\n')
    assert _askpass(home, "Password: ").stdout == "pw1\n"  # no host named, but one account covers the chain


def test_askpass_two_accounts_gateway_then_workstation(home):
    """Workstation behind the SWC bastion: the first password is the SWC one, the second the workstation's."""
    _creds('[swc]\npassword_command = "echo swc-pw"\n[workstation]\npassword_command = "echo ws-pw"\n')
    hosts, accounts = "ssh.swc.ucl.ac.uk,ws.example.org", "swc,workstation"
    assert _askpass(home, "(bob@ssh.swc.ucl.ac.uk) Password: ", hosts, accounts).stdout == "swc-pw\n"
    assert _askpass(home, "(alice@ws.example.org) Password: ", hosts, accounts).stdout == "ws-pw\n"
    # Direct route: only the workstation is in the chain.
    assert _askpass(home, "Password: ", "ws.example.org", "workstation").stdout == "ws-pw\n"


def test_askpass_stops_with_a_message_when_it_cant_tell(home):
    _creds('[swc]\npassword = "swc-pw"\n[workstation]\npassword = "ws-pw"\n')
    r = _askpass(home, "Password: ", "ssh.swc.ucl.ac.uk,ws.example.org", "swc,workstation")
    assert r.returncode == 1 and r.stdout == "" and "won't guess" in r.stderr and "code-on setup" in r.stderr
    r = _askpass(home, "(a@hpc-gw2) Password: ", "ssh.swc.ucl.ac.uk,hpc-gw2", "swc,missing")
    assert r.returncode == 1 and r.stdout == "" and "[missing]" in r.stderr


def test_preflight_refuses_to_log_in_without_every_password(home):
    from code_on import config, transport
    config.write_shipped_profile("workstation", {"access.host": "ws.example.org", "access.auth": "credentials",
                                                  "access.jump_hosts": ["gw.example.org"], "access.route": "jump"})
    _creds('[workstation]\npassword = "ws-pw"\n')
    tr = transport.SSH(config.load_profile("workstation"))
    assert tr.accounts() == ["swc", "workstation"]
    assert "gw.example.org (swc), then ws.example.org (workstation)" in tr.login_plan()
    with pytest.raises(transport.TransportError, match=r"account \[swc\] \(gw.example.org\)"):
        tr.check_credentials()
    _creds('[workstation]\npassword = "ws-pw"\n[swc]\npassword_command = "exit 1"\n')
    tr.check_credentials()  # both present is enough; the command isn't run just to check


def test_old_per_profile_credentials_section_still_works(home):
    from code_on import config
    config.write_shipped_profile("hpc")
    _creds('[hpc]\npassword = "pw"\n')
    assert config.load_profile("hpc").account == "hpc"  # no [swc] yet, so the old [hpc] section is used
    _creds('[hpc]\npassword = "pw"\n[swc]\npassword = "pw"\n')
    assert config.load_profile("hpc").account == "swc"


def test_askpass_ignores_other_hosts_and_prompts(home):
    from code_on import paths
    cf = paths.credentials_file()
    cf.parent.mkdir(parents=True)
    cf.write_text('[swc]\npassword = "pw1"\n')
    cf.chmod(0o600)
    # No terminal in tests, so anything not ours fails instead of leaking the password.
    assert _askpass(home, "(alice@evil.example.com) Password: ").stdout == ""
    assert _askpass(home, "Verification code: ").stdout == ""


# ---------- fit ----------
QWEN3_4B = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "hidden_size": 2560, "max_position_embeddings": 40960, "torch_dtype": "bfloat16"}
GPU = 80 * 1024 ** 3
# vLLM 0.28 needed about 1.2 GB on top of weights and KV cache in the Qwen3-4B measurements
# (compat matrix). A plan that leaves less than this makes vLLM refuse to start.
VLLM_OVERHEAD = 1_200_000_000


def test_kv_bytes_qwen3_4b():
    from code_on import fit
    assert fit.kv_bytes_per_token(QWEN3_4B) == 147456


@pytest.mark.parametrize("gpu_gib", [24, 48, 80])
def test_fit_leaves_vllm_its_overhead(gpu_gib):
    from code_on import fit
    total, w, kv = gpu_gib * 1024 ** 3, 8_044_000_000, 147456
    for util in (0.20, 0.5, 0.9):
        p = fit.plan(w, kv, total, total, mem_fraction=util, max_context=131072, min_context=4096, model_max=40960)
        if p["fits"]:
            assert p["gpu_util"] <= util and p["context"] <= 40960
            assert w + p["context"] * kv + VLLM_OVERHEAD <= p["gpu_util"] * total


def test_fit_refuses_when_context_floor_is_too_high():
    from code_on import fit
    total = 16 * 1024 ** 3
    p = fit.plan(8_044_000_000, 147456, total, total, mem_fraction=0.6, max_context=131072, min_context=65536)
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
    assert "#SBATCH --cpus-per-task=4" in s and "#SBATCH --mem=16G" in s and "--time=3-00:00:00" in s
    assert "api" not in s.lower()  # the key never goes on the batch script


# ---------- harness configs ----------
def test_claude_env_is_private_and_complete(home):
    from code_on import harness, models
    m = models.Model("Qwen3-Tiny", "/x", 1, {})
    argv, env = harness.claude(4000, "tok", m, 32768, 4096, "fake")
    assert argv == ["claude"]   # no catalog given: no picker rows
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4000" and env["ANTHROPIC_AUTH_TOKEN"] == "tok"
    assert env["CLAUDE_CONFIG_DIR"].startswith(str(home))
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "32768" and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "4096"
    assert "ANTHROPIC_API_KEY" not in env
    switch = Path(env["CLAUDE_CONFIG_DIR"]) / "commands" / "switch.md"
    assert "switch $ARGUMENTS" in switch.read_text()
    assert env["ANTHROPIC_MODEL"] == env["ANTHROPIC_DEFAULT_MODEL"] == "qwen3-tiny"   # named, not the alias
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == env["CLAUDE_CODE_SUBAGENT_MODEL"] == "code-on"  # never switch


def test_claude_model_picker_lists_models_by_name(home):
    import json
    from code_on import harness, models
    a, b, c = (models.Model(n, "/x", 1, {}) for n in ("Qwen3-Tiny", "Llama-3-Mini", "Huge"))
    fits = {"Qwen3-Tiny": {"fits": True, "context": 32768}, "Llama-3-Mini": {"fits": True, "context": 65536,
            "gpu_type": "l40s"}, "Huge": {"fits": False}}
    argv, env = harness.claude(4000, "tok", a, 32768, 4096, "fake", [a, b, c], fits)
    assert argv[:2] == ["claude", "--settings"]
    picker = json.loads(argv[2])["modelPicker"]
    assert picker["replaceBuiltInOptions"] is True                                   # no Claude lineup
    rows = {r["model"]: r for r in picker["options"]}
    assert set(rows) == {"qwen3-tiny", "llama-3-mini"}                               # only models that fit
    assert rows["qwen3-tiny"]["label"] == "Qwen3-Tiny" and "running now" in rows["qwen3-tiny"]["description"]
    assert "64k context" in rows["llama-3-mini"]["description"] and "l40s" in rows["llama-3-mini"]["description"]
    assert "code-on" not in argv[2]
    assert not (Path(env["CLAUDE_CONFIG_DIR"]) / "settings.json").exists()           # nothing written to settings


def test_opencode_config(home):
    from code_on import harness, models
    a = models.Model("Qwen3-Tiny", "/a", 1, {})
    b = models.Model("Huge", "/b", 1, {})
    fits = {"Qwen3-Tiny": {"fits": True, "context": 32768, "output": 4096}, "Huge": {"fits": False}}
    cfg = harness.opencode_config(4000, [a, b], fits, a)
    prov = cfg["provider"]["code-on"]
    assert prov["options"]["baseURL"] == "http://127.0.0.1:4000/v1"
    assert prov["options"]["apiKey"] == "{env:CODE_ON_TOKEN}"
    assert set(prov["models"]) == {"code-on", "qwen3-tiny"} and prov["models"]["code-on"]["name"] == "current model"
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
    # venv: make bin/ with a python stub that passes the import check unless FAKE_BROKEN is set.
    uv.write_text('#!/bin/bash\n'
                  'if [ "$1" = venv ]; then d="${@: -1}/bin"; mkdir -p "$d"\n'
                  '  printf \'#!/bin/sh\\n[ -z "$FAKE_BROKEN" ] && echo vllm fake\\n\' > "$d/python"; chmod +x "$d/python"; fi\n'
                  'if [ "$1" = pip ]; then touch "$(dirname "$4")/vllm"; chmod +x "$(dirname "$4")/vllm"; fi\n')
    uv.chmod(0o755)


def _run_install(tmp_path, uv_module, with_module_fn):
    from code_on import envbuild
    _fake_uv(tmp_path / "modbin")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    if with_module_fn:  # what Lmod provides: a shell function that edits PATH
        env["BASH_FUNC_module%%"] = f'() {{ [ "$1" = load ] && [ "$2" = uv ] && export PATH={tmp_path}/modbin:$PATH; }}'
    (tmp_path / "envs").mkdir(exist_ok=True)  # the env_root folder exists, so it's used
    s = envbuild.script(str(tmp_path / "envs"), uv_module=uv_module)
    s = s.replace("curl -LsSf", "false && curl")  # never download in tests
    return subprocess.run(["bash", "-c", s], env=env, capture_output=True, text=True, timeout=30)


def test_engine_install_uses_uv_module(tmp_path):
    r = _run_install(tmp_path, "uv", with_module_fn=True)
    assert r.returncode == 0, r.stderr
    assert "using uv from module uv" in r.stdout
    assert "vllm ready:" in r.stdout and (tmp_path / "envs/code-on-vllm/bin/vllm").exists()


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


# ---------- route: direct on the office network or VPN, through the gateway elsewhere ----------
def _ws_profile(route, host="ws.example.org", port=0):
    from code_on import config
    config.write_shipped_profile("workstation", {"access.host": host, "access.username": "alice",
                                                  "access.jump_hosts": ["gw.example.org"],
                                                  "access.jump_username": "bob", "access.route": route,
                                                  "access.port": port})
    return config.load_profile("workstation")


def test_route_auto_goes_direct_when_host_answers(monkeypatch):
    from code_on import transport
    tr = transport.SSH(_ws_profile("auto"))
    monkeypatch.setattr(tr, "reachable", lambda: True)
    assert tr.jumps() == [] and tr.chain_args() == [] and tr.via() == "directly"
    assert tr.hosts() == ["ws.example.org"]


def test_route_auto_uses_gateway_when_host_is_unreachable(monkeypatch):
    from code_on import transport
    tr = transport.SSH(_ws_profile("auto"))
    monkeypatch.setattr(tr, "reachable", lambda: False)
    assert tr.chain_args() == ["-J", "bob@gw.example.org"]  # the gateway's own username
    assert tr.hosts() == ["gw.example.org", "ws.example.org"] and "gw.example.org" in tr.via()
    assert tr.target_args()[-3:] == ["-l", "alice", "ws.example.org"]


def test_route_jump_and_direct_never_probe(monkeypatch):
    from code_on import transport
    for route, want in (("jump", ["-J", "bob@gw.example.org"]), ("direct", [])):
        tr = transport.SSH(_ws_profile(route))
        monkeypatch.setattr(tr, "reachable", lambda: pytest.fail("probed"))
        assert tr.chain_args() == want


def test_route_env_override(monkeypatch):
    monkeypatch.setenv("CODE_ON_ROUTE", "direct")
    assert _ws_profile("jump")["access"]["route"] == "direct"


def test_reachable_probe_is_a_plain_tcp_connect():
    import socket
    from code_on import transport
    srv = socket.socket()
    srv.bind(("127.0.0.2", 0))  # loopback, but not one of this machine's names, so the profile stays remote
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert transport.SSH(_ws_profile("auto", "127.0.0.2", port)).reachable() is True
    finally:
        srv.close()
    assert transport.SSH(_ws_profile("auto", "127.0.0.2", port)).reachable(timeout=1) is False


def test_workstation_profile_on_the_workstation_itself_is_local():
    import socket
    assert _ws_profile("auto", socket.gethostname()).kind == "local"  # gateway set, but we're on the machine
    assert _ws_profile("auto", "localhost").kind == "ssh"  # behind a gateway, localhost is the gateway's


def test_jump_username_is_redacted():
    from code_on import ui
    _ws_profile("jump")
    assert ui.redact("bob@gw alice@ws") == "$U@gw $U@ws"


# ---------- where the engine env lives ----------
def test_engine_spec_looks_in_env_root_then_fallback():
    from code_on import config, engines, models
    config.write_shipped_profile("hpc", {"access.username": "alice"})
    s = engines.spec(config.load_profile("hpc"), models.Model("Qwen3-4B", "/a", 1, {}))
    assert s["env_roots"] == ["/ceph/python_envs/alice", "~/python_envs"]
    config.write_shipped_profile("workstation")
    assert config.load_profile("workstation").env_roots() == ["~/python_envs"]  # same folder, listed once


def test_watchdog_prefers_env_root_over_fallback(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "code_on"))  # fit.py, which sits next to the watchdog on a target
    monkeypatch.syspath_prepend(str(ROOT / "code_on" / "remote"))
    import watchdog
    wd = watchdog.Watchdog.__new__(watchdog.Watchdog)
    roots = [str(tmp_path / "ceph"), str(tmp_path / "home")]
    for root in roots:
        b = Path(root) / "code-on-vllm-20261112-0000" / "bin"
        b.mkdir(parents=True)
        (b / "vllm").write_text("#!/bin/sh\n")
        (b / "vllm").chmod(0o755)
    (tmp_path / "home" / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    assert wd.resolve_bin({"argv": ["auto:vllm"], "env_roots": roots})[0] == str(tmp_path / "home/code-on-vllm/bin/vllm")
    (tmp_path / "ceph" / "code-on-vllm").symlink_to("code-on-vllm-20261112-0000")
    assert wd.resolve_bin({"argv": ["auto:vllm"], "env_roots": roots})[0] == str(tmp_path / "ceph/code-on-vllm/bin/vllm")


def _install(tmp_path, env=None, primary=True, upgrade=False):
    """Run the install script with a fake uv. HOME is tmp_path, so the fallback is tmp_path/python_envs."""
    from code_on import envbuild
    if not (tmp_path / "bin/uv").exists():
        _fake_uv(tmp_path / "bin")
    if primary:
        (tmp_path / "ceph").mkdir(exist_ok=True)
    s = envbuild.script(str(tmp_path / "ceph"), "~/python_envs", upgrade=upgrade).replace("curl -LsSf", "false && curl")
    base = {"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "HOME": str(tmp_path), **(env or {})}
    return subprocess.run(["bash", "-c", s], env=base, capture_output=True, text=True, timeout=30)


def test_engine_install_uses_env_root_when_it_exists(tmp_path):
    r = _install(tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "ceph/code-on-vllm/bin/vllm").exists() and not (tmp_path / "python_envs").exists()
    from code_on import envbuild
    assert 'UV_CACHE_DIR="$ENV_ROOT/{uvdir}/cache"' in envbuild.SCRIPT and envbuild.UV_DIR == ".code-on-uv"


def test_engine_install_falls_back_to_home_when_env_root_is_missing(tmp_path):
    r = _install(tmp_path, primary=False)
    assert r.returncode == 0, r.stderr
    assert not (tmp_path / "ceph").exists()  # code-on doesn't create the fast-partition folder
    assert (tmp_path / "python_envs/code-on-vllm/bin/vllm").exists()
    assert "fallback" in r.stdout and "home quota" in r.stdout


def test_engine_install_skips_when_an_env_already_works(tmp_path):
    assert _install(tmp_path).returncode == 0
    first = os.readlink(tmp_path / "ceph/code-on-vllm")
    r = _install(tmp_path)
    assert r.returncode == 0 and "already installed" in r.stdout and "building" not in r.stdout
    assert os.readlink(tmp_path / "ceph/code-on-vllm") == first
    # An env in the fallback also counts, even once the fast-partition folder exists.
    other = tmp_path / "other"
    other.mkdir()
    assert _install(other, primary=False).returncode == 0
    r = _install(other)
    assert "already installed" in r.stdout and str(other / "python_envs") in r.stdout


# ---------- privacy: nothing that identifies the user's machines (PLAN standing rule 11) ----------
def test_no_machine_details_in_repo():
    """Docs, code and tests must not name this machine or carry private addresses or local disk paths.

    Patterns are built at runtime so this file doesn't match itself. Shared SWC facts are fine.
    """
    import re
    import socket
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    patterns = {
        "private IPv4 address": re.compile(r"(?<![\d.])(10|192\.168|172\.(1[6-9]|2\d|3[01]))(\.\d{1,3}){2,3}(?![\d.])"),
        "local mount path": re.compile("/" + "mnt" + r"/\w"),
        "home-folder path": re.compile("/" + "home" + r"/[a-z_][\w.-]+"),  # one-letter placeholders are fine
    }
    host = socket.gethostname().split(".")[0]
    if len(host) >= 4 and host not in ("localhost", "ubuntu", "debian"):
        patterns["this machine's hostname"] = re.compile(rf"\b{re.escape(host)}\b", re.IGNORECASE)
    found = []
    for name in r.stdout.split():
        if name == "uv.lock":
            continue
        try:
            text = (ROOT / name).read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for what, rx in patterns.items():
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                found.append(f"{name}:{line}: {what}")
    assert not found, "machine details in the repo (PLAN rule 11):\n" + "\n".join(found)


def test_engine_upgrade_builds_beside_the_old_env_and_switches_after_the_check(tmp_path):
    import time
    assert _install(tmp_path).returncode == 0
    link = tmp_path / "ceph/code-on-vllm"
    first = os.readlink(link)
    time.sleep(1.1)  # dated folder names have one-second resolution
    r = _install(tmp_path, {"FAKE_BROKEN": "1"}, upgrade=True)  # a broken build never becomes current
    assert r.returncode == 3 and os.readlink(link) == first and "still points at the previous one" in r.stderr
    time.sleep(1.1)
    r = _install(tmp_path, upgrade=True)
    assert r.returncode == 0 and os.readlink(link) != first
    assert (tmp_path / "ceph" / first).is_dir() and "kept for rollback" in r.stdout  # running sessions keep theirs


def test_engine_install_needs_no_gpu_type():
    import inspect
    from code_on import cli, envbuild
    assert "gpu_type" not in inspect.signature(cli.engine_install).parameters
    assert "nvidia-smi" not in envbuild.SCRIPT


# ---------- GPU choice, agents, walltime ----------
def test_picker_prefers_lower_tier_over_a100():
    """A model too big for the 20 GB cards goes to an l40s (tier 2) before an a100 (tier 3)."""
    from code_on import config, models
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    m = models.Model("Big", "/b", 24_000_000_000, {"num_hidden_layers": 40, "num_attention_heads": 32,
                                                   "num_key_value_heads": 8, "head_dim": 128})
    assert models.pick_gpu_type(p, m)["gres"] == "l40s"
    small = models.Model("Small", "/s", 4_000_000_000, {"num_hidden_layers": 36, "num_attention_heads": 32,
                                                        "num_key_value_heads": 8, "head_dim": 128})
    assert models.pick_gpu_type(p, small)["gres"] in ("nvidia_rtx_4000_ada_generation", "a4500")


def test_more_agents_need_more_memory():
    from code_on import config, fit, models
    total, w, kv = 48 * 1024 ** 3, 8_000_000_000, 147456
    one = fit.plan(w, kv, total, total, mem_fraction=0.9, max_context=131072, min_context=16384)
    three = fit.plan(w, kv, total, total, mem_fraction=0.9, max_context=131072, min_context=16384, agents=3)
    assert one["fits"] and three["fits"] and three["context"] < one["context"]
    assert w + 3 * three["context"] * kv + VLLM_OVERHEAD <= three["gpu_util"] * total  # room for all three
    assert not fit.plan(w, kv, 16 * 1024 ** 3, 16 * 1024 ** 3, mem_fraction=0.9, max_context=131072,
                        min_context=32768, agents=4)["fits"]
    config.write_shipped_profile("hpc", {"session.agents": 4, "session.min_context": 32768})  # 4 x 32k: ~19 GB of KV
    p = config.load_profile("hpc")
    small = models.Model("Small", "/s", 4_000_000_000, {"num_hidden_layers": 36, "num_attention_heads": 32,
                                                        "num_key_value_heads": 8, "head_dim": 128})
    assert models.pick_gpu_type(p, small)["gres"] not in ("nvidia_rtx_4000_ada_generation", "a4500")


def test_walltime_capped_at_three_days_unless_the_profile_says_so():
    from code_on import config
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    assert p["slurm"]["walltime"] == "3-00:00:00" and p["limits"]["max_walltime"] == "3-00:00:00"
    config.write_shipped_profile("hpc", {"slurm.walltime": "5-00:00:00"})
    with pytest.raises(config.ConfigError, match="max_walltime"):
        config.load_profile("hpc")
    config.write_shipped_profile("hpc", {"slurm.walltime": "5-00:00:00", "limits.max_walltime": "7-00:00:00"})
    assert config.load_profile("hpc")["slurm"]["walltime"] == "5-00:00:00"


def test_watchdog_expands_home_in_engine_vllm(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "code_on"))
    monkeypatch.syspath_prepend(str(ROOT / "code_on" / "remote"))
    import watchdog
    wd = watchdog.Watchdog.__new__(watchdog.Watchdog)
    argv = wd.resolve_bin({"argv": ["nice", "~/.local/bin/vllm", "serve", "/models/x"]})
    assert argv[1] == os.path.expanduser("~/.local/bin/vllm") and argv[3] == "/models/x"


# ---------- FlashInfer's precompiled kernels (engine install) ----------
def _site(root: Path, flashinfer=None, cubin=None, jit=None, cuda=None) -> Path:
    """A fake site-packages: dist-info metadata plus empty packages, enough for KCHECK."""
    root.mkdir(parents=True, exist_ok=True)
    for dist, mod, ver in (("flashinfer_python", "flashinfer", flashinfer), ("flashinfer_cubin", "flashinfer_cubin", cubin),
                           ("flashinfer_jit_cache", "flashinfer_jit_cache", jit)):
        if ver:
            (root / mod).mkdir(exist_ok=True)
            (root / mod / "__init__.py").write_text("")
            di = root / f"{dist}-{ver}.dist-info"
            di.mkdir(exist_ok=True)
            (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist.replace('_', '-')}\nVersion: {ver}\n")
    if cuda:
        (root / "torch").mkdir(exist_ok=True)
        (root / "torch" / "__init__.py").write_text("")
        (root / "torch" / "version.py").write_text(f"__version__ = '2.9.0'\ncuda: Optional[str] = '{cuda}'\n")
    return root


@pytest.mark.parametrize("kw,ok", [
    ({}, True),                                                                       # no FlashInfer: nothing needed
    ({"flashinfer": "0.7.2.post1", "cuda": "12.8"}, False),                           # kernels missing
    ({"flashinfer": "0.7.2.post1", "cubin": "0.7.2.post1", "cuda": "12.8"}, True),    # old CUDA: cubin is enough
    ({"flashinfer": "0.7.2.post1", "cubin": "0.7.2.post1", "cuda": "13.0"}, False),   # CUDA 12.9+: needs jit-cache too
    ({"flashinfer": "0.7.2.post1", "cubin": "0.7.2.post1", "jit": "0.7.2.post1+cu130", "cuda": "13.0"}, True),
    ({"flashinfer": "0.7.2.post1", "cubin": "0.6.0", "cuda": "12.8"}, False),         # another FlashInfer's kernels
])
def test_kernel_check_matches_what_vllm_wants(tmp_path, kw, ok):
    from code_on import envbuild
    site = _site(tmp_path / "site", **kw)
    r = subprocess.run([sys.executable, "-S", "-c", envbuild.KCHECK], env={"PYTHONPATH": str(site), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stderr


def _fake_uv_with_kernels(bindir: Path):
    """A uv whose envs have a python that fails KCHECK until FlashInfer's installer has run. Its vllm fails
    like vLLM's CLI does on a CPU-only node, so the install must not depend on it."""
    bindir.mkdir(parents=True)
    py = ('#!/bin/sh\nd=$(dirname "$0")\n'
          'case "$*" in *flashinfer-cubin*) [ -e "$d/../kernels" ]; exit $?;; '
          '*install-cubin-wheel*) echo download-kernels; exit 0;; esac\n'
          'if [ "$1 $2" = "-m flashinfer" ]; then\n'
          '  echo "flashinfer $3 PATH0=${PATH%%:*} check=$FLASHINFER_DISABLE_VERSION_CHECK" >> "$d/../calls"\n'
          '  [ -n "$FAKE_OLD_VLLM" ] && { echo "Error: No such command \'$3\'." >&2; exit 2; }\n'
          '  [ -n "$FAKE_KERNELS_FAIL" ] && exit 1\n  touch "$d/../kernels"; exit 0\nfi\n'
          '[ -z "$FAKE_BROKEN" ] && echo vllm fake\n')
    vllm = ('#!/bin/sh\n'
            '[ -n "$FAKE_OLD_VLLM" ] && { echo "vllm: error: argument subparser: invalid choice: \'download-kernels\' '
            '(choose from chat, serve)" >&2; exit 2; }\n'
            'echo "RuntimeError: Failed to infer device type" >&2; exit 1\n')
    (bindir / "py.tmpl").write_text(py)
    (bindir / "vllm.tmpl").write_text(vllm)
    uv = bindir / "uv"
    uv.write_text('#!/bin/bash\nhere=$(dirname "$0")\n'
                  'if [ "$1" = venv ]; then d="${@: -1}/bin"; mkdir -p "$d"; cp "$here/py.tmpl" "$d/python"; chmod +x "$d/python"; fi\n'
                  'if [ "$1" = pip ]; then d=$(dirname "$4"); cp "$here/vllm.tmpl" "$d/vllm"; chmod +x "$d/vllm"; fi\n')
    uv.chmod(0o755)


def _install_k(tmp_path, env=None, kernels=True, upgrade=False):
    from code_on import envbuild
    if not (tmp_path / "bin/uv").exists():
        _fake_uv_with_kernels(tmp_path / "bin")
    (tmp_path / "ceph").mkdir(exist_ok=True)
    s = envbuild.script(str(tmp_path / "ceph"), "~/python_envs", upgrade=upgrade, kernels=kernels)
    s = s.replace("curl -LsSf", "false && curl")
    base = {"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "HOME": str(tmp_path), **(env or {})}
    return subprocess.run(["bash", "-c", s], env=base, capture_output=True, text=True, timeout=30)


def test_new_env_gets_the_kernels_before_it_becomes_current(tmp_path):
    r = _install_k(tmp_path)
    assert r.returncode == 0, r.stderr
    env = tmp_path / "ceph" / os.readlink(tmp_path / "ceph/code-on-vllm")
    assert "kernels: installed" in r.stdout and (env / "kernels").exists()
    assert r.stdout.index("kernels: installed") < r.stdout.index("vllm ready:")
    call = (env / "calls").read_text()
    assert f"PATH0={tmp_path}/bin" in call and "check=1" in call  # code-on's uv first, so its cache is used
    assert "flashinfer download-kernels" in call                  # FlashInfer's own installer, not the vllm CLI


def test_existing_env_without_kernels_gets_them_added_in_place(tmp_path):
    assert _install_k(tmp_path, kernels=False).returncode == 0
    link = tmp_path / "ceph/code-on-vllm"
    first = os.readlink(link)
    assert not (tmp_path / "ceph" / first / "kernels").exists()
    r = _install_k(tmp_path)
    assert r.returncode == 0 and "building" not in r.stdout and "already installed" in r.stdout, r.stdout + r.stderr
    assert "kernels: installed" in r.stdout and os.readlink(link) == first and (tmp_path / "ceph" / first / "kernels").exists()
    r = _install_k(tmp_path)  # a third time: nothing at all
    assert "adding FlashInfer" not in r.stdout and (tmp_path / "ceph" / first / "calls").read_text().count("flashinfer") == 1


def test_kernel_download_failure_doesnt_fail_the_install(tmp_path):
    r = _install_k(tmp_path, {"FAKE_KERNELS_FAIL": "1"})
    assert r.returncode == 0 and "couldn't add the precompiled kernels" in r.stdout and "vllm ready:" in r.stdout


def test_vllm_too_old_for_download_kernels_says_so(tmp_path):
    r = _install_k(tmp_path, {"FAKE_OLD_VLLM": "1"})
    assert r.returncode == 0 and "vllm ready:" in r.stdout, r.stdout + r.stderr
    assert "too old to install the precompiled kernels" in r.stdout and "--upgrade" in r.stdout
    assert "couldn't add the precompiled kernels" not in r.stdout


def test_no_kernels_skips_the_download(tmp_path):
    r = _install_k(tmp_path, kernels=False)
    assert r.returncode == 0 and "adding FlashInfer" not in r.stdout
    assert not list((tmp_path / "ceph").glob("code-on-vllm-*/calls"))


def test_quick_check_reports_kernels(tmp_path):
    from code_on import envbuild
    assert _install_k(tmp_path, kernels=False).returncode == 0
    roots = [str(tmp_path / "nothing"), str(tmp_path / "ceph")]
    out = subprocess.run(["bash", "-c", envbuild.quick_check(roots)], capture_output=True, text=True).stdout.split()
    assert out == [str(tmp_path / "ceph/code-on-vllm/bin/vllm"), "kernels-missing"]
    assert _install_k(tmp_path).returncode == 0
    out = subprocess.run(["bash", "-c", envbuild.quick_check(roots)], capture_output=True, text=True).stdout.split()
    assert out[1] == "kernels-ok"
    assert subprocess.run(["bash", "-c", envbuild.quick_check([str(tmp_path / "x")])],
                          capture_output=True, text=True).stdout == ""


# ---------- loading stages shown while the engine starts ----------
def test_loading_stage_from_vllm_log():
    sys.path.insert(0, str(ROOT / "code_on"))
    sys.path.insert(0, str(ROOT / "code_on" / "remote"))
    import watchdog
    log = ("INFO non-default args: {...}\n"
           "Loading safetensors checkpoint shards:   6% Completed | 1/18 [00:00<00:09]\r"
           "Loading safetensors checkpoint shards:  11% Completed | 2/18 [00:01<00:08]")
    assert watchdog.stage_from_log(log) == "loading weights 2/18"
    log += "\nINFO Loading weights took 7.58 seconds\nINFO [backbone] Starting torch.compile\n"
    assert watchdog.stage_from_log(log).startswith("compiling the model")
    log += "2026 - INFO - flashinfer.jit: Building JIT module sampling; this can take several minutes\n"
    assert "FlashInfer" in watchdog.stage_from_log(log) and "engine install" in watchdog.stage_from_log(log)
    log += "Capturing CUDA graphs (PIECEWISE):  25%|██▌       | 1/4 [00:17<00:51, 17.32s/it]"
    assert watchdog.stage_from_log(log) == "capturing CUDA graphs 1/4"
    log += "\nINFO Starting vLLM server on http://127.0.0.1:1234\n"
    assert watchdog.stage_from_log(log) == "starting the API server"
    assert watchdog.stage_from_log("") is None and watchdog.stage_from_log("some other output\n") is None


def test_fit_says_when_the_model_context_window_is_the_limit():
    from code_on import fit
    p = fit.plan(4_000_000, 1000, 80 * 2**30, 80 * 2**30, mem_fraction=0.9, max_context=65536,
                 min_context=16384, model_max=2048)
    assert not p["fits"] and "context window is 2k" in p["reason"] and "min_context" in p["reason"]


# ---------- following SLURM jobs ----------
def test_squeue_line_parses_and_reasons_read_plainly():
    from code_on import slurmjobs as sj
    j = sj.parse("PENDING|ReqNodeNotAvail, UnavailableNodes:enc1-node[1-13]|N/A|0:00||cpu")
    assert j["state"] == "PENDING" and j["start"] == "" and j["partition"] == "cpu"
    assert "unavailable right now" in sj.explain(j["reason"], j["partition"])
    assert "the cpu partition" in sj.explain(j["reason"], "cpu")
    assert "the cpu and cpu_backfill partitions are" in sj.explain(j["reason"], "cpu,cpu_backfill")
    assert "ahead of it" in sj.explain("Priority")
    assert "next in line" in sj.explain("Resources")
    assert "per-user" in sj.explain("QOSMaxJobsPerUserLimit")
    assert "never start" in sj.explain("PartitionTimeLimit")
    assert sj.explain("SomethingNew") == "waiting"
    assert sj.parse("") == {}
    assert sj.nice_time("2099-01-02T03:04:05") == "on 2099-01-02 at 03:04"
    assert sj.summary({}) == "finished"
    assert "running on n1" == sj.summary(sj.parse("RUNNING|None|N/A|1:00|n1|cpu"))


def test_log_lines_skip_package_lists_and_progress_redraws():
    from code_on import slurmjobs as sj
    text = "building: /x\nResolved 3 packages\n + torch==2.9\n + vllm==0.28\n\n10%\r50%\r100%\nchecking the new env"
    assert sj.log_lines(text) == ["building: /x", "Resolved 3 packages", "100%", "checking the new env"]


def test_follow_reports_each_phase_once(monkeypatch):
    from types import SimpleNamespace
    from rich.console import Console
    from code_on import slurmjobs as sj, ui
    monkeypatch.setattr(sj.time, "sleep", lambda s: None)
    sep = "@@code-on@@"
    polls = iter([
        ("PENDING|Priority|N/A|0:00||cpu", ""),
        ("PENDING|Priority|N/A|0:00||cpu", ""),
        ("PENDING|ReqNodeNotAvail, UnavailableNodes:n[1-3]|2099-01-01T12:00:00|0:00||cpu", ""),
        ("RUNNING|None|N/A|0:10|n2|cpu", "building: /env\n + torch==2.9\nhalf"),
        ("RUNNING|None|N/A|0:20|n2|cpu", "halfline done\nvllm ready: /env/bin/vllm\n"),
        ("", ""),
    ])
    seen_cmds = []

    def run(cmd, timeout=None):
        seen_cmds.append(cmd)
        q, log = next(polls)
        return SimpleNamespace(stdout=f"{q}\n{sep}\n{log}", stderr="", returncode=0)

    con = Console(record=True, width=300)
    monkeypatch.setattr(ui, "console", con)
    last = sj.follow(SimpleNamespace(run=run), "42", "Install", "/run/install.out", console=con)
    out = con.export_text()
    assert out.count("waiting in the queue: other jobs are ahead") == 1          # repeated polls don't repeat it
    assert "the nodes in the cpu partition are unavailable right now" in out and "on 2099-01-01 at 12:00" in out
    assert "Install job 42 started on n2" in out
    assert "building: /env" in out and "torch==" not in out
    assert "halfline done" in out and "vllm ready" in out                       # a half line waits to be complete
    assert last["state"] == "RUNNING"
    assert "tail -n +3 " in seen_cmds[4]                                       # resumes at the half line


def test_queued_session_says_why_in_plain_words():
    from code_on import cli
    text = cli.describe({"state": "queued", "detail": "Resources", "job": "7", "partition": "gpu",
                         "start": "2099-01-01T09:30:00"})
    assert "next in line" in text and "on 2099-01-01 at 09:30" in text and "job 7" in text


def test_cpu_jobs_use_every_cpu_partition_the_cluster_has():
    from types import SimpleNamespace
    from code_on import slurmjobs as sj
    tr = lambda out: SimpleNamespace(run=lambda cmd, timeout=None: SimpleNamespace(stdout=out, stderr="", returncode=0))
    assert sj.cpu_partitions(tr("cpu*\ngpu\ncpu_backfill\n"), ["cpu", "cpu_backfill"]) == "cpu,cpu_backfill"
    assert sj.cpu_partitions(tr("cpu*\ngpu\n"), ["cpu", "cpu_backfill"]) == "cpu"          # missing one dropped
    assert sj.cpu_partitions(tr(""), ["cpu", "cpu_backfill"]) == "cpu,cpu_backfill"          # no sinfo: as is
    assert sj.cpu_partitions(tr("batch*\n"), ["cpu"]) == "cpu"                              # never empty


def test_cpu_partitions_setting_is_checked():
    from code_on import config
    config.write_shipped_profile("hpc")
    hpc = config.load_profile("hpc")
    assert hpc["slurm"]["cpu_partitions"] == ["cpu", "cpu_backfill"] and not config.validate(hpc)
    hpc.data["slurm"]["cpu_partitions"] = "cpu,cpu_backfill"
    assert any("cpu_partitions" in e for e in config.validate(hpc))


# ---------- what the cluster allows: one GPU, agent cap, weight formats ----------
GPT_OSS_120B = {"num_hidden_layers": 36, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64,
                "layer_types": ["sliding_attention", "full_attention"] * 18, "max_position_embeddings": 131072,
                "quantization_config": {"quant_method": "mxfp4"}}


QWEN3_CODER_NEXT_FP8 = {"num_hidden_layers": 48, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                        "full_attention_interval": 4, "max_position_embeddings": 262144,
                        "quantization_config": {"quant_method": "fp8"}}


def test_gpt_oss_120b_goes_on_two_l40s_or_one_h100_with_lowp():
    from code_on import config, models
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    m = models.Model("openai/gpt-oss-120b", "/x", 65_000_000_000, GPT_OSS_120B)
    f = models.fit_for(p, m, [])
    assert f["fits"] and (f["gpu_type"], f["gpus"], f["partition"]) == ("l40s", 2, "gpu")
    assert models.gpu_label(f) == "2× l40s" and f["context"] == 65536
    p.data["slurm"]["lowp"] = True  # fewest GPUs first: one 80 GB card, not the scarcer h200
    f = models.fit_for(p, m, [])
    assert (f["gpu_type"], f["gpus"]) == ("h100", 1)


def test_qwen3_coder_next_needs_lowp_or_four_gpus_and_says_so():
    from code_on import config, models
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    m = models.Model("Qwen/Qwen3-Coder-Next-FP8", "/x", 82_000_000_000, QWEN3_CODER_NEXT_FP8)
    f = models.fit_for(p, m, [])
    assert not f["fits"] and "h200" in f["reason"] and "slurm.lowp = true" in f["reason"]
    p.data["slurm"]["lowp"] = True
    assert models.gpu_label(models.fit_for(p, m, [])) == "h200"
    p.data["slurm"]["lowp"] = False
    p.data["limits"]["max_gpus"] = 4
    assert models.gpu_label(models.fit_for(p, m, [])) == "4× l40s"


def test_hybrid_attention_counts_only_attention_layers():
    from code_on import fit
    assert fit.kv_bytes_per_token(QWEN3_CODER_NEXT_FP8) == 2 * 12 * 2 * 256 * 2


def test_very_large_models_are_refused_on_slurm():
    from code_on import config, models
    config.write_shipped_profile("hpc", {"slurm.lowp": True, "limits.max_gpus": 4})
    p = config.load_profile("hpc")
    for name, size in [("moonshotai/Kimi-K2", 600_000_000_000), ("Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", 480e9),
                       ("Qwen/Qwen3-Coder-Next", 160e9)]:
        f = models.fit_for(p, models.Model(name, "/x", int(size), GPT_OSS_120B), [])
        assert not f["fits"] and "max_weights_gb" in f["reason"], name
    for over, msg in [({"limits.max_gpus": 8}, "limits.max_gpus must be 1 to 4"),
                      ({"limits.max_weights_gb": 400}, "at most 160")]:
        config.write_shipped_profile("hpc", over)
        with pytest.raises(config.ConfigError, match=msg):
            config.load_profile("hpc")


def test_two_gpus_only_when_one_isnt_enough_and_the_model_splits():
    from code_on import config, fit, models
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    m = models.Model("Big", "/b", 24_000_000_000, {"num_hidden_layers": 40, "num_attention_heads": 32,
                                                   "num_key_value_heads": 8, "head_dim": 128})
    assert models.fit_for(p, m, [])["gpus"] == 1
    odd = {"num_hidden_layers": 40, "num_attention_heads": 30, "num_key_value_heads": 6, "head_dim": 128}
    assert fit.tp_ok(odd, 2) and not fit.tp_ok(odd, 4) and not fit.tp_ok({**odd, "num_attention_heads": 25}, 2)
    assert fit.kv_shards(QWEN3_CODER_NEXT_FP8, 4) == 2  # two KV heads: copied on the other two GPUs
    one = fit.plan(60_000_000_000, 100_000, 48 * 10**9, 48 * 10**9, mem_fraction=0.92, max_context=65536,
                   min_context=16384)
    two = fit.plan(60_000_000_000, 100_000, 48 * 10**9, 48 * 10**9, mem_fraction=0.92, max_context=65536,
                   min_context=16384, gpus=2, shards=2)
    assert not one["fits"] and two["fits"] and "per GPU" not in one["reason"]


def test_multi_gpu_job_asks_for_all_its_gpus_cpus_and_memory():
    from code_on import config, engines, models
    from code_on.targets.slurm import render_sbatch
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    s = render_sbatch(p, "abc", "/r", "/r/spec.json", {"partition": "gpu", "gpu_type": "l40s", "gpus": 2,
                                                       "weights_bytes": 65_000_000_000})
    assert "--gres=gpu:l40s:2" in s and "--cpus-per-task=16" in s and "--mem=128G" in s
    s = render_sbatch(p, "abc", "/r", "/r/spec.json", {"partition": "gpu", "gpu_type": "l40s", "gpus": 4})
    assert "--gres=gpu:l40s:2" in s  # never above limits.max_gpus
    m = models.Model("openai/gpt-oss-120b", "/x", 65_000_000_000, GPT_OSS_120B)
    argv = engines.spec(p, m, 2)["argv"]
    assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
    assert "--tensor-parallel-size" not in engines.spec(p, m)["argv"]


def test_older_hpc_profiles_get_max_per_node_from_the_shipped_one():
    from code_on import config
    config.write_shipped_profile("hpc")
    p = config.load_profile("hpc")
    for g in p.data["slurm"]["gpu_types"]:
        g.pop("max_per_node", None)
    by = {g["gres"]: g["max_per_node"] for g in p.gpu_types()}
    assert by["l40s"] == 8 and by["nvidia_rtx_4000_ada_generation"] == 1
    p.data["slurm"]["gpu_types"].append({"gres": "new_card", "vram_gb": 24, "partitions": ["gpu"]})
    assert p.gpu_types()[-1]["max_per_node"] == 1


def test_watchdog_sizes_on_the_least_free_of_its_gpus(monkeypatch):
    from code_on.remote import watchdog
    out = "49140, 40000, 8.9\n49140, 30000, 8.9\n"
    monkeypatch.setattr(watchdog.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    g = watchdog.gpu_info(2)
    assert g["free"] == 30000 * 1024 * 1024 and g["count"] == 2
    assert watchdog.gpu_info(4) is None  # fewer GPUs than the job asked for


def test_fp4_weights_need_blackwell():
    from code_on import config, fit, models
    nv = {**GPT_OSS_120B, "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
    ct = {**GPT_OSS_120B, "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}}
    assert fit.min_compute_cap(nv) == fit.min_compute_cap(ct) == 10.0
    assert fit.min_compute_cap(GPT_OSS_120B) == 0 and fit.min_compute_cap({}) == 0
    config.write_shipped_profile("hpc", {"slurm.lowp": True})
    p = config.load_profile("hpc")
    small = models.Model("nvidia/Small-NVFP4", "/x", 4_000_000_000, nv)
    f = models.fit_for(p, small, [])
    assert not f["fits"] and "Blackwell" in f["reason"]
    gpu = [{"total": 48 * 1024 ** 3, "free": 48 * 1024 ** 3, "compute_cap": "8.9"}]
    config.write_shipped_profile("workstation")
    w = config.load_profile("workstation")
    w.data["engine"].pop("fixed_context", None)
    assert "Blackwell" in models.fit_for(w, small, gpu)["reason"]


def test_scan_keeps_what_tells_fp4_apart():
    from code_on.remote.scan import slim
    q = slim({"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "big": [1] * 9}})
    assert q["quantization_config"] == {"quant_method": "modelopt", "quant_algo": "NVFP4"}


def test_agents_are_capped():
    from code_on import config
    config.write_shipped_profile("hpc", {"session.agents": 5})
    with pytest.raises(config.ConfigError, match="limits.max_agents"):
        config.load_profile("hpc")
    config.write_shipped_profile("hpc", {"session.agents": 4})
    assert config.load_profile("hpc")["limits"]["max_agents"] == 4


def test_too_many_agents_is_named_as_the_reason():
    from code_on import config, models
    config.write_shipped_profile("hpc", {"session.agents": 4, "session.min_context": 131072,
                                         "session.max_context": 131072, "slurm.lowp": True})
    p = config.load_profile("hpc")
    # One wide KV head (~295 KB per token, copied on every GPU): one agent fits on 2× h200, four never do
    dense = {**GPT_OSS_120B, "layer_types": ["full_attention"] * 36, "num_key_value_heads": 1, "head_dim": 2048}
    m = models.Model("org/Dense-100GB", "/x", 100_000_000_000, dense)
    f = models.fit_for(p, m, [])
    assert not f["fits"] and "session.agents" in f["reason"]
