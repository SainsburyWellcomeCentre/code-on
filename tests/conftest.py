import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
FAKE_ENGINE = TESTS / "fake_engine.py"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_model(root: Path, name: str, layers=2, kv=2, heads=4, hidden=64, max_pos=40960, size=1_000_000) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({
        "architectures": ["FakeForCausalLM"], "num_hidden_layers": layers, "num_attention_heads": heads,
        "num_key_value_heads": kv, "hidden_size": hidden, "max_position_embeddings": max_pos,
        "torch_dtype": "bfloat16"}))
    with open(d / "model.safetensors", "wb") as f:
        f.truncate(size)
    (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{% if tools %}{{ tools }}{% endif %}"}))
    return d


class CodeOn:
    """Runs the CLI in a private CODE_ON_HOME."""

    def __init__(self, home: Path, port: int, extra_env: dict | None = None):
        self.home, self.port = home, port
        # A private HOME too, so "~/python_envs" and friends never reach the real home folder.
        user_home = home.parent / "user-home"
        user_home.mkdir(parents=True, exist_ok=True)
        self.env = {**os.environ, "HOME": str(user_home), "CODE_ON_HOME": str(home), "CODE_ON_PORT": str(port),
                    "CODE_ON_WATCHDOG_POLL": "0.3", "COLUMNS": "120", **(extra_env or {})}
        for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN"):
            self.env.pop(k, None)

    def __call__(self, *args, check=True, timeout=120, input=None, env=None, cwd=None):
        r = subprocess.run([sys.executable, "-m", "code_on", *args], env={**self.env, **(env or {})},
                           capture_output=True, text=True, timeout=timeout, input=input, cwd=cwd)
        if check and r.returncode != 0:
            raise AssertionError(f"code-on {' '.join(args)} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        return r

    @property
    def profiles(self) -> Path:
        return self.home / "config" / "profiles"

    def write_profile(self, name: str, text: str) -> None:
        self.profiles.mkdir(parents=True, exist_ok=True)
        (self.profiles / f"{name}.toml").write_text(text)

    def daemon_info(self) -> dict:
        return json.loads((self.home / "state" / "daemon.json").read_text())

    def gateway(self) -> tuple[str, str]:
        info = self.daemon_info()
        return f"http://127.0.0.1:{info['port']}", info["token"]

    def status(self) -> dict:
        import httpx
        info = self.daemon_info()
        return httpx.get(f"http://127.0.0.1:{info['port']}/_code-on/status",
                         headers={"Authorization": f"Bearer {info['control_token']}"}, timeout=10).json()

    def wait_state(self, want: str, timeout=30) -> dict:
        t0 = time.time()
        st = {}
        while time.time() - t0 < timeout:
            st = self.status()
            if st.get("state") == want:
                return st
            time.sleep(0.2)
        raise AssertionError(f"state never became {want}: {st}")

    def down(self):
        self("down", check=False, timeout=90)


def fake_engine_command(log: Path | None = None, delay: float = 0.5) -> str:
    cmd = ["python3", str(FAKE_ENGINE), "--port", "{port}", "--host", "{host}", "--served-model-name", "{served_name}",
           "--max-model-len", "{max_model_len}", "--delay", str(delay)]
    if log:
        cmd += ["--log", str(log)]
    return json.dumps(cmd)


# Folders in the real home that code-on could write to. Tests must leave them exactly as they were.
REAL_HOME_GUARDED = ["python_envs", ".local/bin", ".local/share/uv/tools", ".code-on"]


def _listing() -> dict:
    home = Path(os.path.expanduser("~"))
    out = {}
    for rel in REAL_HOME_GUARDED:
        d = home / rel
        out[rel] = sorted(p.name for p in d.iterdir()) if d.is_dir() else None
    return out


@pytest.fixture(scope="session", autouse=True)
def real_home_untouched():
    """Fail the run if any test added or removed something in the real home's code-on-relevant folders."""
    before = _listing()
    yield
    after = _listing()
    changed = {k: (before[k], after[k]) for k in before if before[k] != after[k]}
    assert not changed, f"tests changed the real home folder: {changed}"


@pytest.fixture
def models_dir(tmp_path) -> Path:
    root = tmp_path / "models"
    make_model(root, "Qwen3-Tiny")
    make_model(root, "Llama-3-Mini")
    return root


@pytest.fixture
def code_on(tmp_path):
    c = CodeOn(tmp_path / "home", free_port())
    yield c
    c.down()


@pytest.fixture
def local_profile(code_on, models_dir, tmp_path):
    log = tmp_path / "engine-requests.jsonl"
    code_on("setup", "--defaults")
    code_on.write_profile("fake", f'''
type = "local"
[paths]
model_dir = "{models_dir}"
[engine]
name = "custom"
command = {fake_engine_command(log)}
fixed_context = 32768
[session]
idle_timeout_min = 30
''')
    return log


# ---------- user-level sshd for real SSH tests (no root needed) ----------
@pytest.fixture(scope="session")
def sshd(tmp_path_factory):
    if not shutil.which("sshd") and not Path("/usr/sbin/sshd").exists():
        pytest.skip("sshd not installed")
    d = tmp_path_factory.mktemp("sshd")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "host_key")], check=True)
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(d / "client_key")], check=True)
    shutil.copy(d / "client_key.pub", d / "authorized_keys")
    port = free_port()
    (d / "sshd_config").write_text(f"""
Port {port}
ListenAddress 127.0.0.1
HostKey {d}/host_key
AuthorizedKeysFile {d}/authorized_keys
PidFile {d}/sshd.pid
UsePAM no
StrictModes no
PasswordAuthentication no
KbdInteractiveAuthentication no
AllowTcpForwarding yes
PermitTunnel no
Subsystem sftp internal-sftp
""")
    known = d / "known_hosts"
    pub = (d / "host_key.pub").read_text().split()
    known.write_text(f"[127.0.0.1]:{port} {pub[0]} {pub[1]}\n")
    (d / "ssh_config").write_text(f"""
Host *
  IdentityFile {d}/client_key
  IdentitiesOnly yes
  UserKnownHostsFile {known}
  StrictHostKeyChecking yes
  PasswordAuthentication no
  KbdInteractiveAuthentication no
""")
    sshd_bin = shutil.which("sshd") or "/usr/sbin/sshd"
    proc = subprocess.Popen([sshd_bin, "-D", "-e", "-f", str(d / "sshd_config")], stderr=open(d / "sshd.log", "w"))
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.skip("could not start a user-level sshd: " + (d / "sshd.log").read_text()[-300:])
    r = subprocess.run(["ssh", "-F", str(d / "ssh_config"), "-p", str(port), "127.0.0.1", "echo ok"],
                       capture_output=True, text=True, timeout=20)
    if r.stdout.strip() != "ok":
        proc.kill()
        pytest.skip("user-level sshd refused login: " + r.stderr[-300:])
    yield {"port": port, "config": str(d / "ssh_config"), "dir": d}
    proc.terminate()
    proc.wait(timeout=10)
