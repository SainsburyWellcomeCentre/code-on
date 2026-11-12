"""Real Claude Code and opencode through code-on, against the fake engine.

Also the no-footprint check (PLAN standing rule 10): with a fresh HOME, nothing may appear
outside code-on's own folders, and the project folder must stay as it was. The user's real
opencode folders are snapshotted too, in case a harness resolves home without $HOME.
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import fake_engine_command, free_port, make_model

pytestmark = pytest.mark.harness
REAL_HOME = Path.home()
REAL_OPENCODE = [REAL_HOME / ".config/opencode", REAL_HOME / ".opencode", REAL_HOME / ".local/share/opencode"]


def snapshot(*roots: Path) -> dict:
    out = {}
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            out[str(root)] = root.stat().st_mtime_ns
            continue
        for p in root.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    out[str(p)] = (p.stat().st_mtime_ns, p.stat().st_size)
            except OSError:
                pass
    return out


def tree_hash(root: Path) -> str:
    h = hashlib.sha1()
    for p in sorted(root.rglob("*")):
        h.update(str(p.relative_to(root)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def world(tmp_path):
    for exe in ("claude", "opencode"):
        if not shutil.which(exe):
            pytest.skip(f"{exe} not installed")
    home = tmp_path / "userhome"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("toy project\n")
    models = tmp_path / "models"
    make_model(models, "Qwen3-Tiny")
    make_model(models, "Llama-3-Mini")
    path = os.pathsep.join([str(Path(shutil.which("claude")).parent), str(Path(shutil.which("opencode")).parent),
                            str(Path(sys.executable).parent), "/usr/local/bin", "/usr/bin", "/bin"])
    env = {"HOME": str(home), "PATH": path, "CODE_ON_PORT": str(free_port()), "TERM": "dumb",
           "CODE_ON_WATCHDOG_POLL": "0.3", "LANG": os.environ.get("LANG", "C.UTF-8")}
    if os.environ.get("XDG_RUNTIME_DIR"):
        env["XDG_RUNTIME_DIR"] = os.environ["XDG_RUNTIME_DIR"]

    def run(*args, timeout=180, check=True):
        r = subprocess.run([sys.executable, "-m", "code_on", *args], env=env, cwd=project, capture_output=True,
                           text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        if check and r.returncode != 0:
            raise AssertionError(f"code-on {args} failed:\n{r.stdout}\n{r.stderr}")
        return r

    run("setup", "--defaults")
    prof = home / ".config/code-on/profiles/fake.toml"
    prof.write_text(f'''
type = "local"
[paths]
model_dir = "{models}"
[engine]
name = "custom"
command = {fake_engine_command(tmp_path / "engine.jsonl")}
fixed_context = 32768
''')
    yield {"home": home, "project": project, "run": run, "log": tmp_path / "engine.jsonl"}
    run("down", check=False)


def test_harnesses_work_and_leave_no_footprint(world):
    home, project, run = world["home"], world["project"], world["run"]
    before_home = snapshot(home)
    before_real = snapshot(*REAL_OPENCODE)
    before_project = tree_hash(project)

    r = run("fake", "claude", "-m", "qwen3-tiny", "-p", "Say hello", "--output-format", "text")
    assert "Hello from qwen3-tiny" in r.stdout, r.stdout + r.stderr
    assert "Session ended" in r.stdout  # the model was stopped when claude exited (session.stop_on_exit)

    r = run("fake", "opencode", "-m", "qwen3-tiny", "run", "Say hello", timeout=300)
    assert "Hello from qwen3-tiny" in r.stdout + r.stderr, r.stdout + r.stderr

    # The harnesses' requests went through the gateway with code-on's settings
    log = world["log"].read_text()
    assert '"model": "qwen3-tiny"' in log

    run("down")
    after_home = snapshot(home)
    # ~/.npm is npm's shared download cache (opencode fetches its provider package through it).
    # It holds no harness config or state, plain opencode writes it too, and redirecting it would
    # also redirect npm for every command the agent runs.
    allowed = (str(home / ".config/code-on"), str(home / ".local/state/code-on"), str(home / ".npm/_cacache"))
    stray = sorted(p for p in set(after_home) - set(before_home) if not p.startswith(allowed))
    changed = sorted(p for p in before_home if after_home.get(p) != before_home[p] and not p.startswith(allowed))
    assert not stray, f"files written outside code-on's folders: {stray[:20]}"
    assert not changed, f"files changed outside code-on's folders: {changed[:20]}"
    assert tree_hash(project) == before_project, "the project folder changed"
    assert snapshot(*REAL_OPENCODE) == before_real, "the real opencode folders changed"
    for p in (".claude", ".claude.json", ".config/opencode", ".opencode", ".local/share/opencode"):
        assert not (home / p).exists(), f"{p} was created"
