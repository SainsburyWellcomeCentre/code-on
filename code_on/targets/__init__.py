"""Targets: where the engine runs. local and ssh launch the watchdog directly; slurm submits a job."""
from __future__ import annotations

import hashlib
import json
import shlex
import time
from pathlib import Path

from .. import paths, transport
from ..config import Profile

REMOTE = Path(__file__).resolve().parent.parent / "remote"
SHIPPED = ("watchdog.py",)


class TargetError(Exception):
    pass


class Target:
    def __init__(self, profile: Profile, tr=None):
        self.profile = profile
        self.tr = tr or transport.for_profile(profile)
        self._run_dir: str | None = None

    # ---------- files on the target ----------
    @property
    def run_dir(self) -> str:
        if self._run_dir is None:
            rd = self.profile.expand(self.profile["paths"]["run_dir"])
            if self.profile.kind == "local" and rd == "~/.code-on":
                rd = str(paths.state_dir() / "run")
            if rd.startswith("~"):
                home = self.tr.run("printf %s \"$HOME\"", check=True).stdout.strip()
                rd = home + rd[1:]
            self._run_dir = rd
        return self._run_dir

    def sessions(self) -> str:
        return f"{self.run_dir}/sessions"

    def write(self, path: str, content: str, mode: str = "600") -> None:
        d = path.rsplit("/", 1)[0]
        self.tr.run(f"umask 077; mkdir -p {shlex.quote(d)} && cat > {shlex.quote(path)}.tmp && "
                    f"chmod {mode} {shlex.quote(path)}.tmp && mv {shlex.quote(path)}.tmp {shlex.quote(path)}",
                    input=content, check=True)

    def install(self) -> None:
        """Copy the watchdog and fit maths to run_dir (skipped when unchanged)."""
        files = {n: (REMOTE / n).read_text() for n in SHIPPED}
        files["fit.py"] = (REMOTE.parent / "fit.py").read_text()
        digest = hashlib.sha1("".join(files[k] for k in sorted(files)).encode()).hexdigest()[:12]
        stamp = f"{self.run_dir}/.version"
        r = self.tr.run(f"cat {shlex.quote(stamp)} 2>/dev/null")
        if r.stdout.strip() == digest:
            return
        for name, text in files.items():
            self.write(f"{self.run_dir}/{name}", text, "600")
        self.write(stamp, digest + "\n", "600")

    def read_state(self, session: str) -> dict | None:
        r = self.tr.run(f"cat {shlex.quote(self.sessions())}/{session}.state.json 2>/dev/null", timeout=30)
        try:
            return json.loads(r.stdout) if r.stdout.strip() else None
        except ValueError:
            return None

    def send(self, session: str, cmd: dict) -> None:
        cmd = {**cmd, "id": int(time.time() * 1000)}
        self.write(f"{self.sessions()}/{session}.cmd.json", json.dumps(cmd))

    def engine_log(self, session: str, lines: int = 80) -> str:
        r = self.tr.run(f"tail -n {lines} {shlex.quote(self.sessions())}/{session}.engine.log 2>/dev/null")
        return r.stdout

    def prepare(self, session: str, spec: dict, api_key: str) -> str:
        self.install()
        s = self.sessions()
        self.write(f"{s}/{session}.key", api_key + "\n")
        spec = {**spec, "run_dir": self.run_dir, "api_key_file": f"{s}/{session}.key", "session": session}
        self.tr.run(f"rm -f {shlex.quote(s)}/{session}.state.json {shlex.quote(s)}/{session}.cmd.json")
        path = f"{s}/{session}.spec.json"
        self.write(path, json.dumps(spec))
        return path

    # ---------- lifecycle (overridden by slurm) ----------
    default_bind = "127.0.0.1"

    @property
    def bind(self) -> str:
        return self.profile["target"].get("bind") or self.default_bind

    def start(self, session: str, spec: dict, api_key: str, *, gpu: dict | None = None) -> dict:
        path = self.prepare(session, spec, api_key)
        py = self.profile["target"]["python"]
        wd = shlex.quote(f"{self.run_dir}/watchdog.py")
        out = shlex.quote(f"{self.sessions()}/{session}.watchdog.log")
        self.tr.run(f"cd {shlex.quote(self.run_dir)} || exit 1; nohup setsid {py} {wd} {shlex.quote(path)} "
                    f"> {out} 2>&1 < /dev/null &", check=True, timeout=30)
        return {}

    def status(self, session: str, info: dict) -> dict:
        """Watchdog state plus scheduler state. Keys: state, host, port, model, error..."""
        st = self.read_state(session) or {"state": "starting"}
        if st.get("state") in ("starting", "loading", "ready") and st.get("pid"):
            r = self.tr.run(f"kill -0 {int(st['pid'])} 2>/dev/null && echo alive")
            if "alive" not in r.stdout and (self.read_state(session) or {}).get("state") not in ("stopped", "failed"):
                st = {**st, "state": "failed", "error": "watchdog is gone. Logs: code-on logs"}
        return st

    def address(self, st: dict) -> tuple[str, int]:
        """Where the engine listens, as seen from the target login host."""
        return "127.0.0.1", int(st["port"])

    def stop(self, session: str, info: dict) -> None:
        try:
            self.send(session, {"action": "stop"})
        except transport.TransportError:
            return
        for _ in range(40):
            st = self.read_state(session) or {}
            if st.get("state") in ("stopped", "failed", None) or not st:
                break
            time.sleep(1)
        st = self.read_state(session) or {}
        if st.get("pid") and st.get("state") not in ("stopped",):
            self.tr.run(f"kill {int(st['pid'])} 2>/dev/null; true")


def for_profile(profile: Profile, tr=None) -> Target:
    if profile["type"] == "slurm":
        from .slurm import Slurm
        return Slurm(profile, tr)
    return Target(profile, tr)
