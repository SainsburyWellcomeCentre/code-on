"""Run commands and open ports on a target: plain OpenSSH (one ControlMaster per profile) or local.

Only this module knows how the login chain works. Everything above sees run() and forward().
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

from . import paths, ui
from .config import Profile


class TransportError(Exception):
    pass


class NeedsAuth(TransportError):
    """The SSH connection is down and only the user can log in again (prompt mode)."""


def _split_host(spec: str, default_user: str) -> tuple[str, str, str | None]:
    user, host = (spec.split("@", 1) if "@" in spec else (default_user, spec))
    port = None
    if host.count(":") == 1:
        host, port = host.split(":")
    return user, host, port


class Local:
    kind = "local"

    def __init__(self, profile: Profile):
        self.profile = profile

    def prefix(self, cmd: str) -> str:
        pp = self.profile["target"]["path_prefix"]
        return f"export PATH={pp}:$PATH; {cmd}" if pp else cmd

    def run(self, cmd: str, *, input: str | None = None, timeout: float = 120, check: bool = False):
        r = subprocess.run(["bash", "-c", self.prefix(cmd)], input=input, capture_output=True, text=True,
                           timeout=timeout)
        if check and r.returncode != 0:
            raise TransportError(ui.redact(r.stderr.strip() or f"command failed: {cmd}"))
        return r

    def alive(self) -> bool:
        return True

    def connect(self, interactive: bool = False) -> None:
        pass

    def forward(self, lport: int, rhost: str, rport: int) -> None:
        raise TransportError("local targets need no forwarding")

    def cancel(self, lport: int, rhost: str, rport: int) -> None:
        pass

    def close(self) -> None:
        pass


class SSH:
    kind = "ssh"

    def __init__(self, profile: Profile):
        self.profile = profile
        a = profile["access"]
        self.a = a
        self.user = a["username"]
        self.ctl = str(paths.ssh_control_dir() / f"{profile.name}.sock")

    # ---------- command building ----------
    def hosts(self) -> list[str]:
        return [_split_host(j, self.user)[1] for j in self.a["jump_hosts"]] + [self.a["host"]]

    def common(self) -> list[str]:
        a, args = self.a, []
        if a["ssh_config"]:
            args += ["-F", os.path.expanduser(a["ssh_config"])]
        if a["identity_file"]:
            args += ["-i", os.path.expanduser(a["identity_file"])]
        for o in a["ssh_options"]:
            args += ["-o", o]
        return args

    def chain_args(self) -> list[str]:
        jumps, chain = self.a["jump_hosts"], self.a["chain"]
        if not jumps or chain == "direct":
            return []
        if chain in ("proxyjump", "auto"):
            specs = []
            for j in jumps:
                u, h, p = _split_host(j, self.user)
                specs.append((f"{u}@" if u else "") + h + (f":{p}" if p else ""))
            return ["-J", ",".join(specs)]
        if chain == "proxycommand":
            if len(jumps) != 1:
                raise TransportError("chain = proxycommand supports exactly one jump host")
            u, h, p = _split_host(jumps[0], self.user)
            inner = ["ssh"] + self.common() + (["-l", u] if u else []) + (["-p", p] if p else []) + [h, "nc", "%h", "%p"]
            return ["-o", "ProxyCommand=" + " ".join(shlex.quote(x) if x not in ("%h", "%p") else x for x in inner)]
        raise TransportError(f"unknown chain {chain!r}")

    def target_args(self) -> list[str]:
        args = ["-p", str(self.a["port"])] if self.a["port"] else []  # 0: ssh's own default or ssh_config
        if self.user:
            args += ["-l", self.user]
        return args + [self.a["host"]]

    def base(self, *extra: str) -> list[str]:
        return ["ssh", "-o", f"ControlPath={self.ctl}", *self.common(), *self.chain_args(), *extra, *self.target_args()]

    def env(self) -> dict:
        env = dict(os.environ)
        if self.a["auth"] == "credentials":
            helper = paths.ensure(paths.state_dir()) / "askpass.sh"
            helper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -m code_on _askpass \"$@\"\n")
            helper.chmod(0o700)
            env.update(SSH_ASKPASS=str(helper), SSH_ASKPASS_REQUIRE="force",
                       CODE_ON_ASKPASS_PROFILE=self.profile.name, CODE_ON_ASKPASS_HOSTS=",".join(self.hosts()),
                       CODE_ON_ASKPASS_STATE=str(paths.state_dir()))
        return env

    # ---------- connection ----------
    def alive(self) -> bool:
        if not Path(self.ctl).exists():
            return False
        r = subprocess.run(["ssh", "-o", f"ControlPath={self.ctl}", "-O", "check", *self.target_args()],
                           capture_output=True, text=True, timeout=15)
        return r.returncode == 0

    def connect(self, interactive: bool = False) -> None:
        """Open the shared connection. Prompt mode needs the user's terminal."""
        if self.alive():
            return
        auth = self.a["auth"]
        if auth == "prompt" and not interactive:
            raise NeedsAuth(f"the SSH connection for {self.profile.name!r} is closed. Run: code-on auth {self.profile.name}")
        opts = ["-M", "-N", "-f", "-o", "ControlMaster=yes", "-o", "ControlPersist=12h",
                "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-o", "NumberOfPasswordPrompts=1",
                "-o", "ExitOnForwardFailure=no"]
        if auth == "key" and not interactive:
            opts += ["-o", "BatchMode=yes"]
        if auth == "credentials":
            (paths.state_dir() / "askpass-attempts.json").unlink(missing_ok=True)
        cmd = self.base(*opts)
        kw = {} if interactive else {"stdin": subprocess.DEVNULL, "capture_output": True, "text": True}
        r = subprocess.run(cmd, env=self.env(), timeout=300, **kw)
        if r.returncode != 0:
            detail = (getattr(r, "stderr", "") or "").strip()
            raise TransportError(ui.redact(f"SSH login to {self.profile.name!r} failed" + (f": {detail}" if detail else "")))
        (paths.state_dir() / "askpass-attempts.json").unlink(missing_ok=True)

    def run(self, cmd: str, *, input: str | None = None, timeout: float = 120, check: bool = False):
        if not self.alive():
            self.connect(interactive=False)
        pp = self.profile["target"]["path_prefix"]
        remote = f"export PATH={pp}:$PATH; {cmd}" if pp else cmd
        full = self.base("-o", "ControlMaster=no", "-o", "BatchMode=yes", "-T") + ["--", remote]
        r = subprocess.run(full, input=input, capture_output=True, text=True, timeout=timeout,
                           stdin=None if input is not None else subprocess.DEVNULL)
        if r.returncode == 255:
            raise TransportError(ui.redact(f"SSH to {self.profile.name!r} failed: {r.stderr.strip()}"))
        if check and r.returncode != 0:
            raise TransportError(ui.redact(r.stderr.strip() or f"remote command failed: {cmd}"))
        return r

    def _ctl(self, op: str, spec: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["ssh", "-o", f"ControlPath={self.ctl}", "-O", op, *spec, *self.target_args()],
                              capture_output=True, text=True, timeout=30)

    def forward(self, lport: int, rhost: str, rport: int) -> None:
        if not self.alive():
            self.connect(interactive=False)
        r = self._ctl("forward", ["-L", f"127.0.0.1:{lport}:{rhost}:{rport}"])
        if r.returncode != 0:
            raise TransportError(ui.redact(f"port forward failed: {r.stderr.strip()}"))

    def cancel(self, lport: int, rhost: str, rport: int) -> None:
        if Path(self.ctl).exists():
            self._ctl("cancel", ["-L", f"127.0.0.1:{lport}:{rhost}:{rport}"])

    def close(self) -> None:
        if Path(self.ctl).exists():
            self._ctl("exit", [])


def for_profile(profile: Profile):
    return Local(profile) if profile.kind == "local" else SSH(profile)
