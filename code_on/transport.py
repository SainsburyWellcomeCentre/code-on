"""Run commands and open ports on a target: plain OpenSSH (one ControlMaster per profile) or local.

Only this module knows how the login chain works. Everything above sees run() and forward().
"""
from __future__ import annotations

import os
import shlex
import socket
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
        self.jump_user = profile.jump_username
        self.ctl = str(paths.ssh_control_dir() / f"{profile.name}.sock")
        self._jumps: list[str] | None = None

    # ---------- route ----------
    def jumps(self) -> list[str]:
        """Jump hosts used for this connection, decided once.

        route = "jump": always the profile's jump_hosts. "direct": none. "auto": none when the host
        answers on its SSH port from here (office network or VPN), else the jump hosts. The check is a
        plain TCP connect, not a login, so it costs no password prompt.
        """
        if self._jumps is None:
            a, route = self.a, self.a["route"]
            if not a["jump_hosts"] or a["chain"] == "direct" or route == "direct":
                self._jumps = []
            elif route == "auto" and self.reachable():
                self._jumps = []
            else:
                self._jumps = list(a["jump_hosts"])
        return self._jumps

    def via(self) -> str:
        """Human description of the route, for messages."""
        j = self.jumps()
        return "through " + ", ".join(_split_host(x, "")[1] for x in j) if j else "directly"

    def reachable(self, timeout: float = 3.0) -> bool:
        """Does the target's SSH port answer from this machine? Resolves ssh_config aliases with `ssh -G`."""
        host, port = self.a["host"], self.a["port"] or 22
        try:
            r = subprocess.run(["ssh", "-G", *self.common(), *(["-p", str(self.a["port"])] if self.a["port"] else []),
                                host], capture_output=True, text=True, timeout=10)
            conf = dict(line.split(" ", 1) for line in r.stdout.splitlines() if " " in line)
            host, port = conf.get("hostname", host), int(conf.get("port", port))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    # ---------- command building ----------
    def hosts(self) -> list[str]:
        """Every host that may ask for a password, in order: jump hosts, then the target."""
        return [_split_host(j, self.jump_user)[1] for j in self.jumps()] + [self.a["host"]]

    def accounts(self) -> list[str]:
        """The credentials account for each entry of hosts(): the gateway's, then the host's."""
        return [self.profile.jump_account] * len(self.jumps()) + [self.profile.account]

    def login_plan(self) -> str:
        """e.g. "2 passwords: ssh.swc.ucl.ac.uk (swc), then hpc-gw2 (swc)"."""
        hops = [f"{h} ({a})" for h, a in zip(self.hosts(), self.accounts())]
        return f"{len(hops)} password{'s' if len(hops) > 1 else ''}: " + ", then ".join(hops)

    def check_credentials(self) -> None:
        """credentials mode: make sure every account in the chain has a password, before any login."""
        from . import credentials
        try:
            credentials.load()
        except credentials.CredentialsError as e:
            raise TransportError(f"not logging in to {self.profile.name!r}: {e}") from None
        missing = [(h, a) for h, a in zip(self.hosts(), self.accounts()) if not credentials.has_password(a)]
        if missing:
            f = paths.credentials_file()
            first_host = {}
            for h, a in missing:
                first_host.setdefault(a, h)
            need = "\n".join(f"  [{a}]   # for {h}\n  password_command = \"...\"" for a, h in first_host.items())
            raise TransportError(f"not logging in to {self.profile.name!r}: no password for "
                                 + ", ".join(f"account [{a}] ({h})" for h, a in missing)
                                 + f".\nAdd to {f} (mode 600), or run `code-on setup`:\n{need}")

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
        jumps, chain = self.jumps(), self.a["chain"]
        if not jumps:
            return []
        if chain in ("proxyjump", "auto"):
            specs = []
            for j in jumps:
                u, h, p = _split_host(j, self.jump_user)
                specs.append((f"{u}@" if u else "") + h + (f":{p}" if p else ""))
            return ["-J", ",".join(specs)]
        if chain == "proxycommand":
            if len(jumps) != 1:
                raise TransportError("chain = proxycommand supports exactly one jump host")
            u, h, p = _split_host(jumps[0], self.jump_user)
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
                       CODE_ON_ASKPASS_ACCOUNTS=",".join(self.accounts()),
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
            self.check_credentials()  # no login attempt at all if a password is missing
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
