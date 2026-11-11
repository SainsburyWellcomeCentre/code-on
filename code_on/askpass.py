"""SSH_ASKPASS helper for `auth = "credentials"`.

ssh runs `code-on _askpass "<prompt>"` and reads the answer from stdout. We only answer
password prompts for the profile's own hosts, and only once per host per minute, so a
wrong password is never retried. Anything else (host keys, one-time codes) goes to the
user on /dev/tty.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

PASSWORD_RE = re.compile(r"^\s*(\((?P<u1>[^@)]+)@(?P<h1>[^)]+)\)\s*)?((?P<u2>[^@\s']+)@(?P<h2>[^\s']+)'s\s+)?password:\s*$",
                         re.IGNORECASE)


def parse_prompt(prompt: str) -> tuple[bool, str | None]:
    """Return (is_password_prompt, host or None)."""
    m = PASSWORD_RE.match(prompt.strip().splitlines()[-1] if prompt.strip() else "")
    if not m:
        return False, None
    return True, m.group("h1") or m.group("h2")


def host_matches(host: str | None, allowed: list[str]) -> bool:
    if host is None:
        return len(allowed) > 0  # bare "Password:" from keyboard-interactive: no host given
    short = host.split(".")[0]
    return any(host == a or short == a.split(".")[0] for a in allowed)


def ask_tty(prompt: str) -> str | None:
    try:
        with open("/dev/tty", "r+") as tty:
            import termios
            tty.write(prompt)
            tty.flush()
            secret = "password" in prompt.lower() or "code" in prompt.lower()
            fd = tty.fileno()
            old = termios.tcgetattr(fd)
            if secret:
                new = termios.tcgetattr(fd)
                new[3] &= ~termios.ECHO
                termios.tcsetattr(fd, termios.TCSADRAIN, new)
            try:
                line = tty.readline()
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
                if secret:
                    tty.write("\n")
            return line.rstrip("\n")
    except OSError:
        return None


def _already_tried(state: Path, host: str | None) -> bool:
    """Record an answer for this host; True if we answered it within the last minute."""
    f = state / "askpass-attempts.json"
    try:
        seen = json.loads(f.read_text())
    except (OSError, ValueError):
        seen = {}
    now, key = time.time(), host or "?"
    tried = now - seen.get(key, 0) < 60
    seen[key] = now
    try:
        f.write_text(json.dumps(seen))
    except OSError:
        pass
    return tried


def main(argv: list[str]) -> int:
    from . import credentials

    prompt = argv[0] if argv else ""
    profile = os.environ.get("CODE_ON_ASKPASS_PROFILE", "")
    hosts = [h for h in os.environ.get("CODE_ON_ASKPASS_HOSTS", "").split(",") if h]
    state = Path(os.environ.get("CODE_ON_ASKPASS_STATE", "/nonexistent"))
    is_pw, host = parse_prompt(prompt)
    if is_pw and profile and host_matches(host, hosts):
        if state.is_dir() and _already_tried(state, host):
            sys.stderr.write("code-on: password was rejected; not retrying. Check credentials.toml.\n")
            return 1
        try:
            entry = host and hosts and host.split(".")[0] == hosts[-1].split(".")[0] and len(hosts) > 1
            pw = credentials.password(profile, "entry" if entry else "")
        except credentials.CredentialsError as e:
            sys.stderr.write(f"code-on: {e}\n")
            pw = None
        if pw:
            sys.stdout.write(pw + "\n")
            return 0
    answer = ask_tty(prompt)
    if answer is None:
        return 1
    sys.stdout.write(answer + "\n")
    return 0
