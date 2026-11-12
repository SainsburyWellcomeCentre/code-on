"""SSH_ASKPASS helper for `auth = "credentials"`.

ssh runs `code-on _askpass "<prompt>"` and reads the answer from stdout. Each host in the chain
has an account (CODE_ON_ASKPASS_HOSTS and CODE_ON_ASKPASS_ACCOUNTS, in the same order), and a
password prompt gets that account's password, once per host per minute, so a wrong password is
never retried. A password prompt that can't be matched to one account stops the login with a
message saying what to fix. Other prompts (host keys, one-time codes) go to the user on /dev/tty.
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


def _same_host(host: str, other: str) -> bool:
    return host == other or host.split(".")[0] == other.split(".")[0]


def host_matches(host: str | None, allowed: list[str]) -> bool:
    if host is None:
        return len(allowed) > 0  # bare "Password:" from keyboard-interactive: no host given
    return any(_same_host(host, a) for a in allowed)


def account_for(host: str | None, hosts: list[str], accounts: list[str]) -> tuple[str | None, str]:
    """(account, problem): which account answers a prompt from `host`, or why none can."""
    if host is None:  # "Password:" without a host name
        distinct = sorted(set(accounts))
        if len(distinct) == 1:
            return distinct[0], ""
        return None, (f"a password prompt didn't say which host it came from, and this chain uses "
                      f"two accounts ({', '.join(distinct)}), so code-on won't guess")
    for h, acc in zip(hosts, accounts):
        if _same_host(host, h):
            return acc, ""
    return None, f"{host} isn't part of this profile's login chain ({', '.join(hosts)})"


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
    accounts = [a for a in os.environ.get("CODE_ON_ASKPASS_ACCOUNTS", "").split(",") if a]
    state = Path(os.environ.get("CODE_ON_ASKPASS_STATE", "/nonexistent"))
    is_pw, host = parse_prompt(prompt)
    if is_pw and profile:
        def stop(why: str) -> int:
            sys.stderr.write(f"code-on: not logging in to {profile!r}: {why}.\n"
                             f"  Fix: check access.account / access.jump_account in the profile and the matching\n"
                             f"  [sections] of {credentials.paths.credentials_file()}, or run: code-on setup\n")
            return 1
        if len(accounts) != len(hosts):
            return stop("the login chain and its accounts don't line up")
        account, problem = account_for(host, hosts, accounts)
        if account is None:
            return stop(problem)
        if state.is_dir() and _already_tried(state, host):
            return stop(f"the password for {host or 'the host'} (account [{account}]) was rejected; not retrying, "
                        "so the account isn't locked out")
        try:
            pw = credentials.password(account)
        except credentials.CredentialsError as e:
            return stop(str(e))
        if not pw:
            return stop(f"credentials.toml has no password for account [{account}], needed for {host or 'the host'}")
        sys.stdout.write(pw + "\n")
        return 0
    answer = ask_tty(prompt)
    if answer is None:
        return 1
    sys.stdout.write(answer + "\n")
    return 0
