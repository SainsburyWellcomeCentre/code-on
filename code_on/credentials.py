"""Optional credentials file (mode 0600), one section per profile.

    [hpc]
    username = "..."
    password_command = "pass show swc"   # or: password = "..."
"""
from __future__ import annotations

import os
import stat
import subprocess
import tomllib

from . import paths


class CredentialsError(Exception):
    pass


def check_permissions(p=None) -> None:
    p = p or paths.credentials_file()
    mode = stat.S_IMODE(os.stat(p).st_mode)
    if mode & 0o077:
        raise CredentialsError(f"{p} is readable by others (mode {mode:o}); run: chmod 600 {p}")


def load() -> dict:
    p = paths.credentials_file()
    if not p.exists():
        return {}
    check_permissions(p)
    with open(p, "rb") as f:
        return tomllib.load(f)


def section(profile: str) -> dict:
    try:
        return load().get(profile, {})
    except CredentialsError:
        return {}


def password(profile: str, hop: str = "") -> str | None:
    """Password for a profile; `hop` may be "entry" for a different second-hop password."""
    s = load().get(profile, {})
    if hop and s.get(f"{hop}_password"):
        return s[f"{hop}_password"]
    if s.get("password_command"):
        r = subprocess.run(s["password_command"], shell=True, capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            raise CredentialsError(f"password_command for [{profile}] failed")
        return r.stdout.rstrip("\n")
    return s.get("password")
