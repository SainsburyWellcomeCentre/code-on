"""Optional credentials file (mode 0600), one section per profile.

    [hpc]
    username = "..."
    password_command = "pass show swc"   # or: password = "..."

Location: see paths.credentials_file() (default ~/.local/share/code-on/credentials.toml).
"""
from __future__ import annotations

import os
import stat
import subprocess
import tomllib

import tomli_w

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


def save_section(profile: str, values: dict) -> "os.PathLike":
    """Set keys in one profile's section, creating the file (0600, private folder) if needed."""
    p = paths.credentials_file()
    data = load() if p.exists() else {}
    sec = data.setdefault(profile, {})
    for k, v in values.items():
        if v:
            sec[k] = v
        else:
            sec.pop(k, None)
    paths.ensure_private(p.parent) if p.parent == paths.data_dir() else p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
        tomli_w.dump(data, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return p
