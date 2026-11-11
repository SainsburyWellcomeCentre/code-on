"""Where code-on keeps its files. Everything lives in code-on-owned folders.

CODE_ON_HOME (tests, or a portable install) puts config and state under one folder.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _home_override() -> Path | None:
    v = os.environ.get("CODE_ON_HOME")
    return Path(v).expanduser() if v else None


def config_dir() -> Path:
    if (h := _home_override()):
        return h / "config"
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "code-on"


def state_dir() -> Path:
    if (h := _home_override()):
        return h / "state"
    base = os.environ.get("XDG_STATE_HOME") or "~/.local/state"
    return Path(base).expanduser() / "code-on"


def profiles_dir() -> Path:
    return config_dir() / "profiles"


def credentials_file() -> Path:
    return config_dir() / "credentials.toml"


def harness_dir(name: str) -> Path:
    """Per-harness config/state home owned by code-on (never the harness's own)."""
    return state_dir() / "harness" / name


def ssh_control_dir() -> Path:
    """Short path for SSH control sockets (unix socket paths are limited to ~100 bytes)."""
    key = hashlib.sha1(str(state_dir()).encode()).hexdigest()[:8]
    rt = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(rt) if rt and Path(rt).is_dir() else Path("/tmp")
    d = base / f"code-on-{os.getuid()}-{key}"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def ensure(p: Path, mode: int = 0o700) -> Path:
    p.mkdir(parents=True, exist_ok=True, mode=mode)
    return p
