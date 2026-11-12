"""`code-on uninstall` and `code-on engine remove`: take code-on off a machine, cleanly.

Only things code-on created are removed, by exact name:

- Client: the config, state and data folders (paths.py), the credentials file, and the SSH
  control-socket folder. Your own `claude` / `opencode` config is never touched.
- Target (opt-in with --target, because it may log in): `code-on-vllm`, `code-on-vllm-*` and
  `.code-on-uv` inside env_root and env_fallback, the run_dir (`~/.code-on`), and any SLURM job
  named `code-on-*`. Other envs in env_root, env_root itself and the model folders are left alone.
- The program: `uv tool uninstall code-on`, when it was installed that way.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from . import envbuild, paths, ui
from .config import Profile


# ---------- target ----------
def _remote_script(profile: Profile, *, apply: bool, full: bool) -> str:
    """List (apply=False) or remove (apply=True) code-on's engine env; with full, also run_dir and jobs."""
    q = envbuild.remote_path
    roots = " ".join(q(r) for r in profile.env_roots())
    fallback = profile.expand(profile["paths"]["env_fallback"])
    run_dir = profile.expand(profile["paths"]["run_dir"])
    slurm = profile["type"] == "slurm"
    return f"""
set -u
APPLY={1 if apply else 0}
act() {{ if [ "$APPLY" = 1 ]; then rm -rf -- "$1" && echo "removed $1"; else echo "would remove $1 ($(du -sh -- "$1" 2>/dev/null | cut -f1))"; fi; }}
for r in {roots}; do
  [ -d "$r" ] || continue
  for p in "$r"/{envbuild.LINK} "$r"/{envbuild.LINK}-* "$r"/{envbuild.UV_DIR}; do
    if [ -e "$p" ] || [ -L "$p" ]; then act "$p"; fi
  done
done
F={q(fallback) if fallback else "''"}
if [ "$APPLY" = 1 ] && [ -n "$F" ] && [ -d "$F" ]; then rmdir -- "$F" 2>/dev/null && echo "removed empty $F"; fi
RUN={q(run_dir)}
if [ {1 if full else 0} = 1 ] && [ -d "$RUN" ]; then act "$RUN"; fi
if [ {1 if full and slurm else 0} = 1 ] && command -v squeue >/dev/null 2>&1; then
  for j in $(squeue -h -u "$USER" -o '%i %j' 2>/dev/null | awk '$2 ~ /^code-on-/ {{print $1}}'); do
    if [ "$APPLY" = 1 ]; then scancel "$j" && echo "cancelled job $j"; else echo "would cancel job $j"; fi
  done
fi
true
"""


def target(profile: Profile, tr, *, apply: bool, full: bool = True) -> list[str]:
    """Lines describing what is (or was) removed on the profile's target."""
    r = tr.run("bash -s", input=_remote_script(profile, apply=apply, full=full), timeout=600)
    if r.returncode != 0:
        raise RuntimeError(ui.redact(r.stderr.strip()[-1000:] or "cleanup failed on the target"))
    return [ui.redact(line) for line in r.stdout.splitlines() if line.strip()]


# ---------- client ----------
def _size(p: Path) -> str:
    try:
        if p.is_file():
            return ui.human_bytes(p.stat().st_size)
        return ui.human_bytes(sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink()))
    except OSError:
        return "?"


def local_paths(keep_config: bool = False) -> list[tuple[Path, str]]:
    """(path, what) for everything code-on keeps on this machine that exists now."""
    items = [(paths.state_dir(), "state, logs and code-on's conversation history")]
    if not keep_config:
        items += [(paths.config_dir(), "settings and profiles"),
                  (paths.credentials_file(), "credentials"),
                  (paths.data_dir(), "data folder")]
    ctl = paths.ssh_control_dir()  # also creates it; it's removed below either way
    items.append((ctl, "SSH connection sockets"))
    seen, out = set(), []
    for p, what in items:
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            out.append((p, what))
    return out


def remove_local(items: list[tuple[Path, str]]) -> None:
    for p, _ in items:
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    home = paths._home_override()
    if home and home.is_dir() and not any(home.iterdir()):
        home.rmdir()


# ---------- the program ----------
def tool_install() -> bool:
    """True when this code-on runs from a `uv tool install`."""
    uv = shutil.which("uv")
    if not uv:
        return False
    r = subprocess.run([uv, "tool", "dir"], capture_output=True, text=True, timeout=30)
    tools = Path(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None
    try:
        return bool(tools) and Path(sys.prefix).resolve().is_relative_to(tools.resolve())
    except OSError:
        return False


def remove_program() -> bool:
    r = subprocess.run([shutil.which("uv") or "uv", "tool", "uninstall", "code-on"], capture_output=True, text=True,
                       timeout=120)
    return r.returncode == 0


def describe_local(items) -> list[str]:
    return [f"{p}  [muted]{what}, {_size(p)}[/]" for p, what in items]

