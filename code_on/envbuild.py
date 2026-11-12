"""`code-on engine install`: build the user's own vLLM env on a target with uv (no sudo needed).

Where it goes, decided on the target:
1. The profile's env_root (on hpc `/ceph/python_envs/<username>`, the fast partition) when that
   folder exists. code-on doesn't create it.
2. Otherwise env_fallback (`~/python_envs`), created if needed.

If a working env is already in either place, nothing is installed (pass upgrade=True to rebuild).
A profile can instead point `engine.vllm` at a vLLM that's already installed; then the CLI skips
this script entirely. One env serves every GPU: the vLLM and PyTorch wheels carry kernels for
all current NVIDIA architectures, so the GPU type doesn't matter at install time.

Layout in the chosen folder:

    code-on-vllm                  -> code-on-vllm-20261112-1530   (the env code-on uses)
    code-on-vllm-20261112-1530/   (each install is a new folder)
    .code-on-uv/                  (uv's Python, download cache and, if downloaded, uv itself)

Everything code-on creates in that folder starts with `code-on-vllm` or is `.code-on-uv`, so
`code-on uninstall` can remove exactly that and never touch your other envs.

A new build is checked (`import vllm`) before the `code-on-vllm` link moves to it, so a broken
build never becomes current, and engines already running keep the folder they started from.

uv comes from PATH, then the profile's `target.uv_module` (SWC: `module load uv`), then a
download into the chosen folder. On SLURM this runs as a short CPU job.
"""
from __future__ import annotations

import shlex

LINK = "code-on-vllm"
UV_DIR = ".code-on-uv"  # uv's cache, Python and binary; with LINK*, all code-on puts in an env folder

SCRIPT = r"""
set -euo pipefail
PRIMARY={primary}
FALLBACK={fallback}
UPGRADE={upgrade}
CHECK={check}
usable() {{ [ -x "$1/{link}/bin/python" ] && "$1/{link}/bin/python" -c "$CHECK" >/dev/null 2>&1; }}
if [ "$UPGRADE" != 1 ]; then
  for r in "$PRIMARY" "$FALLBACK"; do
    if [ -n "$r" ] && usable "$r"; then
      echo "vllm ready: $r/{link}/bin/vllm (already installed; use --upgrade to rebuild)"
      exit 0
    fi
  done
fi
if [ -n "$PRIMARY" ] && [ -d "$PRIMARY" ]; then
  ENV_ROOT="$PRIMARY"
else
  ENV_ROOT="$FALLBACK"
  [ -n "$PRIMARY" ] && echo "note: $PRIMARY doesn't exist, so installing in the fallback $FALLBACK" \
    "(a vLLM env is several GB; check your home quota)"
  mkdir -p "$ENV_ROOT"
fi
LINK="$ENV_ROOT/{link}"
export UV_CACHE_DIR="$ENV_ROOT/{uvdir}/cache" UV_PYTHON_INSTALL_DIR="$ENV_ROOT/{uvdir}/python"
UV=$(command -v uv || true)
UV_MODULE={uv_module}
if [ -z "$UV" ] && [ -n "$UV_MODULE" ]; then
  set +u
  if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      [ -f "$f" ] && . "$f" >/dev/null 2>&1 && break
    done
  fi
  if type module >/dev/null 2>&1 && module load "$UV_MODULE" >/dev/null 2>&1; then
    UV=$(command -v uv || true)
    [ -n "$UV" ] && echo "using uv from module $UV_MODULE"
  fi
  set -u
fi
if [ -z "$UV" ]; then
  UV="$ENV_ROOT/{uvdir}/bin/uv"
  if [ ! -x "$UV" ]; then
    echo "installing uv into $ENV_ROOT/{uvdir}/bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ENV_ROOT/{uvdir}/bin" UV_NO_MODIFY_PATH=1 sh
  fi
fi
ENV="$LINK-$(date +%Y%m%d-%H%M%S)"
echo "building: $ENV"
"$UV" venv --python {python} "$ENV"
"$UV" pip install --python "$ENV/bin/python" {packages}
echo "checking the new env"
if ! "$ENV/bin/python" -c "$CHECK"; then
  echo "the new env failed its check; $LINK still points at the previous one. Remove $ENV when done." >&2
  exit 3
fi
if [ -d "$LINK" ] && [ ! -L "$LINK" ]; then  # an env from before versioned folders: keep it, aside
  mv "$LINK" "$LINK-previous"
fi
OLD=$(readlink "$LINK" 2>/dev/null || true)
ln -sfn "$(basename "$ENV")" "$LINK.tmp"
mv -Tf "$LINK.tmp" "$LINK"
echo "vllm ready: $LINK/bin/vllm -> $(basename "$ENV")"
if [ -n "$OLD" ]; then
  echo "previous env kept for rollback: $ENV_ROOT/$OLD (delete it once no session uses it)"
fi
"""

CHECK = ("import importlib.util, sys; spec = importlib.util.find_spec('vllm'); "
         "sys.exit('vllm is not importable') if spec is None else None; "
         "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| CUDA', torch.version.cuda)")


def remote_path(path: str) -> str:
    """Shell-quote a path for the target, keeping a leading ~/ expandable there."""
    return '"$HOME"' + shlex.quote(path[1:]) if path.startswith("~/") else shlex.quote(path)


def script(env_root: str, fallback: str = "~/python_envs", packages: str = "vllm", python: str = "3.12",
           uv_module: str = "", upgrade: bool = False) -> str:
    """Install into env_root if that folder exists, else into fallback; skip if an env already works."""
    q = remote_path
    return SCRIPT.format(primary=q(env_root) if env_root else "''", fallback=q(fallback), upgrade="1" if upgrade else "0",
                         link=LINK, uvdir=UV_DIR, check=shlex.quote(CHECK), packages=packages, python=shlex.quote(python),
                         uv_module=shlex.quote(uv_module))


def sbatch(script_path: str, out_path: str, partition: str = "cpu") -> str:
    return (f"#!/bin/bash\n#SBATCH --job-name=code-on-install\n#SBATCH --partition={partition}\n"
            f"#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=1:00:00\n"
            f"#SBATCH --output={out_path}\nexec bash {shlex.quote(script_path)}\n")
