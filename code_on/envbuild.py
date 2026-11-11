"""`code-on engine install`: build the vLLM env on a target with uv (no sudo needed).

Env: <env_root>/code-on-vllm-sm<cap>. uv itself, its cache and Python downloads also live
under env_root, so nothing lands in a small home quota. On SLURM it runs as a short CPU job.
"""
from __future__ import annotations

import shlex

SCRIPT = r"""
set -euo pipefail
ENV_ROOT={env_root}
CAP={cap}
mkdir -p "$ENV_ROOT"
export UV_CACHE_DIR="$ENV_ROOT/.uv-cache" UV_PYTHON_INSTALL_DIR="$ENV_ROOT/.uv-python"
if [ -z "$CAP" ]; then
  CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .')
fi
[ -n "$CAP" ] || {{ echo "no GPU found; pass --gpu-type" >&2; exit 2; }}
UV=$(command -v uv || true)
if [ -z "$UV" ]; then
  UV="$ENV_ROOT/.bin/uv"
  if [ ! -x "$UV" ]; then
    echo "installing uv into $ENV_ROOT/.bin"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ENV_ROOT/.bin" UV_NO_MODIFY_PATH=1 sh
  fi
fi
ENV="$ENV_ROOT/code-on-vllm-sm$CAP"
echo "env: $ENV"
"$UV" venv --allow-existing --python {python} "$ENV"
"$UV" pip install --python "$ENV/bin/python" {packages}
ls "$ENV/bin/" | grep -qx vllm && echo "vllm ready: $ENV/bin/vllm" || echo "installed: {packages}"
"""


def script(env_root: str, cap: str = "", packages: str = "vllm", python: str = "3.12") -> str:
    return SCRIPT.format(env_root=shlex.quote(env_root), cap=shlex.quote(cap.replace(".", "")),
                         packages=packages, python=shlex.quote(python))


def sbatch(script_path: str, out_path: str, partition: str = "cpu") -> str:
    return (f"#!/bin/bash\n#SBATCH --job-name=code-on-install\n#SBATCH --partition={partition}\n"
            f"#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time=1:00:00\n"
            f"#SBATCH --output={out_path}\nexec bash {shlex.quote(script_path)}\n")
