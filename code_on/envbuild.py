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

Precompiled kernels: vLLM uses FlashInfer, which otherwise compiles some of its kernels the first
time an engine starts on a machine (a minute or more, every time on a fresh SLURM node). After
installing vLLM, the script runs FlashInfer's own installer (what `vllm download-kernels` runs, minus the
vllm CLI, which needs a GPU just to start), which adds FlashInfer's
`flashinfer-cubin` and, where FlashInfer publishes one for the env's CUDA version,
`flashinfer-jit-cache` wheels into the same env (pinned to its FlashInfer version). An env that's
already there gets them added when they're missing. It's best effort: if the download fails, the
engine still works and just starts slower. Both wheels live inside the env folder, so removing the
env removes them.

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
KERNELS={kernels}
KCHECK={kcheck}
KWHICH={kwhich}
usable() {{ [ -x "$1/{link}/bin/python" ] && "$1/{link}/bin/python" -c "$CHECK" >/dev/null 2>&1; }}
find_uv() {{  # sets UV; $ENV_ROOT must be set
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
}}
add_kernels() {{  # $1 = env folder. Best effort: the engine works without them, it just starts slower.
  [ "$KERNELS" = 1 ] || return 0
  "$1/bin/python" -c "$KCHECK" >/dev/null 2>&1 && return 0  # already there, or no FlashInfer in this env
  if [ ! -x "$1/bin/vllm" ]; then return 0; fi
  echo "adding FlashInfer's precompiled kernels (so the engine doesn't compile them at startup)"
  # FlashInfer's own installer, as `vllm download-kernels` runs it, but without the vllm CLI: that sets up
  # every subcommand, including `serve`, which looks for a GPU and fails on a CPU-only node (install jobs).
  # FlashInfer installs the wheels with the uv it finds on PATH; put ours first so its cache stays in {uvdir}.
  KLOG=$(mktemp)
  FCMD=$("$1/bin/python" -c "$KWHICH" 2>/dev/null || echo install-cubin-wheel)
  kok=0
  if PATH="$(dirname "$UV"):$PATH" FLASHINFER_DISABLE_VERSION_CHECK=1 "$1/bin/python" -m flashinfer "$FCMD" 2>&1 \
      | tee "$KLOG"; then kok=1; fi
  if [ $kok = 0 ] && grep -qi "no such command" "$KLOG"; then  # older FlashInfer: try vLLM's command instead
    : > "$KLOG"
    if PATH="$(dirname "$UV"):$PATH" FLASHINFER_DISABLE_VERSION_CHECK=1 "$1/bin/vllm" download-kernels 2>&1 \
        | tee "$KLOG"; then kok=1; fi
  fi
  if [ $kok = 1 ] && "$1/bin/python" -c "$KCHECK" >/dev/null 2>&1; then
    echo "kernels: installed"
  elif grep -q "invalid choice: 'download-kernels'" "$KLOG"; then
    echo "note: this env's vLLM and FlashInfer are too old to install the precompiled kernels; the engine still" \
      "works, but starts slower. \`code-on engine install --upgrade\` builds a new env with current versions."
  else
    echo "note: couldn't add the precompiled kernels; the engine still works, but its first start on each" \
      "machine compiles them (a minute or more). Run this again later to retry."
  fi
  rm -f "$KLOG"
}}
if [ "$UPGRADE" != 1 ]; then
  for r in "$PRIMARY" "$FALLBACK"; do
    if [ -n "$r" ] && usable "$r"; then
      if [ "$KERNELS" = 1 ] && ! "$r/{link}/bin/python" -c "$KCHECK" >/dev/null 2>&1; then
        ENV_ROOT="$r"
        find_uv
        add_kernels "$r/{link}"
        if ! usable "$r"; then
          echo "the env stopped passing its check after adding kernels; rebuild it with --upgrade" >&2
          exit 3
        fi
      fi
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
find_uv
ENV="$LINK-$(date +%Y%m%d-%H%M%S)"
echo "building: $ENV"
"$UV" venv --python {python} "$ENV"
"$UV" pip install --python "$ENV/bin/python" {packages}
add_kernels "$ENV"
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


# Exit 0 when the env needs no kernel download: FlashInfer isn't installed, or its precompiled kernels
# are, at FlashInfer's own version (flashinfer-cubin, plus flashinfer-jit-cache when PyTorch's CUDA is
# 12.9 or newer, the versions FlashInfer publishes it for). Mirrors vllm/utils/flashinfer.py, but reads
# metadata only: importing FlashInfer is slow and refuses mismatched kernels, importing torch is slow.
KCHECK = """import importlib.util as u, importlib.metadata as m, os, re, sys
if u.find_spec('flashinfer') is None:
    sys.exit(0)
def ver(name):
    try:
        return m.version(name).split('+')[0]
    except m.PackageNotFoundError:
        return None
need = ['flashinfer-cubin']
try:
    t = u.find_spec('torch')
    with open(os.path.join(os.path.dirname(t.origin), 'version.py')) as f:
        cu = re.search("^cuda[^=]*=\\\\s*[\\x27\\x22](\\\\d+)[.](\\\\d+)", f.read(), re.M)
    if cu and (int(cu.group(1)), int(cu.group(2))) >= (12, 9):
        need.append('flashinfer-jit-cache')
except Exception:
    pass
want = ver('flashinfer-python')
sys.exit(0 if want and all(ver(n) == want for n in need) else 1)
"""


# Which FlashInfer command installs the kernels: `download-kernels` (cubin and jit-cache) when PyTorch's CUDA
# is 12.9 or newer, else `install-cubin-wheel` (no jit-cache wheels for older CUDA). Same rule as vLLM's
# download-kernels, reading torch's version.py instead of importing torch.
KWHICH = """import importlib.util as u, os, re
cmd = 'install-cubin-wheel'
try:
    t = u.find_spec('torch')
    with open(os.path.join(os.path.dirname(t.origin), 'version.py')) as f:
        cu = re.search("^cuda[^=]*=\\\\s*[\\x27\\x22](\\\\d+)[.](\\\\d+)", f.read(), re.M)
    if cu and (int(cu.group(1)), int(cu.group(2))) >= (12, 9):
        cmd = 'download-kernels'
except Exception:
    pass
print(cmd)
"""


def remote_path(path: str) -> str:
    """Shell-quote a path for the target, keeping a leading ~/ expandable there."""
    return '"$HOME"' + shlex.quote(path[1:]) if path.startswith("~/") else shlex.quote(path)


def script(env_root: str, fallback: str = "~/python_envs", packages: str = "vllm", python: str = "3.12",
           uv_module: str = "", upgrade: bool = False, kernels: bool = True) -> str:
    """Install into env_root if that folder exists, else into fallback; skip if an env already works.

    With kernels=True, also add FlashInfer's precompiled kernels to a new env, or to an existing one
    that lacks them.
    """
    q = remote_path
    return SCRIPT.format(primary=q(env_root) if env_root else "''", fallback=q(fallback), upgrade="1" if upgrade else "0",
                         link=LINK, uvdir=UV_DIR, check=shlex.quote(CHECK), packages=packages, python=shlex.quote(python),
                         uv_module=shlex.quote(uv_module), kernels="1" if kernels else "0", kcheck=shlex.quote(KCHECK),
                         kwhich=shlex.quote(KWHICH))


def quick_check(roots: list[str]) -> str:
    """Shell for the CLI's quick look: prints `<vllm path> kernels-ok|kernels-missing`, or nothing."""
    cands = " ".join(remote_path(f"{r}/{LINK}") for r in roots)
    return (f'for d in {cands}; do if [ -x "$d/bin/vllm" ]; then '
            f'if [ ! -x "$d/bin/python" ] || "$d/bin/python" -c {shlex.quote(KCHECK)} >/dev/null 2>&1; '
            f'then echo "$d/bin/vllm kernels-ok"; else echo "$d/bin/vllm kernels-missing"; fi; break; fi; done; true')


def sbatch(script_path: str, out_path: str, partition: str = "cpu", name: str = "code-on-install",
           time: str = "1:00:00") -> str:
    """A small CPU job that runs one script. `name` must start with `code-on-` (uninstall cancels those)."""
    assert name.startswith("code-on-")
    return (f"#!/bin/bash\n#SBATCH --job-name={name}\n#SBATCH --partition={partition}\n"
            f"#SBATCH --cpus-per-task=4\n#SBATCH --mem=16G\n#SBATCH --time={time}\n"
            f"#SBATCH --output={out_path}\nexec bash {shlex.quote(script_path)}\n")
