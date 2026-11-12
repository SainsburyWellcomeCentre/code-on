"""`code-on pull`: download a model from the Hugging Face Hub into a profile's model folder.

What happens, in order:
1. On this machine (the client), ask the Hub what the repo holds: file list with sizes, and config.json.
   That's enough to check, before downloading anything, that the model has safetensors weights (what
   vLLM serves) and that it fits this profile's GPU (local/ssh) or one of its GPU types (slurm).
2. On the target, look at the first model folder (`paths.model_dir`): its layout and free space.
   - a Hugging Face cache (`hub/` inside, or `models--*` folders): the model goes in the same cache,
     as `models--org--name`, like `hf download` would put it;
   - otherwise a plain folder: the model goes in `<model_dir>/<org>/<name>`.
   Both are layouts the model scan already reads, so the model shows up under its repo name.
3. On the target, run `hf download` with the files code-on needs (weights in safetensors, config,
   tokenizer, chat template; not the duplicate .bin/.pth/GGUF/ONNX copies some repos also carry).
   The `hf` command comes from the engine env (`engine install` puts one there), else from PATH.
   It runs in the background, `nohup` on local/ssh targets and as a short CPU job (`code-on-pull`)
   on SLURM, so a dropped connection doesn't stop it. The CLI follows its progress.

The download uses your own Hugging Face login on the target if you have one (`hf auth login` there,
or HF_TOKEN), which gated models need. Xet's chunk cache goes in a temporary folder in run_dir and is
removed afterwards, so nothing lands in the home folder. Downloaded models are your data: uninstall
never removes them.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shlex

from . import envbuild

REPO_RX = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
# Files a model folder needs besides the weights. Everything else is left on the Hub.
KEEP = ["*.json", "*.safetensors", "*.jinja", "*.model", "*.tiktoken", "*.txt", "*.py", "tokenizer*", "*.md"]
SKIP_DIRS = ("original/", "onnx/", "openvino/", "coreml/", "gguf/", "metal/")


class PullError(Exception):
    pass


def parse_repo(text: str) -> str:
    t = text.strip()
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf://"):
        if t.startswith(prefix):
            t = t[len(prefix):]
    t = "/".join(t.split("/")[:2]).strip("/")
    if not REPO_RX.match(t) or ".." in t:
        raise PullError(f"{text!r} isn't a Hugging Face model id. Use the form org/name, e.g. Qwen/Qwen3-4B.")
    return t


def endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def hub_info(repo: str, revision: str = "main", timeout: float = 30) -> dict:
    """{"files": [(name, size)], "config": dict} from the Hub. Raises PullError with a readable reason."""
    import httpx
    headers = {"User-Agent": "code-on"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    base = endpoint()
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as c:
            r = c.get(f"{base}/api/models/{repo}/revision/{revision}", params={"blobs": "true"})
            _raise_for(r, repo)
            files = [(s["rfilename"], int(s.get("size") or 0)) for s in r.json().get("siblings", [])]
            config = {}
            if any(n == "config.json" for n, _ in files):
                rc = c.get(f"{base}/{repo}/resolve/{revision}/config.json")
                _raise_for(rc, repo)
                config = rc.json()
    except httpx.HTTPError as e:
        raise PullError(f"couldn't reach the Hugging Face Hub from this machine ({e.__class__.__name__}). "
                        "Check the network, or pass --no-check to skip the size and fit check.") from e
    return {"files": files, "config": config}


def _raise_for(r, repo: str) -> None:
    if r.status_code == 404:
        raise PullError(f"{repo} isn't on the Hugging Face Hub (check the spelling and the revision).")
    if r.status_code in (401, 403):
        raise PullError(f"{repo} is gated or private. Accept its terms on huggingface.co, log in on the target "
                        "(`hf auth login`), and set HF_TOKEN here for the check, or pass --no-check.")
    if r.status_code >= 400:
        raise PullError(f"the Hub answered {r.status_code} for {repo}.")


def wanted(files: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """The files to download: safetensors weights and the small files that go with them."""
    out = []
    for name, size in files:
        if name.startswith(SKIP_DIRS) or name.startswith("."):
            continue
        base = name.rsplit("/", 1)[-1]
        if any(fnmatch.fnmatch(base, k) for k in KEEP):
            out.append((name, size))
    return out


def weights_bytes(files: list[tuple[str, int]]) -> int:
    return sum(s for n, s in files if n.endswith(".safetensors"))


def destination(model_dir: str, layout: str, repo: str) -> tuple[str, str]:
    """(mode, folder the files land in). mode is "cache" (Hugging Face cache) or "plain"."""
    if layout == "hub":
        return "cache", f"{model_dir}/hub/models--{repo.replace('/', '--')}"
    if layout == "cache":
        return "cache", f"{model_dir}/models--{repo.replace('/', '--')}"
    return "plain", f"{model_dir}/{repo}"


def probe(model_dir: str) -> str:
    """Shell for the target: prints `exists|missing`, the layout (hub|cache|plain) and free bytes."""
    d = envbuild.remote_path(model_dir)
    return (f'D={d}; if [ -d "$D" ]; then echo exists; else echo missing; exit 0; fi; '
            'if [ -d "$D/hub" ]; then echo hub; elif ls -d "$D"/models--* >/dev/null 2>&1; then echo cache; '
            'else echo plain; fi; df -PB1 "$D" 2>/dev/null | awk \'NR==2 {print $4}\'')


SCRIPT = r"""
set -u
REPO={repo}
REV={rev}
MODE={mode}
MODEL_DIR={model_dir}
XET={xet}
HF=""
for d in {bindirs}; do
  for n in hf huggingface-cli; do
    if [ -x "$d/$n" ]; then HF="$d/$n"; break 2; fi
  done
done
[ -n "$HF" ] || HF=$(command -v hf || command -v huggingface-cli || true)
if [ -z "$HF" ]; then
  echo "pull failed: no hf command on $(hostname). Run \`code-on engine install\` first (the engine env has one)."
  exit 4
fi
echo "downloading $REPO ($REV) with $HF"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_CACHE="$XET"
if [ "$MODE" = plain ]; then
  mkdir -p "$MODEL_DIR/$REPO"
  "$HF" download "$REPO" --revision "$REV" --local-dir "$MODEL_DIR/$REPO" {files}
else
  CACHE="$MODEL_DIR"; [ -d "$MODEL_DIR/hub" ] && CACHE="$MODEL_DIR/hub"
  "$HF" download "$REPO" --revision "$REV" --cache-dir "$CACHE" {files}
fi
rc=$?
rm -rf "$XET"
if [ "$rc" = 0 ]; then echo "pull done: $REPO"; else echo "pull failed: hf exited with $rc"; fi
exit "$rc"
"""


def script(repo: str, revision: str, mode: str, model_dir: str, files: list[str], bindirs: list[str],
           xet_dir: str) -> str:
    q = envbuild.remote_path
    return SCRIPT.format(repo=shlex.quote(repo), rev=shlex.quote(revision), mode=mode, model_dir=q(model_dir),
                         xet=q(xet_dir), bindirs=" ".join(q(b) for b in bindirs) or "''",
                         files=" ".join(shlex.quote(f) for f in files))


def hf_bindirs(profile) -> list[str]:
    """Where to look for `hf` on the target: next to engine.vllm, then the engine env(s)."""
    out = []
    own = profile["engine"]["vllm"]
    if own not in ("", "auto"):
        out.append(profile.expand(own).rsplit("/", 1)[0])
    out += [f"{r}/{envbuild.LINK}/bin" for r in profile.env_roots()]
    return out
