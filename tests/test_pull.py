"""`code-on pull`: Hub check, fit check, layout choice, the download script, and the whole command
on a local target with a fake Hub and a fake `hf`. The SLURM path is in test_ssh.py."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from conftest import free_port

CONFIG = {"architectures": ["FakeForCausalLM"], "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "hidden_size": 64, "max_position_embeddings": 40960, "torch_dtype": "bfloat16"}
TINY = [("config.json", 300), ("model.safetensors", 4000), ("tokenizer.json", 200), ("tokenizer_config.json", 100),
        ("generation_config.json", 50), ("README.md", 10), ("pytorch_model.bin", 4000), ("original/consolidated.pth", 4000),
        (".gitattributes", 10)]

# A fake `hf`: writes the files it's asked for in the layout the real one uses, and logs its call.
FAKE_HF = r'''#!/bin/bash
here=$(dirname "$0")
echo "$* | offline=${HF_HUB_OFFLINE:-unset} xet=${HF_XET_CACHE:-unset}" >> "$here/calls.log"
[ -e "$here/fail" ] && { echo "boom" >&2; exit 2; }
shift; repo=$1; shift; files=(); local_dir=""; cache=""
while [ $# -gt 0 ]; do case $1 in
  --revision) shift;; --local-dir) local_dir=$2; shift;; --cache-dir) cache=$2; shift;; *) files+=("$1");; esac; shift; done
[ ${#files[@]} -gt 0 ] || files=(config.json model.safetensors)
if [ -n "$local_dir" ]; then out=$local_dir; else
  d="$cache/models--${repo//\//--}"; out="$d/snapshots/abc123"; mkdir -p "$d/refs"; echo abc123 > "$d/refs/main"; fi
mkdir -p "$out" "${HF_XET_CACHE:-/nonexistent}" 2>/dev/null
for f in "${files[@]}"; do
  mkdir -p "$out/$(dirname "$f")"
  case $f in
    config.json) cat "$here/config.json.template" > "$out/$f";;
    *.safetensors) head -c 4000 /dev/zero > "$out/$f";;
    *.json) echo '{}' > "$out/$f";;
    *) echo x > "$out/$f";;
  esac
done
'''


def fake_hf(bindir: Path) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    hf = bindir / "hf"
    hf.write_text(FAKE_HF)
    hf.chmod(0o755)
    (bindir / "config.json.template").write_text(json.dumps(CONFIG))
    return bindir


class Hub:
    """A tiny stand-in for the Hub API on 127.0.0.1 (used through HF_ENDPOINT)."""

    def __init__(self):
        self.repos: dict[str, object] = {}
        self.requests: list[str] = []
        hub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                hub.requests.append(self.path)
                path = self.path.split("?")[0]
                for repo, spec in hub.repos.items():
                    if isinstance(spec, int) and repo in path:
                        return self.reply(spec, {"error": "nope"})
                    if path == f"/api/models/{repo}/revision/main":
                        return self.reply(200, {"siblings": [{"rfilename": n, "size": s} for n, s in spec["files"]]})
                    if path == f"/{repo}/resolve/main/config.json":
                        return self.reply(200, spec["config"])
                self.reply(404, {"error": "not found"})

            def reply(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        self.server = ThreadingHTTPServer(("127.0.0.1", free_port()), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def hub(monkeypatch):
    h = Hub()
    monkeypatch.setenv("HF_ENDPOINT", h.url)
    yield h
    h.server.shutdown()


# ---------- units ----------
@pytest.mark.parametrize("text,repo", [
    ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B"),
    ("https://huggingface.co/Qwen/Qwen3-4B", "Qwen/Qwen3-4B"),
    ("https://huggingface.co/Qwen/Qwen3-4B/tree/main", "Qwen/Qwen3-4B"),
    ("hf://org.name/model_v1.5", "org.name/model_v1.5"),
])
def test_parse_repo(text, repo):
    from code_on import pull
    assert pull.parse_repo(text) == repo


@pytest.mark.parametrize("bad", ["Qwen3-4B", "a/../b", "org/name; rm -rf ~", "", "/x"])
def test_parse_repo_rejects(bad):
    from code_on import pull
    with pytest.raises(pull.PullError):
        pull.parse_repo(bad)


def test_wanted_skips_duplicate_weight_formats():
    from code_on import pull
    names = [n for n, _ in pull.wanted(TINY)]
    assert "model.safetensors" in names and "config.json" in names and "tokenizer.json" in names
    assert "pytorch_model.bin" not in names and "original/consolidated.pth" not in names and ".gitattributes" not in names
    assert pull.weights_bytes(pull.wanted(TINY)) == 4000


def test_destination_follows_the_folder_layout():
    from code_on import pull
    assert pull.destination("/m", "hub", "Org/X") == ("cache", "/m/hub/models--Org--X")
    assert pull.destination("/m", "cache", "Org/X") == ("cache", "/m/models--Org--X")
    assert pull.destination("/m", "plain", "Org/X") == ("plain", "/m/Org/X")


def test_probe_reads_layout_and_free_space(tmp_path):
    from code_on import pull

    def run(d):
        return subprocess.run(["bash", "-c", pull.probe(str(d))], capture_output=True, text=True).stdout.split()
    assert run(tmp_path / "nope") == ["missing"]
    (tmp_path / "plain").mkdir()
    out = run(tmp_path / "plain")
    assert out[:2] == ["exists", "plain"] and out[2].isdigit()
    (tmp_path / "hfhome" / "hub").mkdir(parents=True)
    assert run(tmp_path / "hfhome")[1] == "hub"
    (tmp_path / "hubdir" / "models--a--b").mkdir(parents=True)
    assert run(tmp_path / "hubdir")[1] == "cache"


def _run_script(tmp_path, mode, files, bindirs, env=None):
    from code_on import pull
    s = pull.script("Org/Tiny", "main", mode, str(tmp_path / "models"), files, bindirs, str(tmp_path / "run/x.xet"))
    (tmp_path / "models").mkdir(exist_ok=True)
    base = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", **(env or {})}
    return subprocess.run(["bash", "-c", s], env=base, capture_output=True, text=True, timeout=30)


def test_pull_script_plain_folder(tmp_path):
    b = fake_hf(tmp_path / "env/bin")
    r = _run_script(tmp_path, "plain", ["config.json", "model.safetensors"], [str(tmp_path / "missing"), str(b)])
    assert r.returncode == 0 and "pull done: Org/Tiny" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / "models/Org/Tiny/model.safetensors").exists()
    call = (b / "calls.log").read_text()
    assert "--local-dir" in call and "offline=unset" in call  # the engine's offline switch doesn't leak in
    assert f"xet={tmp_path}/run/x.xet" in call and not (tmp_path / "run/x.xet").exists()  # xet cache cleaned up


def test_pull_script_hf_cache(tmp_path):
    b = fake_hf(tmp_path / "env/bin")
    (tmp_path / "models/hub").mkdir(parents=True)
    r = _run_script(tmp_path, "cache", ["config.json", "model.safetensors"], [str(b)])
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "models/hub/models--Org--Tiny/snapshots/abc123/config.json").exists()
    assert f"--cache-dir {tmp_path}/models/hub" in (b / "calls.log").read_text()


def test_pull_script_without_hf_says_what_to_do(tmp_path):
    r = _run_script(tmp_path, "plain", [], [str(tmp_path / "nothing")])
    assert r.returncode == 4 and "engine install" in r.stdout


def test_pull_script_reports_a_failed_download(tmp_path):
    b = fake_hf(tmp_path / "env/bin")
    (b / "fail").touch()
    r = _run_script(tmp_path, "plain", [], [str(b)])
    assert r.returncode == 2 and "pull failed" in r.stdout and not (tmp_path / "run/x.xet").exists()


def test_hub_info_and_errors(hub):
    from code_on import pull
    hub.repos["Org/Tiny"] = {"files": TINY, "config": CONFIG}
    hub.repos["Org/Gated"] = 401
    info = pull.hub_info("Org/Tiny")
    assert ("model.safetensors", 4000) in info["files"] and info["config"]["num_hidden_layers"] == 2
    with pytest.raises(pull.PullError, match="gated or private"):
        pull.hub_info("Org/Gated")
    with pytest.raises(pull.PullError, match="isn't on the Hugging Face Hub"):
        pull.hub_info("Org/Missing")


def test_hub_info_unreachable(monkeypatch):
    from code_on import pull
    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{free_port()}")
    with pytest.raises(pull.PullError, match="--no-check"):
        pull.hub_info("Org/Tiny", timeout=2)


def test_pull_job_name_is_one_uninstall_cancels():
    from code_on import envbuild
    assert "#SBATCH --job-name=code-on-pull" in envbuild.sbatch("/s", "/o", name="code-on-pull", time="4:00:00")
    with pytest.raises(AssertionError):
        envbuild.sbatch("/s", "/o", name="pull")


# ---------- the command, on a local target ----------
@pytest.fixture
def box(code_on, tmp_path, hub):
    """A local profile with a plain model folder and an engine env that has a (fake) hf."""
    code_on("setup", "--defaults")
    models, envs = tmp_path / "pulled", tmp_path / "envs"
    models.mkdir()
    real = envs / "code-on-vllm-20261112-0000"
    fake_hf(real / "bin")
    (envs / "code-on-vllm").symlink_to(real.name)

    def write(name="box", extra="", model_dir=models):
        code_on.write_profile(name, f'type = "local"\n[paths]\nmodel_dir = "{model_dir}"\nenv_root = "{envs}"\n'
                                    f'env_fallback = "{tmp_path}/fb"\n{extra}')
    write("box", '[engine]\nfixed_context = 32768\n')
    hub.repos["Org/Tiny-Chat"] = {"files": TINY, "config": CONFIG}
    return {"models": models, "hf": real / "bin", "write": write, "env": {"HF_ENDPOINT": hub.url}}


def test_pull_downloads_then_the_model_is_usable(code_on, box):
    r = code_on("pull", "box", "Org/Tiny-Chat", "-y", env=box["env"])
    assert "Org/Tiny-Chat downloaded" in r.stdout and "code-on box claude -m tiny-chat" in r.stdout, r.stdout + r.stderr
    assert (box["models"] / "Org/Tiny-Chat/model.safetensors").exists()
    assert not (box["models"] / "Org/Tiny-Chat/pytorch_model.bin").exists()      # duplicates left on the Hub
    assert "Org/Tiny-Chat" in code_on("models", "box").stdout
    # Again: nothing to do, and no download started.
    calls = (box["hf"] / "calls.log").read_text()
    r = code_on("pull", "box", "https://huggingface.co/Org/Tiny-Chat", "-y", env=box["env"])
    assert "already in box's model folders" in r.stdout
    assert (box["hf"] / "calls.log").read_text() == calls


def test_pull_uses_the_hf_cache_layout_when_the_folder_is_one(code_on, box, tmp_path):
    cache = tmp_path / "hf-home"
    (cache / "hub").mkdir(parents=True)
    box["write"]("box", '[engine]\nfixed_context = 32768\n', model_dir=cache)
    r = code_on("pull", "box", "Org/Tiny-Chat", "-y", env=box["env"])
    assert "downloaded" in r.stdout, r.stdout + r.stderr
    assert (cache / "hub/models--Org--Tiny-Chat/snapshots/abc123/model.safetensors").exists()


def test_pull_dry_run_shows_the_plan_only(code_on, box):
    r = code_on("pull", "box", "Org/Tiny-Chat", "--dry-run", env=box["env"])
    assert "Org/Tiny-Chat" in r.stdout and "files" in r.stdout and "on this machine" in r.stdout
    assert not (box["hf"] / "calls.log").exists() and not (box["models"] / "Org").exists()


def test_pull_refuses_a_model_that_cant_fit(code_on, box, hub):
    box["write"]("big")  # no fixed_context: the real fit check against this machine's GPU (or none)
    hub.repos["Org/Huge"] = {"files": [("config.json", 300), ("model.safetensors", 10**13)], "config": CONFIG}
    r = code_on("pull", "big", "Org/Huge", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "doesn't fit big" in r.stderr and "--force" in r.stderr
    assert not (box["hf"] / "calls.log").exists()


def test_pull_refuses_repos_without_safetensors(code_on, box, hub):
    hub.repos["Org/Only-Gguf"] = {"files": [("model-q4.gguf", 1000), ("README.md", 5)], "config": {}}
    r = code_on("pull", "box", "Org/Only-Gguf", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "no safetensors weights" in r.stderr and "gguf" in r.stderr


def test_pull_reports_hub_errors_and_bad_names(code_on, box, hub):
    hub.repos["Org/Gated"] = 403
    r = code_on("pull", "box", "Org/Gated", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "gated or private" in r.stderr
    r = code_on("pull", "box", "not-a-repo", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "org/name" in r.stderr


def test_pull_needs_an_existing_model_folder(code_on, box, tmp_path):
    box["write"]("box", '[engine]\nfixed_context = 32768\n', model_dir=tmp_path / "not-there")
    r = code_on("pull", "box", "Org/Tiny-Chat", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "doesn't exist" in r.stderr


def test_pull_failure_shows_the_log(code_on, box):
    (box["hf"] / "fail").touch()
    r = code_on("pull", "box", "Org/Tiny-Chat", "-y", check=False, env=box["env"])
    assert r.returncode != 0 and "didn't finish cleanly" in r.stderr and "boom" in r.stdout


def test_pull_without_the_check_downloads_the_whole_repo(code_on, box, hub):
    r = code_on("pull", "box", "Org/Unlisted", "-y", "--no-check", env=box["env"])
    assert "downloaded" in r.stdout, r.stdout + r.stderr
    assert not any("Unlisted" in q for q in hub.requests)  # the Hub wasn't asked
    assert "download Org/Unlisted --revision main --local-dir" in (box["hf"] / "calls.log").read_text()


def test_pull_files_live_in_run_dir_and_go_with_uninstall(code_on, box):
    code_on("pull", "box", "Org/Tiny-Chat", "-y", env=box["env"])
    sessions = code_on.home / "state" / "run" / "sessions"
    assert list(sessions.glob("pull-*.out")) and list(sessions.glob("pull-*.sh"))
    code_on("uninstall", "--keep-program", "-y")
    assert not code_on.home.exists()
    assert (box["models"] / "Org/Tiny-Chat/model.safetensors").exists()  # downloaded models are the user's data


def test_pull_is_in_the_usage_text():
    r = subprocess.run([sys.executable, "-m", "code_on", "--help"], capture_output=True, text=True,
                       env={**os.environ, "COLUMNS": "120"})
    assert "code-on pull" in r.stdout


def test_pull_on_slurm_cant_skip_the_check(code_on, box):
    for flag in ("--force", "--no-check"):
        r = code_on("pull", "hpc", "Org/Tiny-Chat", "-y", flag, check=False, env=box["env"])
        assert r.returncode != 0 and f"{flag} isn't allowed for hpc" in r.stderr, r.stderr
