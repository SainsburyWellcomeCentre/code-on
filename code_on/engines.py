"""Engine launch specs, rendered on the client and filled in by the watchdog on the target.

Placeholders filled by the watchdog: {model_path} {served_name} {host} {port} {max_model_len} {gpu_util}.
The backend API key reaches the engine as VLLM_API_KEY in its environment, never on the command line.
"""
from __future__ import annotations

from .config import Profile
from .models import Model


def spec(profile: Profile, model: Model, gpus: int = 1) -> dict:
    e = profile["engine"]
    roots = profile.env_roots()  # env_root, then env_fallback
    env_root = roots[0]
    if e["name"] == "custom":
        return {"argv": list(e["prefix"]) + list(e["command"]) + list(e["extra_args"]), "env": {}, "env_root": env_root,
                "env_roots": roots, "health_path": e["health_path"]}
    fam = model.family()
    exe = "auto:vllm" if e["vllm"] in ("", "auto") else profile.expand(e["vllm"])
    argv = list(e["prefix"]) + [exe, "serve", "{model_path}", "--served-model-name", "{served_name}",
            "--host", "{host}", "--port", "{port}",
            "--max-model-len", "{max_model_len}", "--gpu-memory-utilization", "{gpu_util}",
            "--max-num-seqs", str(max(4, profile["session"]["agents"] * 2)), "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", fam["tool_parser"]]
    if gpus > 1:
        argv += ["--tensor-parallel-size", str(gpus)]
    if fam.get("reasoning_parser"):
        argv += ["--reasoning-parser", fam["reasoning_parser"]]
    argv += list(e["extra_args"])
    return {"argv": argv, "env": {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"},
            "env_root": env_root, "env_roots": roots, "health_path": "/health"}


def compat(model: Model) -> dict:
    """Gateway fixes needed for this model family."""
    return {"strip_reasoning_history": bool(model.family().get("strip_reasoning_history"))}
