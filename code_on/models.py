"""Models available on a target: scan, describe, fit, and remember the last choice."""
from __future__ import annotations

import json
import re
import shlex
import tomllib
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path

from . import fit, paths
from .config import Profile

REMOTE_DIR = Path(__file__).parent / "remote"


@dataclass
class Model:
    name: str
    path: str
    weights_bytes: int
    config: dict = field(default_factory=dict)
    source: str = "folder"
    chat_tools: bool = False

    @property
    def id(self) -> str:
        """Served name: short, lowercase, stable (Qwen/Qwen3-4B -> qwen3-4b)."""
        return re.sub(r"[^a-z0-9._-]+", "-", self.name.split("/")[-1].lower()).strip("-")

    @property
    def kv_per_token(self) -> int:
        return fit.kv_bytes_per_token(self.config)

    @property
    def model_max(self) -> int | None:
        c = self.config.get("text_config") or self.config
        return c.get("max_position_embeddings")

    @property
    def quant(self) -> str:
        q = (self.config.get("quantization_config") or {}).get("quant_method")
        if q:
            return q
        c = self.config.get("text_config") or self.config
        return str(c.get("torch_dtype") or self.config.get("torch_dtype") or c.get("dtype") or "-")

    def family(self) -> dict:
        cat = tomllib.loads(resources.files("code_on").joinpath("catalog.toml").read_text())
        base = dict(cat["fallback"])
        for fam in cat["family"]:
            if re.search(fam["match"], self.name, re.IGNORECASE):
                return {**base, **{k: v for k, v in fam.items() if k != "match"}}
        return base

    def watchdog_model(self) -> dict:
        return {"name": self.name, "served_name": self.id, "path": self.path, "weights_bytes": self.weights_bytes,
                "kv_per_token": self.kv_per_token, "model_max": self.model_max}


def model_dirs(profile: Profile) -> list[str]:
    p = profile["paths"]
    dirs = [profile.expand(d) for d in [p["model_dir"], *p["extra_model_dirs"]] if d]
    return dirs


def scan(profile: Profile, transport, *, gpus: bool = True) -> dict:
    """Run scan.py on the target. Returns {"models": [Model], "gpus": [...], "host": str}."""
    script = (REMOTE_DIR / "scan.py").read_text()
    arg = json.dumps({"dirs": model_dirs(profile), "no_gpus": not gpus})
    py = profile["target"]["python"]
    r = transport.run(f"{py} - {shlex.quote(arg)}", input=script, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"model scan failed on {profile.name}: {r.stderr.strip()[-500:]}")
    data = json.loads(r.stdout)
    data["models"] = [Model(**{k: m.get(k) for k in Model.__dataclass_fields__}) for m in data["models"]]
    cache = {"models": [asdict(m) for m in data["models"]], "gpus": data["gpus"], "host": data["host"]}
    f = paths.ensure(paths.state_dir() / "models") / f"{profile.name}.json"
    f.write_text(json.dumps(cache))
    return data


def cached(profile_name: str) -> dict | None:
    f = paths.state_dir() / "models" / f"{profile_name}.json"
    if not f.exists():
        return None
    data = json.loads(f.read_text())
    data["models"] = [Model(**m) for m in data["models"]]
    return data


def find(models: list[Model], query: str) -> Model | None:
    q = query.lower()
    for m in models:
        if q in (m.id, m.name.lower()):
            return m
    hits = [m for m in models if q in m.name.lower()]
    return hits[0] if len(hits) == 1 else None


def fit_for(profile: Profile, model: Model, gpus: list[dict]) -> dict:
    """Fit on a known GPU (local/ssh) or on the best GPU type from the profile (slurm)."""
    s, lim = profile["session"], profile["limits"]
    kw = dict(mem_fraction=lim["max_gpu_mem_fraction"], max_context=s["max_context"],
              min_context=s["min_context"], model_max=model.model_max, agents=s["agents"])
    fixed = profile["engine"].get("fixed_context")
    if profile["type"] == "slurm":
        choice = pick_gpu_type(profile, model)
        if not choice:
            return {"fits": False, "context": 0, "gpu_util": 0, "reason": "no allowed GPU type is large enough"}
        out = {**choice["plan"], "gpu_type": choice["gres"], "partition": choice["partition"]}
        return {**out, "context": int(fixed)} if fixed else out
    if fixed:
        return {"fits": True, "context": int(fixed), "gpu_util": 0, "reason": ""}
    if not gpus:
        return {"fits": False, "context": 0, "gpu_util": 0, "reason": "no NVIDIA GPU found on the target"}
    g = gpus[0]
    return fit.plan(model.weights_bytes, model.kv_per_token, g["total"], g["free"], **kw)


def pick_gpu_type(profile: Profile, model: Model) -> dict | None:
    """The least capable GPU type that fits the model, with min_context for every agent, on an allowed partition.

    Sorted by `tier` (1 = workstation-class cards, higher = scarcer high-end cards), then VRAM, so an
    a100 or h100 is requested only when no lower-tier card can hold the model.
    """
    s, sl, lim = profile["session"], profile["slurm"], profile["limits"]
    want = sl["partition"]
    for g in sorted(profile.gpu_types(), key=lambda g: (g.get("tier", 1), g["vram_gb"])):
        if float(g.get("compute_cap") or 99) < float(sl.get("min_compute_cap") or 0):
            continue
        parts = [p for p in g.get("partitions", []) if (sl["lowp"] or p != "gpu_lowp")]
        if want != "auto":
            parts = [p for p in parts if p == want]
        if not parts:
            continue
        total = int(g["vram_gb"] * 1e9)
        p = fit.plan(model.weights_bytes, model.kv_per_token, total, total, mem_fraction=lim["max_gpu_mem_fraction"],
                     max_context=s["max_context"], min_context=s["min_context"], model_max=model.model_max,
                     agents=s["agents"])
        if p["fits"]:
            return {"gres": g["gres"], "partition": parts[0], "plan": p, "compute_cap": g.get("compute_cap", "")}
    return None


def last_used(profile_name: str) -> str | None:
    f = paths.state_dir() / "last-model.json"
    try:
        return json.loads(f.read_text()).get(profile_name)
    except (OSError, ValueError):
        return None


def remember(profile_name: str, model_name: str) -> None:
    f = paths.ensure(paths.state_dir()) / "last-model.json"
    try:
        data = json.loads(f.read_text())
    except (OSError, ValueError):
        data = {}
    data[profile_name] = model_name
    f.write_text(json.dumps(data))
