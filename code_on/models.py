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
                "kv_per_token": self.kv_per_token, "model_max": self.model_max, "kv_heads": fit.kv_heads(self.config)}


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
        if (too_big := over_size_cap(profile, model)):
            return {"fits": False, "context": 0, "gpu_util": 0, "reason": too_big}
        choice = pick_gpu_type(profile, model)
        if not choice:
            return {"fits": False, "context": 0, "gpu_util": 0, "reason": why_no_gpu(profile, model)}
        out = {**choice["plan"], "gpu_type": choice["gres"], "partition": choice["partition"], "gpus": choice["gpus"],
               "weights_bytes": model.weights_bytes}
        return {**out, "context": int(fixed)} if fixed else out
    if fixed:
        return {"fits": True, "context": int(fixed), "gpu_util": 0, "reason": ""}
    if not gpus:
        return {"fits": False, "context": 0, "gpu_util": 0, "reason": "no NVIDIA GPU found on the target"}
    g = gpus[0]
    need = fit.min_compute_cap(model.config)
    if need and float(g.get("compute_cap") or 99) < need:
        return {"fits": False, "context": 0, "gpu_util": 0,
                "reason": f"its weight format needs compute capability {need:.1f} (Blackwell), "
                          f"the GPU has {g.get('compute_cap')}"}
    return fit.plan(model.weights_bytes, model.kv_per_token, g["total"], g["free"], **kw)


GPU_COUNTS = (1, 2, 4)  # tensor parallel sizes code-on uses


def gpu_label(f: dict) -> str:
    """"l40s" or "2× l40s" for a fit result."""
    if not f.get("gpu_type"):
        return ""
    n = int(f.get("gpus") or 1)
    return f"{n}× {f['gpu_type']}" if n > 1 else f["gpu_type"]


def over_size_cap(profile: Profile, model: Model) -> str:
    cap = profile["limits"]["max_weights_gb"]
    if model.weights_bytes > cap * 1e9:
        return (f"its weights are {model.weights_bytes / 1e9:.0f} GB, over limits.max_weights_gb ({cap:g} GB); "
                "models that big would take over a shared node, so code-on doesn't run them on the cluster")
    return ""


def pick_gpu_type(profile: Profile, model: Model, *, lowp: bool | None = None, agents: int | None = None,
                  max_gpus: int | None = None) -> dict | None:
    """The smallest allocation that fits the model, with min_context for every agent, on an allowed partition.

    Candidates are (GPU type, count) with count 1, 2 or 4, up to `limits.max_gpus`, the type's
    `max_per_node` (a job's GPUs are on one node) and what the model can split over (tensor parallel).
    Order: fewest GPUs, then `tier` (1 = workstation-class cards, higher = scarcer), then VRAM, so one
    GPU is used whenever one is enough and an a100 or h100 only when no lower tier can hold the model.
    `lowp`/`agents`/`max_gpus` override the profile, to explain why nothing fits.
    """
    s, sl, lim = profile["session"], profile["slurm"], profile["limits"]
    want = sl["partition"]
    allow_lowp = sl["lowp"] if lowp is None else lowp
    cap = lim["max_gpus"] if max_gpus is None else max_gpus
    need_cc = max(float(sl.get("min_compute_cap") or 0), fit.min_compute_cap(model.config))
    cands = []
    for g in profile.gpu_types():
        if float(g.get("compute_cap") or 99) < need_cc:
            continue
        parts = [p for p in g.get("partitions", []) if (allow_lowp or p != "gpu_lowp")]
        if want != "auto":
            parts = [p for p in parts if p == want]
        if not parts:
            continue
        for n in GPU_COUNTS:
            if n <= min(cap, int(g.get("max_per_node") or 1)) and fit.tp_ok(model.config, n):
                cands.append((n, g.get("tier", 1), g["vram_gb"], g, parts))
    for n, _, _, g, parts in sorted(cands, key=lambda c: c[:3]):
        total = int(g["vram_gb"] * 1e9)
        p = fit.plan(model.weights_bytes, model.kv_per_token, total, total, mem_fraction=lim["max_gpu_mem_fraction"],
                     max_context=s["max_context"], min_context=s["min_context"], model_max=model.model_max,
                     agents=s["agents"] if agents is None else agents, gpus=n,
                     shards=fit.kv_shards(model.config, n))
        if p["fits"]:
            return {"gres": g["gres"], "partition": parts[0], "plan": p, "compute_cap": g.get("compute_cap", ""),
                    "gpus": n}
    return None


def why_no_gpu(profile: Profile, model: Model) -> str:
    """Plain-words reason nothing fits, and what (if anything) would make it fit."""
    from .config import HARD_MAX_GPUS
    s, sl, lim = profile["session"], profile["slurm"], profile["limits"]
    need_cc = fit.min_compute_cap(model.config)
    if need_cc and not any(float(g.get("compute_cap") or 0) >= need_cc for g in profile.gpu_types()):
        return (f"its weight format (FP4) needs compute capability {need_cc:.1f} (Blackwell), and no GPU in this "
                "profile has it; pick a BF16, FP8, AWQ/GPTQ or MXFP4 version of the model")
    if not sl["lowp"] and (c := pick_gpu_type(profile, model, lowp=True)):
        return (f"it fits only on {gpu_label({'gpu_type': c['gres'], 'gpus': c['gpus']})} in the preemptible "
                "gpu_lowp partition; set slurm.lowp = true in the profile to allow that (the job can be stopped "
                "when higher-priority work arrives)")
    if lim["max_gpus"] < HARD_MAX_GPUS and (c := pick_gpu_type(profile, model, max_gpus=HARD_MAX_GPUS)):
        return (f"it needs {gpu_label({'gpu_type': c['gres'], 'gpus': c['gpus']})}, more than limits.max_gpus "
                f"({lim['max_gpus']}); raise it to {c['gpus']} only if you really need this model"
                + (" (and set slurm.lowp = true)" if c["partition"] == "gpu_lowp" and not sl["lowp"] else ""))
    if s["agents"] > 1 and pick_gpu_type(profile, model, agents=1, lowp=True, max_gpus=HARD_MAX_GPUS):
        return (f"no allowed GPUs hold {s['min_context'] // 1024}k context for each of {s['agents']} agents; "
                "lower session.agents or session.min_context")
    return (f"it needs more than {HARD_MAX_GPUS} of any GPU in this profile ({model.weights_bytes / 1e9:.0f} GB of "
            f"weights plus {s['min_context'] // 1024}k context), which would take over a shared node; "
            "choose a smaller or quantized model")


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
