"""Runs on the target (standard library only): list models in folders and the GPUs.

usage: python3 scan.py '<json: {"dirs": [...]}>'   -> prints JSON
Finds plain HF model folders (config.json + *.safetensors) and HF cache snapshots.
"""
import json
import os
import subprocess
import sys

KEEP = ("architectures", "model_type", "torch_dtype", "dtype", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "hidden_size", "max_position_embeddings", "layer_types",
        "quantization_config", "vision_config")


def slim(cfg):
    out = {k: cfg[k] for k in KEEP if k in cfg}
    if isinstance(cfg.get("text_config"), dict):
        out["text_config"] = slim(cfg["text_config"])
    if "quantization_config" in out:
        q = out["quantization_config"]
        out["quantization_config"] = ({k: q.get(k) for k in ("quant_method", "quant_algo", "format") if q.get(k)}
                                      if isinstance(q, dict) else {})
    if "vision_config" in out:
        out["vision_config"] = True
    return out


def model_at(path, name, source):
    cfg_file = os.path.join(path, "config.json")
    if not os.path.isfile(cfg_file):
        return None
    try:
        files = os.listdir(path)
    except OSError:
        return None
    weights = [f for f in files if f.endswith(".safetensors")]
    if not weights:
        return None
    size = 0
    for f in weights:
        try:
            size += os.stat(os.path.join(path, f)).st_size  # follows HF cache symlinks
        except OSError:
            return None  # incomplete download
    try:
        with open(cfg_file) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return None
    has_tools = False
    tc = os.path.join(path, "tokenizer_config.json")
    if os.path.isfile(tc):
        try:
            with open(tc) as fh:
                tpl = json.load(fh).get("chat_template") or ""
            has_tools = "tools" in str(tpl)
        except (OSError, ValueError):
            pass
    if os.path.isfile(os.path.join(path, "chat_template.jinja")):
        try:
            with open(os.path.join(path, "chat_template.jinja")) as fh:
                has_tools = has_tools or "tools" in fh.read()
        except OSError:
            pass
    return {"name": name, "path": path, "source": source, "weights_bytes": size, "config": slim(cfg),
            "chat_tools": has_tools}


def scan_dir(root):
    found = []
    root = os.path.expanduser(root)
    if not os.path.isdir(root):
        return found
    hub = os.path.join(root, "hub") if os.path.isdir(os.path.join(root, "hub")) else root
    for entry in sorted(os.listdir(hub)):
        full = os.path.join(hub, entry)
        if entry.startswith("models--") and os.path.isdir(os.path.join(full, "snapshots")):
            snaps = os.path.join(full, "snapshots")
            ref = os.path.join(full, "refs", "main")
            pick = None
            if os.path.isfile(ref):
                with open(ref) as fh:
                    pick = fh.read().strip()
            cands = [pick] if pick and os.path.isdir(os.path.join(snaps, pick)) else sorted(os.listdir(snaps))
            for snap in cands:
                m = model_at(os.path.join(snaps, snap), entry[len("models--"):].replace("--", "/"), "hf-cache")
                if m:
                    found.append(m)
                    break
        elif os.path.isdir(full):
            m = model_at(full, entry, "folder")
            if m:
                found.append(m)
            else:  # one level of org/name nesting
                try:
                    subs = sorted(os.listdir(full))
                except OSError:
                    subs = []
                for sub in subs:
                    m = model_at(os.path.join(full, sub), entry + "/" + sub, "folder")
                    if m:
                        found.append(m)
    return found


def gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            res.append({"name": parts[0], "total": int(float(parts[1])) * 1024 * 1024,
                        "free": int(float(parts[2])) * 1024 * 1024, "compute_cap": parts[3]})
    return res


def main():
    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    seen, models = set(), []
    for d in args.get("dirs", []):
        for m in scan_dir(d):
            key = os.path.realpath(m["path"])
            if key not in seen:
                seen.add(key)
                models.append(m)
    out = {"models": models, "gpus": [] if args.get("no_gpus") else gpus(), "host": os.uname().nodename}
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
