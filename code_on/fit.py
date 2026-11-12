"""Fit-checker maths. Standard library only: this file is also copied to targets
so the watchdog can size the context on the GPU it actually got.
"""
from __future__ import annotations

GIB = 1024 ** 3
DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "float8": 1, "fp8": 1, "int8": 1, "auto": 2}


def kv_bytes_per_token(cfg: dict) -> int:
    """KV cache bytes per token from a HF config.json (text part)."""
    c = cfg.get("text_config") or cfg
    layers = c.get("num_hidden_layers") or c.get("n_layer") or 0
    heads = c.get("num_attention_heads") or c.get("n_head") or 0
    kv_heads = c.get("num_key_value_heads") or heads
    head_dim = c.get("head_dim") or ((c.get("hidden_size") or 0) // heads if heads else 0)
    if c.get("layer_types"):  # hybrid models: only full-attention layers keep a growing cache
        full = sum(1 for t in c["layer_types"] if "full" in str(t) or t == "attention")
        layers = full or layers
    dtype = str(c.get("torch_dtype") or cfg.get("torch_dtype") or c.get("dtype") or "bfloat16")
    return int(2 * layers * kv_heads * head_dim * DTYPE_BYTES.get(dtype, 2))


def overhead_bytes(weights: int) -> int:
    """Activations, CUDA graphs and allocator slack. Measured ~1.1 GiB for a 4B model on vLLM 0.28."""
    return int(1.5 * GIB + 0.05 * weights)


def plan(weights: int, kv_per_token: int, total: int, free: int, *, mem_fraction: float,
         max_context: int, min_context: int, model_max: int | None = None, agents: int = 1) -> dict:
    """Pick memory use and context for one GPU.

    Returns {"fits": bool, "context": int, "gpu_util": float, "reason": str}.
    `total`/`free` are bytes of GPU memory; vLLM's --gpu-memory-utilization is a share of total.
    `agents` is how many agents may work at once: the KV cache holds a full context for each.
    """
    agents = max(int(agents or 1), 1)
    budget = min(total * mem_fraction, free - 0.3 * GIB)
    room = budget - weights - overhead_bytes(weights)
    cap = min(max_context, model_max or max_context)
    if kv_per_token <= 0:
        ctx = cap if room > 0 else 0
    else:
        ctx = int(room // (kv_per_token * agents)) if room > 0 else 0
    ctx = min(ctx, cap)
    ctx -= ctx % 256
    if model_max and model_max < min_context:
        return {"fits": False, "context": max(ctx, 0), "gpu_util": 0.0,
                "reason": f"its context window is {model_max // 1024 or model_max}{'k' if model_max >= 1024 else ''} "
                          f"tokens, below the profile's min_context ({min_context // 1024}k)"}
    if ctx < min_context:
        need =weights + overhead_bytes(weights) + agents * min_context * max(kv_per_token, 0)
        who = f" for each of {agents} agents" if agents > 1 else ""
        return {"fits": False, "context": max(ctx, 0), "gpu_util": 0.0,
                "reason": f"needs {need / GIB:.1f} GiB for {min_context // 1024}k context{who}, "
                          f"{max(budget, 0) / GIB:.1f} GiB available"}
    used = weights + overhead_bytes(weights) + agents * ctx * kv_per_token + 0.2 * GIB
    util = min(round(used / total + 0.005, 2), round(budget / total, 2))
    return {"fits": True, "context": ctx, "gpu_util": util, "reason": ""}
