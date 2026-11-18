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
    elif (every := c.get("full_attention_interval")) and int(every) > 1:  # Qwen3-Next: 1 attention layer in N
        layers = layers // int(every) or layers
    dtype = str(c.get("torch_dtype") or cfg.get("torch_dtype") or c.get("dtype") or "bfloat16")
    return int(2 * layers * kv_heads * head_dim * DTYPE_BYTES.get(dtype, 2))


NCCL_BYTES = int(0.75 * GIB)  # per-GPU buffers for tensor parallel communication


def kv_heads(cfg: dict) -> int:
    c = cfg.get("text_config") or cfg
    heads = c.get("num_attention_heads") or c.get("n_head") or 0
    return int(c.get("num_key_value_heads") or heads or 0)


def tp_ok(cfg: dict, gpus: int) -> bool:
    """Whether vLLM can split this model over `gpus` GPUs (tensor parallel): heads must divide evenly."""
    if gpus <= 1:
        return True
    c = cfg.get("text_config") or cfg
    heads, kv = int(c.get("num_attention_heads") or 0), kv_heads(cfg)
    if not heads:
        return False
    return heads % gpus == 0 and (not kv or kv % gpus == 0 or gpus % kv == 0)


def kv_shards(cfg: dict, gpus: int) -> int:
    """How many ways the KV cache splits over `gpus`: KV heads are copied when there are fewer than GPUs."""
    kv = kv_heads(cfg)
    return max(1, min(gpus, kv)) if kv else gpus


def min_compute_cap(cfg: dict) -> float:
    """Lowest GPU compute capability that can serve this checkpoint's weight format, 0 if any can.

    NVFP4 (ModelOpt or compressed-tensors) needs Blackwell (10.0) kernels. MXFP4 (gpt-oss), FP8, AWQ
    and GPTQ have Ampere (8.0) paths in vLLM, which `slurm.min_compute_cap` already requires.
    """
    q = (cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {})
    if not isinstance(q, dict):
        return 0.0
    text = " ".join(str(q.get(k) or "") for k in ("quant_method", "quant_algo", "format")).lower()
    if "fp4" in text and "mxfp4" not in text:
        return 10.0
    return 0.0


def overhead_bytes(weights: int) -> int:
    """Activations, CUDA graphs and allocator slack. Measured ~1.1 GiB for a 4B model on vLLM 0.28."""
    return int(1.5 * GIB + 0.05 * weights)


def plan(weights: int, kv_per_token: int, total: int, free: int, *, mem_fraction: float,
         max_context: int, min_context: int, model_max: int | None = None, agents: int = 1,
         gpus: int = 1, shards: int | None = None) -> dict:
    """Pick memory use and context for one GPU, or for `gpus` identical GPUs with tensor parallel.

    Returns {"fits": bool, "context": int, "gpu_util": float, "reason": str}.
    `total`/`free` are bytes of memory of one GPU (the least free one); vLLM's
    --gpu-memory-utilization is a share of total and applies to every GPU.
    `agents` is how many agents may work at once: the KV cache holds a full context for each.
    With tensor parallel each GPU holds 1/gpus of the weights and 1/shards of the KV cache
    (`shards` = kv_shards(); KV heads are copied when there are fewer of them than GPUs).
    """
    agents = max(int(agents or 1), 1)
    gpus = max(int(gpus or 1), 1)
    shards = max(1, min(int(shards or gpus), gpus))
    weights = int(weights / gpus)  # from here on, everything is per GPU
    kv_per_token = int(kv_per_token / shards)
    budget = min(total * mem_fraction, free - 0.3 * GIB)
    room = budget - weights - overhead_bytes(weights) - (NCCL_BYTES if gpus > 1 else 0)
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
        need = (weights + overhead_bytes(weights) + agents * min_context * max(kv_per_token, 0)
                + (NCCL_BYTES if gpus > 1 else 0))
        who = f" for each of {agents} agents" if agents > 1 else ""
        per = f" per GPU on {gpus} GPUs" if gpus > 1 else ""
        return {"fits": False, "context": max(ctx, 0), "gpu_util": 0.0,
                "reason": f"needs {need / GIB:.1f} GiB{per} for {min_context // 1024}k context{who}, "
                          f"{max(budget, 0) / GIB:.1f} GiB available"}
    used = (weights + overhead_bytes(weights) + agents * ctx * kv_per_token + 0.2 * GIB
            + (NCCL_BYTES if gpus > 1 else 0))
    util = min(round(used / total + 0.005, 2), round(budget / total, 2))
    return {"fits": True, "context": ctx, "gpu_util": util, "reason": ""}
