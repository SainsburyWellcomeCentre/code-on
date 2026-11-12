"""Real vLLM on a local GPU, within the dev budget (PLAN §9): Qwen3-1.7B and
Qwen2.5-1.5B, at most 0.14 of GPU memory, 4 cores, niced, stopped at the end.

Opt-in:  CODE_ON_TEST_MODELS=/path/to/models pytest -m gpu
The folder must hold Qwen3-1.7B and Qwen2.5-1.5B-Instruct. It's machine-specific, so it never goes in the repo.
"""
import os
import shutil
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.gpu
MODELS = Path(os.environ.get("CODE_ON_TEST_MODELS", "/nonexistent"))


@pytest.fixture
def gpu_profile(code_on):
    if not shutil.which("vllm") or not (MODELS / "Qwen3-1.7B").exists():
        pytest.skip("needs vllm on PATH and CODE_ON_TEST_MODELS pointing at the small test models")
    code_on("setup", "--defaults")
    code_on.write_profile("gpu", f'''
type = "local"
[paths]
model_dir = "{MODELS}"
[engine]
vllm = "vllm"
prefix = ["taskset", "-c", "0-3", "nice", "-n", "10"]
[session]
max_context = 32768
min_context = 8192
idle_timeout_min = 10
[limits]
max_gpu_mem_fraction = 0.14
''')


def test_vllm_serve_switch_and_stop(code_on, gpu_profile, tmp_path):
    out = code_on("models", "gpu").stdout
    assert "Qwen3-4B" in out and "doesn't fit" in out  # over budget at 0.14
    code_on("up", "gpu", "-m", "qwen3-1.7b", timeout=400)
    base, token = code_on.gateway()
    r = httpx.post(f"{base}/v1/messages", headers={"x-api-key": token}, timeout=120, json={
        "model": "claude-x", "max_tokens": 32000,
        "messages": [{"role": "user", "content": "What is 2+2? Use the calc tool."}],
        "tools": [{"name": "calc", "description": "calculator",
                   "input_schema": {"type": "object", "properties": {"expr": {"type": "string"}}}}]})
    assert r.status_code == 200
    assert any(b["type"] == "tool_use" for b in r.json()["content"])
    code_on("switch", "qwen2.5-1.5b-instruct", "--no-wait")
    r = httpx.post(f"{base}/v1/chat/completions", headers={"Authorization": f"Bearer {token}"}, timeout=400,
                   json={"model": "code-on", "max_tokens": 20, "messages": [{"role": "user", "content": "Say hi"}]})
    assert r.status_code == 200 and r.json()["model"] == "qwen2.5-1.5b-instruct"
    code_on("down", timeout=120)
