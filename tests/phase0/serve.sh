#!/usr/bin/env bash
# usage: serve.sh <extra vllm args...>
S=$(dirname "$0")
exec taskset -c 0-3 nice -n 10 vllm serve /mnt/ssd01/ai/models/Qwen3-4B \
  --served-model-name qwen3-4b --host 127.0.0.1 --port 8011 --api-key "$(cat ${CODE_ON_TEST_KEY_FILE:-$S/apikey})" \
  --gpu-memory-utilization 0.20 --max-num-seqs 2 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --enable-prefix-caching "$@"
