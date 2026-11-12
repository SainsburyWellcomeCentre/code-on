#!/usr/bin/env bash
# usage: CODE_ON_TEST_MODELS=/path/to/models serve.sh <extra vllm args...>
S=$(dirname "$0")
: "${CODE_ON_TEST_MODELS:?set CODE_ON_TEST_MODELS to the folder holding Qwen3-4B}"
exec taskset -c 0-3 nice -n 10 vllm serve "$CODE_ON_TEST_MODELS/Qwen3-4B" \
  --served-model-name qwen3-4b --host 127.0.0.1 --port 8011 --api-key "$(cat ${CODE_ON_TEST_KEY_FILE:-$S/apikey})" \
  --gpu-memory-utilization 0.20 --max-num-seqs 2 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 \
  --enable-prefix-caching "$@"
