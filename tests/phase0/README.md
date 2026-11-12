# Phase 0 test scripts

Throwaway Phase 0 harness tests (PLAN §9). Results are in `docs/compat-matrix.md`. Codex was dropped from code-on on 2026-11-11, so only Claude Code and opencode are covered.

- `serve.sh [vllm args]`: serves `Qwen3-4B` from `$CODE_ON_TEST_MODELS` on `127.0.0.1:8011` (0.20 GPU util, 4 cores, `nice`d). Run it with `--max-model-len 32768`.
  Needs an API key file: `head -c 24 /dev/urandom | base64 | tr -d '/+=' > apikey; chmod 600 apikey`
  (or set `CODE_ON_TEST_KEY_FILE`). The key file is git-ignored and must never be committed.
- `run.sh <claude|opencode> <label>`: one run on a fresh copy of `toy/`. It appends pass/fail, wall time and vLLM token and cache deltas to `runs/results.txt`.
  `OC_CONFIG=cfg/opencode-strip.json` selects an opencode config. Set `CODE_ON_TEST_RUNS` and `CODE_ON_TEST_STATE` to keep output elsewhere.
- `oc_shim.py <port> <upstream> <strip|split> [log]`: prototype gateway fix for the vLLM 0.28 streaming reasoning bug (see the compat matrix).
  Start it with `strip` on port 8014 for `cfg/opencode-strip*.json`.
- A "read a file before editing it" instruction in the opencode config was tried and made things worse (1/3), so it was dropped.

opencode isolation: it reads `~/.opencode/` and any `opencode.json` in parent folders of the work dir, even with `OPENCODE_CONFIG`
and `XDG_*` set. `run.sh` gives it a private `HOME`. Keep configs out of the work dir's ancestor folders.

Stop the engine and shims after each test (§9).
