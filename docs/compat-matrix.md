# Compatibility matrix

Phase 0 results. Last updated 2026-11-11. Test scripts are in `tests/phase0/`.

## Test setup

- Workstation, vLLM 0.28.0, bound to `127.0.0.1` with an API key.
- `--gpu-memory-utilization 0.14 --max-model-len 32768 --max-num-seqs 2`, 4 CPU cores, `nice`d.
- One engine at a time, within the PLAN §9 VRAM budget. Both engines were stopped after testing.
- Harnesses: Claude Code 2.1.314, Codex 0.166.0, opencode 1.18.29. They were pointed straight at vLLM, with no gateway.

| Served name | Model | Weights | vLLM parsers |
|---|---|---|---|
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | 4.06 GB | `--tool-call-parser hermes --reasoning-parser qwen3` |
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` | 3.09 GB | `--tool-call-parser hermes` |

## API dialects

Each cell is a request with one tool. Both models gave the same result.

| Dialect | Non-streaming tool call | Streaming tool call |
|---|---|---|
| `/v1/chat/completions` | Pass | Pass |
| `/v1/messages` | Pass | Pass, with `input_json_delta` |
| `/v1/responses` | Pass | Pass |

Also on `/v1/messages`:

- `/v1/messages/count_tokens` works.
- Requests with `cache_control` and `thinking` are accepted. With the reasoning parser on, `thinking` blocks come back.
- `?beta=true`, which Claude Code adds, is accepted.

## Harness end-to-end task

The task was a toy repo with one failing test, and it passes only if the test goes green.

| Harness | `qwen3-1.7b` | `qwen2.5-1.5b` | Connection works? |
|---|---|---|---|
| opencode | **Pass** | Fail: ran a denied shell command | Yes |
| Claude Code | Fail: messaged a non-existent agent, or asked for the files | Fail: said `test_calc.py` didn't exist | Yes, once output tokens are limited |
| Codex | Fail: misused tool arguments, called `apply_patch` | Fail: edit not made | Yes, over `/v1/responses` |

All requests from the harnesses returned HTTP 200 once the Claude Code limit below was set. The failures are model decisions, not protocol errors. These were the 1.5–1.7B results. See the `Qwen3-4B` section below: Claude Code is proven end to end, opencode works with the `strip` fix, and Codex was dropped.

## Qwen3-4B harness comparison (2026-11-11)

Setup: `Qwen/Qwen3-4B` (8.04 GB, bf16), served as `qwen3-4b` by vLLM 0.28.0 with `--gpu-memory-utilization 0.20` (a one-off exception approved in PLAN §10), `--max-model-len 32768 --max-num-seqs 2 --enable-prefix-caching`, `hermes` tool parser and `qwen3` reasoning parser, 4 cores, `nice`d. At 0.14, vLLM only had room for 10,352 tokens of context. The engine took about 20 s to become healthy, with 42,768 tokens of KV cache.

Task: the toy repo with one failing test (`tests/phase0/toy`), using the same prompt and a fresh copy for each run, with a 600 s cap. Permissions: Claude Code `acceptEdits` plus `Bash(python3:*)`; opencode edits allowed and only `python3 *` allowed in the shell.

| Harness and setup | Pass | Wall time (passing runs) | Prompt tokens per run | Prefix cache hits | Failure mode |
|---|---|---|---|---|---|
| Claude Code, direct | **3/3** | 17–38 s | 61–66k | 80–82% | none |
| opencode, direct (isolated) | 2/3 | 13–14 s | 24–40k | 77–86% | edited without reading the file, guessed `oldString` |
| opencode + `strip` shim | **3/3** | 28–38 s | 37–45k | 84–86% | none (each run had one failed edit before a `read`, then recovered) |
| opencode + `split` shim | 2/3 | 28–34 s | 53–59k | 88–89% | edited without reading |
| opencode + `strip` + "read before editing" instruction | 1/3 | 28 s | 22–54k | 75–98% | instruction ignored; edited without reading |

Three runs per row, so differences of one run are within noise. The case for `strip` rests mainly on the mechanism below, not only on the pass rate.

Claude Code needed `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` and `CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768`, plus `ANTHROPIC_DEFAULT_{HAIKU,SONNET,OPUS}_MODEL=qwen3-4b`. Each passing run was read, run the test, edit, rerun the test, done, with the correct one-line fix. Its Edit tool refuses to edit a file that hasn't been read, which is probably why it never hit opencode's main failure.

### opencode finding: vLLM's streaming reasoning parser breaks after the first turn

- With `--reasoning-parser qwen3`, vLLM 0.28 separates reasoning into the `reasoning` field on the first turn. Once the request history holds an earlier assistant message with reasoning (`reasoning_content` or `reasoning`), the **streaming** path sends the whole `<think>…</think>` block as `content`. Non-streaming is unaffected. Reproduced with a minimal request.
- opencode streams and sends reasoning back as `reasoning_content`, so from the second turn on every reply had `<think>` text in it. That text went back into the history, inflating prompts and showing reasoning as visible output.
- **`strip`** (`tests/phase0/oc_shim.py`): remove `reasoning`/`reasoning_content` (and any leading `<think>…</think>` in `content`) from assistant messages before forwarding. This fixes the leak and keeps prompts small. **Chosen for the gateway.**
- **`split`**: leave the request alone and move a leading `<think>…</think>` in the streamed `content` back into `reasoning`. This also fixes the display, but prompts stay larger (the reasoning is replayed every turn) and it did no better.
- Qwen's own guidance is to leave earlier thinking out of the history, which matches `strip`.

### opencode finding: isolation and headless gotchas

- opencode reads `~/.opencode/` and any `opencode.json` in **parent folders** of the work dir, even with `OPENCODE_CONFIG` and `XDG_*` set, and a project file overrides `OPENCODE_CONFIG`. The first comparison runs (1/3) were affected and have been discarded. The adapter must run opencode with a private `HOME` (or equivalent) and keep generated configs out of the work dir's ancestors, or else merge with the user's config on purpose.
- `opencode run` without a terminal can wait forever on stdin and send no requests (twice in this session). Run it with `</dev/null` when headless.
- opencode sends a separate request to generate a session title, using the same model unless `small_model` is set.

### Codex: dropped

Codex was dropped from code-on on 2026-11-11 after 0/7 runs. Codex 0.166 offers `apply_patch` only as a Responses `custom` (freeform) tool. vLLM 0.28 accepts `custom` tools but silently drops them, so the model never gets an edit tool, and runs looped on `unsupported call: apply_patch` (up to 1.7M prompt tokens). A translating shim fixed the protocol, but Qwen3-4B then couldn't write the `*** Begin Patch` format. Codex also needs a hand-made `model_catalog_json` entry and replays malformed tool JSON that vLLM rejects with a 400.

### Implications

- **Gateway (§3.6):** for Qwen3-style reasoning models on vLLM, strip reasoning from the history on `/v1/chat/completions`. Keep `max_tokens` clamping. No `/v1/responses` work is needed now that Codex is gone.
- **opencode adapter (§3.7):** private `HOME`, configs outside the work dir's ancestors, `</dev/null` for headless runs.
- **Suggested harness for small models:** Claude Code first. opencode works with the `strip` fix, but a 4B model still sometimes edits before reading.

## Harness notes

**Claude Code**

- Sends `max_tokens: 32000` by default, which vLLM rejects with a 400 when the model's limit is 32768 and the prompt is non-trivial. `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` fixes this. The gateway should still clamp it (PLAN §3.6).
- Warns `unrecognized_model` and assumes a 200k context for unknown names, but accepts them. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is the variable to set. Its effect on compaction hasn't been tested.
- `CLAUDE_CODE_AUTO_COMPACT_WINDOW` has a 100k minimum, so it can't be used for small-context models.
- `--tools Read Edit Bash` narrows the tool list.

**Codex** (kept for the record; Codex was dropped on 2026-11-11)

- Accepts a custom provider through `-c`, with `wire_api="responses"` and `env_key`. `CODEX_HOME` isolates its state.
- Warns that model metadata isn't found and uses fallback metadata. Whether that causes the `apply_patch` rejection is unconfirmed.
- Refuses to create helper binaries when `CODEX_HOME` is under `/tmp`, so code-on must keep it elsewhere.

**opencode**

- `@ai-sdk/openai-compatible` works with `{env:...}` for the key. `XDG_*` variables and `OPENCODE_CONFIG` isolate it.
- `permission` rules with a default of `deny` work, and they stopped the denied command.

## Parsers and caching

- `hermes` works for both models, including streaming.
- Reasoning text from `qwen3-1.7b` reached the output of Codex and opencode as `<think>` tags. Explained 2026-11-11: vLLM's streaming reasoning parser fails once the history contains reasoning (see the Qwen3-4B section), and the gateway's `strip` fix resolves it.
- Prefix cache hit rate reached 81% during the `qwen3-1.7b` runs.

## Timing

- `qwen2.5-1.5b` took about 30 seconds from start to healthy. `qwen3-1.7b` loaded within about a minute and a half.
- These small-model numbers say nothing about coding-grade models.

## Decisions

- **The gateway is mostly a passthrough, with a few fixes.** vLLM serves all three dialects natively, so neither LiteLLM nor a full translation layer is needed for vLLM. The compat layer from PLAN §3.6 is still needed for `max_tokens` clamping and, from the 2026-11-11 tests, for stripping reasoning from the history on `/v1/chat/completions` (vLLM streaming parser bug). llama.cpp and ollama still need checking in Phase 5.
- **Small models can't be the end-to-end test.** 1.5–1.7B models prove the connection, not the agent loop. `Qwen3-4B` is enough for Claude Code (3/3) and for opencode with the `strip` fix (3/3).

## code-on v1, local verification (2026-11-11)

All through code-on itself (gateway, watchdog, harness adapters), on the workstation.

| Check | Result |
|---|---|
| vLLM 0.28 via code-on, `Qwen3-1.7B` at 0.14 GPU memory, 4 cores, `nice`d | Ready in 30 s, 32k context. API key reaches vLLM through `VLLM_API_KEY` (401 without it, not on the command line) |
| Anthropic `/v1/messages` with a tool, through the gateway | `tool_use` returned, `max_tokens: 32000` clamped |
| `claude -p` and `opencode run` through code-on | Both answer |
| Switch `Qwen3-1.7B` → `Qwen2.5-1.5B-Instruct` mid-session | Request held ~25 s during the swap, then answered by the new model |
| `code-on down` | Engine stopped, its GPU memory released |
| In-session switching in Claude Code (`--model`, the same path as `/model`, and the `/switch` command) | Both switch the backend; checked against the fake engine with `claude -p` |
| In-session switching in opencode (asking for another listed model) | Switches the backend (gateway test) |
| No-footprint check with a fresh `HOME` | Only code-on's folders change, plus npm's shared download cache (`~/.npm/_cacache`, written when opencode fetches its provider package). The real opencode folders are unchanged |

SSH paths were tested against a user-level `sshd` on 127.0.0.1 (key auth): `direct`, `proxyjump` and `proxycommand` chains, tunnels through the ControlMaster, a dropped connection in `prompt` mode (requests get a clear "run `code-on auth`" error, then recover), and the SLURM target with a fake `sbatch`/`squeue`/`scancel` (queued → running → switch within the job → `scancel`).

## Startup time, precompiled kernels and `pull` (2026-11-12)

On the workstation, vLLM 0.33, FlashInfer 0.7.2 (CUDA 13.0 PyTorch).

| Check | Result |
|---|---|
| First real session, a 27B model, env without FlashInfer's precompiled kernels | Ready after about 3 min: weights 11 s, torch.compile 18 s, then about 90 s with FlashInfer compiling kernels at startup and capturing CUDA graphs. The status said only "loading" throughout |
| `code-on engine install workstation` on that env | Added `flashinfer-cubin` and `flashinfer-jit-cache` (cu130) at FlashInfer's version, in place; `import vllm` still passes; `doctor` shows the kernels |
| `code-on pull` of `Qwen/Qwen3-0.6B` into a scratch folder | 1.5 GB in 8 files with the engine env's real `hf`; the scan finds it and it fits |
| `Qwen3-0.6B` at ≤ 0.2 GPU memory, fresh private HOME, first start | Ready in 103 s, no FlashInfer JIT. 66 s of it was CUDA graph capture compiling Triton/inductor kernels into HOME's caches |
| The same, second start | Ready in 21 s |
| Loading stages in `code-on status` | starting vLLM → setting up the engine → weights loaded → compiling → warming up → capturing CUDA graphs n/m → tuning kernels → ready |
| `pull` of a toy model whose context window is 2k | Refused before download (context window below `min_context`); `--force` downloads it |

## Not tested yet

- Anything on the real HPC: `ControlMaster` through ProxyJump at SWC, `credentials` mode against real password prompts, job submission, node access, `engine install` there.
- The interactive TUI flows (`/model` typed in Claude Code's TUI, the opencode model list) by hand. The same requests were checked headless.
- A multi-file task in the harness comparison, and context overflow and compaction behaviour with a real model.
