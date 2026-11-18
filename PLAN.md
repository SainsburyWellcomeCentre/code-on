# code-on — Implementation Plan

> Status: v1 built and tested locally (2026-11-11), logins/engine/fair-use reworked 2026-11-12. Revision 6.
> Goal: use familiar coding-agent harnesses (Claude Code, opencode, ollama CLI) from any machine, with the LLM running on a GPU host you choose through a profile. The defaults are the SWC UCL HPC and your workstation. It should feel like using Claude Code / opencode normally.

## Standing rules

1. **Git belongs to the user.** Agents don't run `git init`, commit, branch or push. The one exception is worktree handling for parallel agents (rule 2).
2. **Parallel agents:** worktrees are merged and cleaned up at the end of the job, leaving no worktree or temporary branch behind. This needs a git repo, so until one exists work runs sequentially. Merged work lands in the main checkout as uncommitted changes (`git merge --squash --no-commit`), so the commits stay the user's.
3. **Small resource footprint while building** (budgets in §9). Large-model runs happen only with the user's explicit go-ahead.
4. **Everything is changeable.** Each default in this plan is a setup value or a profile field, and SWC specifics live only in the shipped `hpc` profile.
5. **Usernames and passwords are never shared.** The user won't give them to an agent and agents never ask. They stay in the user's local profile or credential file. Code, docs, tests and logs use placeholders, and code-on redacts the username from its output. Anything needing a login is run by the user, or later by code-on from the user's own files.
6. **No sensitive information in agent memory.** This covers credentials, usernames, keys, tokens and private host details. Use placeholders instead.
7. **The bastion is only a gateway.** Nothing runs there except the `nc` relay for the SSH connection. `hpc-gw2` only submits and watches jobs, and the work runs on compute nodes.
8. **Log in to SWC as little as possible.** Setting up SSH keys got the user temporarily logged out, so SWC may react to unusual login activity. code-on must not try key login there, retry a failed password, or probe chains repeatedly. See §3.1.
9. **Ask before every HPC command (non-negotiable, set 2026-11-11).** Before any command touching the bastion, `hpc-gw2`, compute nodes, SLURM or `/ceph`, the agent explains what it does, why, what it changes and how many logins it costs, shows the exact command with `$U`, and waits for an explicit yes. Earlier approvals, this plan and auto mode don't count. Prefer the user running it as `! <command>`. Also in `CLAUDE.md`.
10. **Plain `claude` and `opencode` stay untouched (set 2026-11-11).** Run without code-on, they must start exactly as they would if code-on weren't installed. code-on never writes to the harnesses' own config or state (`~/.claude/`, `~/.claude.json`, `~/.config/opencode/`, `~/.opencode/`, `~/.local/share/opencode/`), never puts an `opencode.json`, `.claude/` or `CLAUDE.md` into a project, and never adds harness variables (`ANTHROPIC_BASE_URL`, `OPENCODE_CONFIG` and the like) to shell rc files. Everything is set per session in the environment of the process code-on `exec`s, pointing at code-on-owned folders (§3.7). `code-on env` only prints `export` lines for the current shell. Tests check this (§9). Also in `CLAUDE.md`.

11. **No details that identify the user's machines in the repo (set 2026-11-12).** Docs, code comments, tests, fixtures and commit messages must not contain a machine's hostname, IP address, GPU model or memory size, disk layout or mount paths, home-folder paths, OS or driver versions, or which software is installed where. Use generic wording ("the workstation", "a local GPU") and placeholders (`<host>`, `$CODE_ON_TEST_MODELS`). Tests that need machine-specific paths take them from environment variables. Shared HPC facts that every SWC user can see (the bastion, `hpc-gw2`, partitions, GPU types from `sinfo`) are fine. A test (`test_no_machine_details_in_repo`) checks for private addresses, `/mnt/` and `/home/` paths and this machine's hostname. Also in `CLAUDE.md`.

## Start here next session

Last updated 2026-11-12. **code-on v1 is built** (`code_on/`, README) and tested locally: 146 tests without a GPU (fake engine, fake SLURM, user-level `sshd`, real `claude`/`opencode` with a no-footprint check) plus an opt-in GPU test (`pytest -m gpu`, Qwen3-1.7B within §9 budgets). Results are in `docs/compat-matrix.md`. The first HPC job (`engine install hpc`) was submitted on 2026-11-12 and was waiting on the `cpu` partition (see fourth pass below).

What v1 covers: setup and profiles, credentials and askpass, SSH transport (`proxyjump`, `proxycommand`, `direct`) with one ControlMaster per profile, model scan (HF folders and HF cache) and picker, fit-checker, watchdog (sizes context on the GPU, idle stop, in-place switch), local/ssh/slurm targets, gateway (hold, switch on request, compat fixes, context-overflow message), Claude Code and opencode adapters, `doctor`, `engine install`.

Not in v1: `forward`/`relay` chains, llama.cpp and ollama engines, walltime resubmission, keeping the old job serving while a new GPU type starts, `bench`, `attach`. (`pull` was added 2026-11-12, see below.)

Added 2026-11-12 (second pass, simplified at the user's request):
- **Two accounts, named once.** `credentials.toml` has one section per *account* (`[swc]`, `[workstation]`), not per profile. Profiles name them: `access.account` for the host, `access.jump_account` for the gateway (default: same). `hpc` = swc for both hops. `workstation` = swc then workstation through the gateway, workstation alone when direct. Usernames likewise: `username` and `jump_username`. An old `[hpc]`-style section is still used when the named account is missing. The per-hop `jump_password*` keys of the first pass and `entry_password` are gone.
- **Stop, don't guess.** Before any login, `credentials` mode checks every account in the chain has a password and otherwise names the missing entry (no login attempted). During login the askpass helper answers only a prompt it can map to one account; a bare `Password:` with two accounts in the chain, an unknown host or a rejected password stops the login with a message saying what to fix. Prompt mode prints the order up front (`2 passwords: ssh.swc.ucl.ac.uk (swc), then <host> (workstation)`).
- **Gateway or direct, per network.** `access.route = "auto" | "jump" | "direct"`. `auto` (the `workstation` default) goes straight to the host when its SSH port answers (office ethernet or VPN), else through `jump_hosts`. The check is a TCP connect, not a login. `hpc` stays `jump`. `CODE_ON_ROUTE` overrides it for one shell. A profile whose host is this machine is `local` even when it has a gateway.
- **One engine env, no GPU type.** `engine install` builds a single `code-on-vllm` env (PyPI vLLM/PyTorch wheels cover all current architectures), so `--gpu-type` is gone. Each install is a new dated folder, checked with `import vllm`, then the `code-on-vllm` link moves to it; running engines keep their folder, a broken build never becomes current, and the previous folder stays for rollback.
- **One env per user, fast partition first (sharing dropped at the user's request).** `engine install` does nothing if a working env is already in `env_root` or `env_fallback` (`--upgrade` rebuilds). Otherwise it builds in `env_root` (`/ceph/python_envs/{username}` on hpc, the fast partition) if that folder exists, and code-on never creates it; else in `env_fallback` (`~/python_envs`, created, with a home-quota warning). Sessions look in the same order. On SLURM the "already there" check is an `ls` on the login node, so it never costs a job.
- **GPU choice by need.** Each `slurm.gpu_types` entry has a `tier` (1 workstation-class, 2 L40S, 3 A100, 4 H100/H200); the picker takes the lowest tier that fits, then the smallest VRAM. `session.agents` (default 1) reserves a full context per concurrent agent in the fit and raises `--max-num-seqs`.
- **Fair use on hpc.** `slurm.walltime = "3-00:00:00"` and `limits.max_walltime = "3-00:00:00"`; a longer walltime is refused unless the profile raises the cap.
- **Freeing the GPU.** The harness now runs as a child of code-on instead of `exec`. When it exits and no other code-on session uses the gateway, code-on stops the model (cancels the job) and the gateway (`session.stop_on_exit`, default true; false restores `exec`). Sessions register in `state/clients/`; if they vanish uncleanly the daemon stops everything after a 60 s grace. The watchdog's idle timeout (30 min) stays as the backstop.
- **Clean uninstall (2026-11-12).** `code-on uninstall [--target PROFILE|all] [--keep-config] [--keep-program] [--dry-run] [-y]` (`code_on/uninstall.py`). It shows a plan, then stops the model and gateway, cleans each target (`code-on-vllm*`, `.code-on-uv` in env_root/env_fallback, `run_dir`, the user's `code-on-*` SLURM jobs), then removes the client's config/state/data folders, credentials file and SSH sockets, and runs `uv tool uninstall code-on`. Targets go first because logging in needs the credentials; if a target fails, nothing local is removed. It removes exact names only. uv's cache, Python and binary moved into `.code-on-uv/` so code-on's files in a shared folder like `/ceph/python_envs/<user>` are unambiguous. `code-on engine remove [PROFILE]` removes only the engine env.
- **Existing vLLM via `engine.vllm` (2026-11-12).** Considered and rejected: making a uv tool (`~/.local/bin/vllm`) the fallback. It would share one vLLM between code-on and the user's own use, so upgrades would happen in place under code-on, and uninstall couldn't safely remove it. Kept code-on's own venv, and added: a profile can set `engine.vllm` to an installed vLLM (setup offers one it finds on this machine; `--defaults` never adopts one), `engine install` then only checks the path exists, `doctor` shows it, and the watchdog expands `~/`. Uninstall never touches it.
- **Tests never touch the real home (2026-11-12).** The CLI under test gets a private `HOME`; SSH-test profiles set `env_fallback` explicitly (the test sshd logs in as the user); a session fixture fails the run if `~/python_envs`, `~/.local/bin`, `~/.local/share/uv/tools` or `~/.code-on` changed.
- Machine details removed from the docs and tests (rule 11).

Added 2026-11-12 (third pass, after the first real workstation session):
- **Why a start sat on "loading".** A 27B start took about 3 minutes, and nothing was stuck: weights 11 s, torch.compile 18 s, then about 90 s of FlashInfer compiling its kernels at startup ("precompiled kernels are missing"), then graph capture. The status only said "loading".
- **Precompiled kernels.** `engine install` now runs the env's own `vllm download-kernels` after building (into the new dated folder, before the import check and the link move), and on an existing env that lacks them (in place, then re-checked). It installs `flashinfer-cubin` and, when torch's CUDA is ≥ 12.9, `flashinfer-jit-cache`, pinned to the env's FlashInfer version. `envbuild.KCHECK` mirrors vLLM's own check, reading metadata only. code-on's uv goes first on PATH, so the wheels use `.code-on-uv`'s cache. It's best effort (a failure prints a note, the install still succeeds), `--no-kernels` skips it, and `doctor` shows a `kernels` row. A vLLM set through `engine.vllm` is never changed; code-on prints the command for the user instead. Without cubin and without nvcc/ninja on a node, vLLM switches FlashInfer off altogether, which matters on compute nodes.
- **Loading stages.** The watchdog reads the end of the engine log while loading and writes `detail` (`watchdog.stage_from_log`): loading weights n/m, compiling, warming up, compiling FlashInfer kernels, capturing CUDA graphs n/m, KV cache, API server. The spinner and `code-on status` show it.
- **Measured on the workstation with Qwen3-0.6B** (private HOME, so every cache started cold): first start 103 s, of which graph capture took 66 s (Triton/inductor kernels into HOME's caches), with no FlashInfer JIT; second start 21 s.
- `fit.plan` now says when the model's own context window is below `min_context`, instead of a misleading memory message.
- Possible next step: on hpc, point vLLM/Triton/FlashInfer caches (`VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, FlashInfer's cache) at a code-on folder in env_root, so they persist on the fast partition rather than the home quota. That would be a new code-on-created name, so the uninstall plan, its tests and README need updating with it.

Added 2026-11-12 (fourth pass, first real HPC job):
- **First `engine install hpc`.** The install job sat pending with `ReqNodeNotAvail, UnavailableNodes:enc1-node[1-13]`: every node of the `cpu` partition was unavailable (drained or reserved). Not a code-on fault; the user chose to wait rather than add a gateway or other-partition option. Possible later options, only if asked: `slurm.cpu_partition` for install/pull jobs, or an opt-in `--on-gateway` install on `hpc-gw2`.
- **Following SLURM jobs (`code_on/slurmjobs.py`).** `engine install` and `pull` on SLURM now print a line whenever the job's state or pending reason changes (SLURM's reason in plain words, plus the raw reason and its start estimate), when it starts (node, time queued), and the job's log lines as they appear (uv's per-package lines and progress-bar redraws are filtered out). Ctrl-C says how to check and cancel. Session status (`code-on status`, the start spinner) uses the same explanation for a queued GPU job. One `squeue` and one `tail` per poll, over the existing connection. README has a new "Checking SLURM jobs" section with the basic commands.
- **CPU partition fallback (user asked, after the wait went on).** New setting `slurm.cpu_partitions` (default and hpc profile: `["cpu", "cpu_backfill"]`). Install and pull jobs are submitted with `--partition=` set to those of them that `sinfo -h -o %P` lists (all of them if sinfo says nothing), so SLURM starts the job in whichever can run it first. `cpu_backfill` spans the GPU nodes. Not yet known: whether SWC preempts `cpu_backfill` jobs; a preempted install leaves a half-built dated folder that never becomes current.
- **Kernels on a CPU node (first real install).** The env built and passed its check (vLLM 0.33, torch cu130), but the kernel step failed: `vllm download-kernels` builds every vllm subcommand, and `serve` fails with "Failed to infer device type" on a node without a GPU. The install now runs FlashInfer's own installer (`python -m flashinfer download-kernels`, or `install-cubin-wheel` below CUDA 12.9; `envbuild.KWHICH` decides from torch's version.py), which is what `vllm download-kernels` runs, and falls back to the vllm command only for a FlashInfer without those commands. Running `code-on engine install hpc` again adds the kernels to the existing env (one CPU job). Still to check: the compute nodes' NVIDIA driver supports CUDA 13.0 (torch cu130), else the engine won't start.
- **Claude Code `/model` shows model names.** It used to show "code-on" (the alias in every model variable). Now `ANTHROPIC_MODEL`/`ANTHROPIC_DEFAULT_MODEL` are the running model's id, and a `modelPicker` (via `--settings`, Claude Code 2.1.3xx) lists the models that fit, by name, with context, hiding the Claude lineup. Gateway model discovery (`CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY`) was looked at and rejected: it keeps only ids containing "claude" or "anthropic". Checked with a real claude in a scratch home: no "code-on" in the picker, and no "model isn't recognized" warning once the context limit is set. opencode's alias entry is now labelled "current model".
- The "no models found" error now suggests `code-on pull <profile> <org/name>` when the model folder is set but empty.

Added 2026-11-12 (fifth pass, fair-use limits from `sinfo`):
- **Plain-words "doesn't fit".** `models.why_no_gpu` names the reason: fits only in `gpu_lowp` (set `slurm.lowp`), needs more GPUs than `limits.max_gpus`, too many agents, FP4 weights, or too big for the cluster.
- **Agent cap.** `limits.max_agents` (default 4); `session.agents` above it is a profile error.
- **FP4 needs Blackwell.** `fit.min_compute_cap` returns 10.0 for NVFP4 (ModelOpt `quant_algo`, compressed-tensors `format`); MXFP4, FP8, AWQ and GPTQ run on Ampere. `scan.slim` keeps `quant_algo` and `format`.
- **Pull on SLURM can't skip the check.** `--force` and `--no-check` are refused for slurm profiles.
- Gemma 4 has its own catalog entry (`gemma4` tool and reasoning parsers).
- Unknown: whether the SWC A100s are 40 or 80 GB (the hpc profile says 40). If 80, gpt-oss-120b would fit on a non-preemptible card; the user can check with `nvidia-smi` in a short `a100` job.

Added 2026-11-12 (sixth pass, up to 2 GPUs, at the user's request):
- **Tensor parallel, 2 GPUs by default, 4 at most.** `limits.max_gpus = 2` (hard ceiling `config.HARD_MAX_GPUS = 4`, which a profile can't exceed; 4 is for a user who really needs it). The picker tries (GPU type, count) with count 1, 2, 4, limited by `max_gpus`, the type's `max_per_node` (all of a job's GPUs on one node) and `fit.tp_ok` (attention heads divide evenly), ordered by fewest GPUs, then tier, then VRAM. `fit.plan(gpus=, shards=)` sizes per GPU: weights/n, KV/`kv_shards` (KV heads are copied when there are fewer than GPUs), plus `NCCL_BYTES` (0.75 GiB) per GPU. vLLM gets `--tensor-parallel-size n`; sbatch asks for `gpu:<type>:n`, `slurm.cpus × n` CPUs and `max(slurm.mem_gb × n, weights + 16 GB)` memory, capped by `limits.max_cpus` (32) and `limits.max_mem_gb` (256). The watchdog sizes on the least free of its n GPUs and fails clearly if it sees fewer. An in-place switch keeps the job's GPU count, and resubmits if the new model needs a different count or can't split over it.
- **Size cap.** `limits.max_weights_gb = 130` (hard ceiling 160) refuses bigger models on SLURM before any GPU choice: Kimi, GLM-5, DeepSeek, MiniMax, Qwen3-Coder-480B, BF16 Qwen3-Coder-Next.
- **`max_per_node`** on each shipped hpc GPU type (from `sinfo`). Older hpc profiles without it get it from the shipped profile by gres (`config.shipped_gpu_types`); unknown types default to 1.
- **Hybrid attention.** `fit.kv_bytes_per_token` reads `full_attention_interval` (Qwen3-Next / Qwen3-Coder-Next: one attention layer in 4) when there's no `layer_types`.
- **Where the discussed models land** (estimates from the fit maths, not yet measured):

  | Model | Defaults | `lowp = true` | `max_gpus = 4` |
  |---|---|---|---|
  | gpt-oss-20b | 1 A4500 / RTX 4000 Ada, 64k | same | same |
  | Gemma-4-31B-it BF16 | 2× L40S, 64k | 1 H100, ~41k | 2× L40S |
  | Gemma-4-31B-it FP8 | 1 L40S, ~47k | same | same |
  | gpt-oss-120b | 2× L40S, 64k | 1 H100, 64k | 2× L40S |
  | Qwen3-Coder-Next FP8 | refused (needs lowp or 4 GPUs) | 1 H200, 64k | 4× L40S |
  | Qwen3-Coder-Next AWQ 4-bit | 2× L40S, 64k | 1 H100 | 2× L40S |
- README "GPUs and fair use" has the recommended-model table; the tests cover each row above with config.json-like fixtures.

Added 2026-11-11: README "Install" now spells out client side (code-on, harness, ssh) vs server side (`engine install` from the client; uv from PATH, `target.uv_module`, or download). `engine install` tries the `uv` module first (tests cover it with a fake `module`).

Next, in order:
0. Remind the user: check whether the SWC A100s are 40 or 80 GB (they run `srun -p a100 --gres=gpu:a100:1 -t 2 nvidia-smi --query-gpu=memory.total --format=csv` on `hpc-gw2` themselves), and update the hpc profile's a100 `vram_gb` if 80 (then gpt-oss-120b fits on one non-preemptible A100). Multi-GPU (up to 2, 4 at most) is built; its first real run is part of §9.1.
1. The user runs `code-on setup`, then `code-on doctor hpc` (one login, 2 password prompts). This is the Phase 1 done check. Ask before any HPC command (rule 9).
2. `code-on engine install hpc` was submitted 2026-11-12 and was pending on an unavailable `cpu` partition; check it finished (running `code-on engine install hpc` again is instant if so; it now also shows the job's queue reason and phases). Then a first `code-on hpc claude` with a small model (one GPU job, ≤ 30 min, §9). Check the engine's CUDA version (printed by the install check) against the compute nodes' driver.
2b. `code-on pull hpc <small model>` (one CPU job). Not yet known: whether SWC compute nodes reach huggingface.co and flashinfer.ai (the install job needs PyPI too); if not, pull and the kernel step need to run on `hpc-gw2` instead. Ask before running.
3. The user tries the TUI switching flows by hand (`/model`, `/switch`, opencode's model list).
4. Remaining §8 discovery items, then Phase 5 items above.
5. After a first small-model session works: the model performance and resource runs in §9.1, one model at a time, each with the user's go-ahead.

### Workstation facts

Deliberately not recorded (standing rule 11). Generic lessons from the first local checks:
- The model scanner must read the HF cache layout (`hub/models--org--name/snapshots/<hash>/`) as well as plain folders.
- A system ollama service can keep its models somewhere other than the shell's `OLLAMA_MODELS`, so code-on must ask the ollama server what it has rather than trust that variable.
- A `vllm` already on PATH may be a wrapper with its own tuning variables. code-on's own env (`engine install`) avoids depending on it.
- Tests that need real models or a GPU read their paths from environment variables (`CODE_ON_TEST_MODELS`), never from the repo.

### Known HPC facts (SWC, from `sinfo`)
- Access chain, confirmed by the user: `ssh username@ssh.swc.ucl.ac.uk` (or `-l username`), then `ssh hpc-gw2` from inside, with a password prompt at each step. **ProxyJump works** (user test, 2026-11-11). Earlier notes said it wasn't allowed; that was wrong.
- Login uses the plain username. No form of the domain was needed at either step.
- Access tests, 2026-10-30: the bastion runs commands non-interactively and has `nc`, `ncat`, `socat` and `python3`. `ProxyCommand` with `nc` reaches `hpc-gw2`, with two password prompts. `-L` at the bastion works. The nested `ssh -tt` test wasn't reported and isn't needed unless `proxycommand` falls through.
- `hpc-gw2` has `sbatch`, `squeue` and `nc`. `uv` isn't on the PATH, but there's a module: `module avail uv` lists `uv/0.7.13-GCCcore-14.2.0` and `uv/0.12.11-GCCcore-14.2.0` (default), from `/ceph/apps/easybuild/software-stack/haswell/modules/all` (user, 2026-11-11). The `hpc` profile sets `target.uv_module = "uv"`; download into `env_root` stays the fallback. Not yet known: whether `module` works inside a batch job on a compute node.
- Partitions: `cpu*` (default), `a100` (gpu-sr670-[20-23]), `gpu` (gpu-350-*, gpu-380-*, gpu-sr670-*, gpu-sr675-31), `gpu_lowp` (gpu-sr675-[31-35], gpu-xd670-30), `cpu_backfill` (spans the GPU nodes).
- Time limit: 10 days on all partitions. The GPU partitions are mostly mixed or allocated, so expect queue waits.
- Python envs live under `/ceph/python_envs/USERNAME/`.
- Still unknown (Phase 0): see §8.

GPU nodes, from `sinfo -o "%P %N %G %m %c"`, memory in MB:

| GPU type (GRES) | Nodes | GPUs per node | RAM | CPUs | Partitions |
|---|---|---|---|---|---|
| `quadro_rtx_5000` | gpu-380-[15-18] | 2 | 220000+ | 64 | `gpu` |
| `p5000` | gpu-380-10 | 2 | 180000 | 40 | `gpu` |
| `p5000` + `nvidia_geforce_rtx_2080` | gpu-380-12 | 1 + 1 | 760000 | 40 | `gpu` |
| `p5000` + `nvidia_geforce_rtx_2080` | gpu-380-14 | 1 + 1 | 380000 | 24 | `gpu` |
| `nvidia_rtx_4000_ada_generation` | gpu-380-11 | 1 | 180000 | 24 | `gpu` |
| `a4500` | gpu-350-[01-05] | 3 | 190000+ | 32+ | `gpu` |
| `a4500` | gpu-380-13 | 2 | 600000 | 40 | `gpu` |
| `a100` | gpu-sr670-[20-23] | 4 | 510000 | 128 | `a100`, `gpu` |
| `l40s` | gpu-sr675-31 | 8 | 760000 | 256 | `gpu`, `gpu_lowp` |
| `l40s` | gpu-sr675-[32,33] | 7 on 32, 8 on 33 | 760000 | 256 | `gpu_lowp` |
| `h100` | gpu-sr675-34 | 4 | 1520000 | 256 | `gpu_lowp` |
| `h100` | gpu-xd670-30 | 8 | 1020000 | 192 | `gpu_lowp` |
| `h200` | gpu-sr675-35 | 8 | 1520000 | 288 | `gpu_lowp` |

- One engine env covers all of these GPU types (2026-11-12). The fit-checker should read VRAM from `nvidia-smi` on the allocated node.

---

## 1. Core idea

code-on has two independent roles, and any machine can take either:

- **Client:** where the harness, your code and the code-on gateway run.
- **Target:** where the model runs, described by a profile.

| Client | Target | Transport |
|---|---|---|
| Workstation | HPC | Chained SSH: bastion, then hpc-gw2, then compute node (§3.1) |
| Mac / laptop | HPC | same chain |
| Mac / laptop | Workstation | SSH to the IP from setup |
| Workstation | Workstation | none, `local` transport |
| Any | Any other profile | SSH, optionally with jumps and SLURM |

```
 Client (Mac, laptop, workstation)                 Target
┌───────────────────────────────────┐            ┌──────────────────────────────┐
│ claude / opencode / ollama        │            │ HPC compute node (via SLURM) │
│            │                      │            │   or workstation             │
│            ▼                      │   SSH      │   or any other profile       │
│  code-on gateway  127.0.0.1:4000  │══tunnel═══▶│   vLLM / llama.cpp / ollama  │
│  (stable endpoint, model routing, │  (jumps    │   + small watchdog script    │
│   switching, API adapter)         │  from      │   engine in the profile's    │
│                                   │  profile)  │   uv env                     │
└───────────────────────────────────┘            └──────────────────────────────┘
```

**Guiding rule: the harness runs where the code is, and only inference runs remotely.** File edits, git, shell and editor stay on the client, and only tokens cross the wire.

Target UX:

```
code-on setup                     # first run; re-run any time to change a default
code-on claude                    # default profile (hpc), pick a model at start
code-on workstation opencode      # another profile
code-on hpc opencode -m gpt-oss-120b # skip the picker
code-on switch <model>            # change model during a session
code-on profile list|add|edit|remove|use
code-on status | down | logs | models | pull | doctor | env | auth | bench | attach
```

## 2. Setup and profiles

### 2.1 `code-on setup`
An interactive wizard that shows every default and lets the user change it. `code-on setup --profile <name>` edits one profile, and `--credentials <file>` pre-fills from a credential file. Profiles are plain TOML, so they can also be edited by hand.

Files:

```
~/.config/code-on/
  config.toml            # default_profile, gateway port, default_auth, credentials_file
  profiles/hpc.toml
  profiles/workstation.toml
  profiles/<anything>.toml
  # credentials.toml lives in ~/.local/share/code-on/ (optional, 0600; moved 2026-11-11 so the config folder holds no secrets)
```

### 2.2 Profiles
Two ship by default: `hpc` (the default) and `workstation`. Users can add as many as they like. `type` is `slurm`, `ssh` or `local`, and a `workstation` profile whose host is the current machine uses `local` automatically.

```toml
# profiles/hpc.toml
type = "slurm"

[access]
jump_hosts = ["ssh.swc.ucl.ac.uk"]
host = "hpc-gw2"
chain = "proxyjump"                    # auto | proxyjump | proxycommand | forward | relay | direct (§3.1)
username = ""                          # asked during setup, stored only locally
domain = "ad.swc.ucl.ac.uk"            # kept as a setting, unused for SSH unless login_format has it
login_format = "{username}"            # confirmed by the user
auth = "prompt"                        # prompt | credentials | key (key login isn't available at SWC)
account = "swc"                        # credentials.toml entry; the bastion uses the same

[paths]
env_root = "/ceph/python_envs/{username}"   # fast partition; used if the folder exists
env_fallback = "~/python_envs"         # otherwise
model_dir = "/ceph/harris/ai/models"   # default, changeable in setup

[session]
idle_timeout_min = 30
stop_on_exit = true
agents = 1

[slurm]
partition = "auto"                     # lowest GPU tier that fits
walltime = "3-00:00:00"

[limits]                               # hard caps enforced before anything starts
max_gpus = 1
max_cpus = 8
max_mem_gb = 64
max_walltime = "3-00:00:00"            # fair use; raise only explicitly
```

```toml
# profiles/workstation.toml
type = "ssh"

[access]
host = ""                              # IP asked during setup
username = ""
auth = "prompt"
account = "workstation"
jump_hosts = []                        # gateway for off-site use, e.g. the SWC bastion
jump_username = ""                     # your SWC username, if it differs
jump_account = "swc"
route = "auto"                         # direct when the host answers (ethernet, VPN), else via jump_hosts

[paths]
env_root = "~/python_envs"
model_dir = ""

[limits]
max_gpu_mem_fraction = 0.92
```

Value precedence: command-line flag > environment variable > credential file > profile > built-in default.

### 2.3 Authentication
Three modes per profile:

- **`prompt`:** `ssh` asks on the terminal. The username and domain come from the profile.
- **`credentials`:** a TOML file holds passwords in sections named after *accounts* (`[swc]`, `[workstation]`); profiles say which account each hop uses (`account`, `jump_account`). The password can instead come from a `password_command` (macOS Keychain, `pass`, and so on), which keeps it out of plain text.
- **`key`:** ordinary SSH keys. This wasn't requested but costs nothing, because system `ssh` already supports it. It's useful for the workstation and other hosts. SWC didn't allow key setup, so the `hpc` profile doesn't offer it.

```toml
# ~/.local/share/code-on/credentials.toml, 0600 (or config.toml `credentials_file`, or CODE_ON_CREDENTIALS)
[swc]                                  # bastion and hpc-gw2
password_command = "..."               # or password = "..."

[workstation]
password_command = "..."
```

Mechanics:
- OpenSSH can't read a password from a file, so `credentials` mode uses `SSH_ASKPASS` with `SSH_ASKPASS_REQUIRE=force` (OpenSSH 8.4+, confirmed here at 10.2). A small `code-on _askpass` helper answers password prompts. The password never appears on a command line or in an environment variable.
- The helper answers only password prompts it can map to one account (from the host in the prompt, or the only account in the chain). Unmatched password prompts stop the login with a message; other prompts, such as host keys or one-time codes, go to the user.
- code-on refuses a credential file with permissions looser than 0600.
- `setup` asks a default login method (`default_auth` in config.toml) that new profiles get (`hpc` never gets `key`). Choosing `credentials` makes setup create the file and ask for a `password_command`, a stored password, or later (2026-11-11).
- Before the first login, every account in the chain must have a password, or code-on names the missing entry and makes no login attempt (2026-11-12).
- The bastion and `hpc-gw2` each ask for a password. With the `proxyjump` and `proxycommand` chains, both prompts appear on the client, so `prompt` mode shows two prompts and `credentials` mode answers both locally.
- With the `forward` and `relay` chains, the second prompt appears inside the bastion session, where the local askpass helper can't see it. `credentials` mode then has to watch that session's terminal and type the password into it. This is more fragile, so `proxyjump` (then `proxycommand`) is preferred.

### 2.4 Re-authentication
A background gateway has no terminal, and the harness owns the foreground one. If the SSH master dies in `prompt` mode (laptop sleep, network change, `ControlPersist` expiry), the gateway can't re-prompt on its own. So:
- `credentials` and `key` modes reconnect silently.
- `prompt` mode holds requests, sends a desktop notification where available, and returns a clear error to the harness if the hold times out. The user runs `code-on auth` in a second terminal and the held request continues.

## 3. Components

### 3.1 Transport: plain OpenSSH
- Shell out to the system `ssh` (not paramiko), which keeps ProxyJump, keys and prompts working.
- **ProxyJump (`-J`) works at SWC** (user test, 2026-11-11: `Authenticated to hpc-gw2 (via proxy) using "keyboard-interactive"`). It's the `hpc` default (decided 2026-11-11). `proxycommand` and `forward` also work at the bastion in the user's tests. `chain = "auto"` tries these in order and remembers the first that works:

  | Chain | How it works | Needs | Trade-off |
  |---|---|---|---|
  | `proxyjump` | `ssh -J bastion hpc-gw2`, a single SSH session from client to `hpc-gw2` through the bastion's built-in forwarding, then normal `-L` from there | TCP forwarding allowed at the bastion | Best: standard OpenSSH, nothing runs on the bastion, and both passwords go through the local helper |
  | `proxycommand` | `ProxyCommand="ssh bastion nc %h %p"`, a single SSH session from client to `hpc-gw2`, then normal `-L` from there | A command like `nc` or `ncat` runnable on the bastion | Fallback: behaves like ProxyJump, but runs an `nc` relay on the bastion |
  | `forward` | `ssh -L` at the bastion, inner `ssh -L` to `hpc-gw2` | TCP forwarding allowed at the bastion | Second password arrives inside the session |
  | `relay` | A long-lived `ssh -tt bastion ssh hpc-gw2` running a small Python relay on `hpc-gw2`, carrying HTTP streams over its stdin/stdout | Commands can run through the nested session | Always possible if a nested login works, but custom code and the slowest |
  | `direct` | Plain `ssh host` | Host reachable directly | For the workstation and simple servers |

- **Route (2026-11-12):** `access.route` decides whether the jump hosts are used at all. `jump` always, `direct` never, `auto` only when a plain TCP connect to the host's SSH port fails (no login, so no password prompt). Decided once per connection.
- **Login limits at SWC:** the `hpc` profile sets `chain = "proxyjump"` rather than `auto`, so setup makes no extra login attempts. After a failed password, code-on stops and asks the user instead of retrying. Automatic reconnects use long backoff and a small attempt limit.
- One `ControlMaster`/`ControlPersist` connection per profile, so login happens once per session rather than on every command. The inner hop to `hpc-gw2` also reuses a connection in the `forward` and `relay` chains, so later commands don't prompt again.
- Port forward with `-N -L 127.0.0.1:<rand>:<backend_host>:<port>`. Supervise it and reconnect with backoff.
- Only the transport layer knows which chain is in use. Everything above it sees "run a command" and "open a port".
- `local` transport skips SSH entirely.

### 3.2 Remote environments (uv)
- The engine is one uv env, `code-on-vllm`, for every GPU type (the PyPI wheels cover all current architectures). It's a link to a dated build folder; a new install is checked with `import vllm` before the link moves, and running engines keep their folder (2026-11-12, replacing per-architecture envs).
- Location: `env_root` if the folder exists (code-on doesn't create it), else `env_fallback` (`~/python_envs`). Sessions look in the same order, and an existing working env means `engine install` does nothing.
- `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` and a downloaded uv go in `<chosen folder>/.code-on-uv/`, so on hpc nothing lands in the home quota unless the fallback is used, and uninstall knows exactly what's code-on's.
- On SLURM targets, env builds run as a short CPU job, not on `hpc-gw2`.
- uv source, in order: PATH, then `target.uv_module` (`module load`, sourcing the usual Lmod init files when `module` isn't defined in a batch shell), then a download into `<chosen folder>/.code-on-uv/bin`.
- code-on is installed only on the client. The target gets the engine env and the three shipped files in `run_dir`, nothing else (README "Install").
- Envs are per user; sharing one install between users was tried and dropped (2026-11-12). vLLM's runtime caches (`~/.cache/vllm`, triton) still go to the user's home; moving them under `env_root` for small home quotas is a possible follow-up.
- code-on itself on the workstation lives in `~/python_envs/code-on` (`UV_PROJECT_ENVIRONMENT`), not in a `.venv` in the repo.

### 3.3 Models
**There's no default model per harness.** A model is chosen for each session and can change during it.

- The source of truth is what's actually available on the target: the profile's `model_dir` (HF folders, HF cache layout and GGUFs), any extra paths in `extra_model_dirs` (e.g. an HF cache folder), and whatever the ollama server reports. `code-on models` lists it. Existing models are used in place, never copied or moved.
- `code-on pull [PROFILE] <org/name>` downloads into the first model folder (built 2026-11-12, `code_on/pull.py`). It checks first, from the client: the Hub file list plus `config.json` give the safetensors size and the fit, so a model that can't fit is refused before any download (`--force`, `--no-check`). On the target it uses the engine env's `hf` with an explicit file list (safetensors, config, tokenizer, templates; no duplicate .bin/.pth/GGUF/ONNX). The layout follows the folder: HF cache (`--cache-dir`) if the folder is one, else `<model_dir>/<org>/<name>` (`--local-dir`). `HF_HOME` isn't changed, so the user's own `hf auth login` on the target works for gated models. Xet's chunk cache goes in a temporary folder in `run_dir`. It runs with `nohup` on local/ssh and as a `code-on-pull` CPU job (4 h) on SLURM, and the CLI follows `du` on the destination.
- `catalog/models.toml` is optional metadata only: tool-call parser, reasoning parser, VRAM, KV cost. For models it doesn't know, code-on reads `config.json`, then asks the user and saves the answer.
- **Fit-checker:** combines the metadata with the GPU's free memory, read live from `nvidia-smi` rather than a fixed allowance, and with the profile's `[limits]`. It reserves a full context for each of `session.agents` concurrent agents, picks a max context and refuses what won't fit. On SLURM it requests the lowest `tier` GPU type that fits, then the smallest VRAM, so A100/H100 are used only when needed.

**At session start:** with no `-m`, a picker lists the target's models with size, fit, max context and harness suitability, with the last-used model first. Without a terminal and without `-m`, code-on exits with the list.

**During a session,** the harness talks to a stable model alias at the gateway, so the backend can change underneath it:
- `code-on switch <model>` from any terminal works for every harness.
- In-harness switching is preferred where possible: opencode gets all models in its generated config, Claude Code gets a generated `/switch` slash command that calls `code-on switch` plus `/model <name>` if the gateway can route it. Phase 0 checks each one.

What a switch does:
- **Same GPU allocation, model fits:** the watchdog stops the engine and starts the new one inside the running job, so there's no requeue.
- **Needs a different GPU type (SLURM):** submit a new job and keep the old one serving until the new one is ready, then cancel the old one.
- **Workstation:** stop, then start. One GPU can't hold both.
- The gateway holds requests during the change and sends keep-alives.

Known costs of a switch, which `code-on switch` states as it runs:
- The prefix cache is lost, so the next turn reprocesses the whole conversation.
- The new model's context may be smaller than the conversation. The gateway checks this and tells the user to compact, instead of failing obscurely.
- Provider-specific fields such as thinking signatures are stripped.
- On an out-of-band switch, the harness's own idea of the context limit is stale.

### 3.4 Remote launcher
A small bash script plus Python watchdog, copied to `~/.code-on/` on the target.

- **`ssh` target:** `systemd-run --user --unit=code-on-<model>` for journald logs, a clean stop, and survival across SSH disconnects.
- **`local` target:** the same, without SSH.
- **`slurm` target:**
  - Render an `sbatch` template: partition, `--gres=gpu:<type>:N`, CPUs, memory, `--time`, and a job-name prefix for discovery.
  - The job picks a free port, starts the engine, and writes `~/.code-on/jobs/<jobid>.json` (node, port, API key hash, model, state).
  - The client polls `squeue` and that file, then tunnels to `node:port`.
  - **Idle reaper:** the watchdog runs `scancel` on itself after `idle_timeout_min` without requests. Don't hold scarce A100s idle.
  - **End of session:** when the last code-on harness session on the gateway exits, code-on cancels the job (`session.stop_on_exit`). Vanished sessions are noticed by the daemon within about a minute.
  - Partition comes from the fit-checker. The opt-in `--lowp` flag uses the preemptible `gpu_lowp`.
  - Walltime 3 days by default and capped by `limits.max_walltime` (3 days) for fair use, instead of the 10-day partition limit. Transparent resubmission at walltime is still to do.

### 3.5 Engines (pluggable)

| Engine | Use for | Notes |
|---|---|---|
| **vLLM** (default) | Throughput, automatic prefix caching, mature tool-call parsers (`--enable-auto-tool-choice --tool-call-parser ...`). Serves `/v1/chat/completions`, `/v1/responses`, and in recent versions Anthropic `/v1/messages` | Blackwell (sm_120) needs CUDA 12.8+ builds. On A100 use AWQ/GPTQ or Marlin-backed FP8. Keep `--max-num-seqs` low for a single user. |
| **llama.cpp** | GGUF quants, models slightly larger than VRAM | `--jinja` for tool calls, `--cache-reuse`, large `-c` |
| **ollama** | When you want the ollama workflow or its existing models | Tunnel to `:11434`, set `OLLAMA_HOST`, and point `OLLAMA_MODELS` at `model_dir` when it's set |

Each engine adapter does three things: render the launch command, provide a health check, and declare which API dialects it serves natively.

### 3.6 Local gateway
A small async proxy at `127.0.0.1:4000`, started on demand and controlled over a unix socket. Model switching depends on it, so a minimal version now arrives in the first working session (Phase 2) rather than later.

1. **Stable endpoint.** The backend moves (new job, node, port or model), but harness configs never change.
2. **Model routing and switching** (§3.3).
3. **Hold during warm-up.** Requests that arrive while a job is queued or loading are held with a clear status. Retry across tunnel reconnects and HPC requeues.
4. **Dialect adapter.** Pass through when the backend speaks the dialect natively, otherwise translate. Phase 0 decides how much is needed. LiteLLM is the fallback translator.
5. **Reasoning history fix** (found 2026-11-11, see `docs/compat-matrix.md`): vLLM 0.28's streaming reasoning parser sends `<think>…</think>` as content once the history contains earlier reasoning. On `/v1/chat/completions`, strip `reasoning`/`reasoning_content` (and any leading `<think>` block in `content`) from assistant messages before forwarding. Turn it on per engine and model family (Qwen3-style reasoning models on vLLM). Prototype: `tests/phase0/oc_shim.py` in `strip` mode (opencode 3/3 with it).
6. **Claude Code compatibility:** map `claude-*` names to the served model, answer `/v1/messages/count_tokens`, strip or adjust `cache_control`, `thinking` budgets, beta headers and server-side tools, and clamp `max_tokens` to the remaining context.
7. **Auth.** Inject the per-session backend API key so it never lives in harness configs.
8. **Leases and telemetry.** Heartbeat the watchdog during active requests. Log TTFT, tokens/s and prefix-cache hit rate for `status` and `bench`.

### 3.7 Harness adapters: generate config, then `exec`
Adapters write into code-on-owned locations and never edit your own configs (standing rule 10): settings reach the harness only through the environment and arguments of the process code-on starts, so the plain `claude` and `opencode` commands are unaffected. Because opencode also merges `~/.opencode/` and parent-folder `opencode.json` files, the opencode adapter reads those files to merge them deliberately or isolates from them, but never writes to them.

- **Claude Code:** `ANTHROPIC_BASE_URL=http://127.0.0.1:4000`, `ANTHROPIC_AUTH_TOKEN=<local token>`, model env vars pointing at the session alias, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, raised `API_TIMEOUT_MS`, and a separate `CLAUDE_CONFIG_DIR` holding the generated `/switch` command.
- **opencode:** generate a JSON config, point `OPENCODE_CONFIG` at it, use an `@ai-sdk/openai-compatible` provider, and list every available model with real `limit.context`/`limit.output` and `tool_call: true`. Found 2026-11-11: opencode also merges `~/.opencode/` and any `opencode.json` in parent folders of the work dir, and a project file overrides `OPENCODE_CONFIG`. The adapter must either merge deliberately (keep the user's own settings, override only the provider and model) or isolate with a private config home, and `doctor` should warn when a project `opencode.json` overrides the provider. Headless `opencode run` needs `</dev/null`, or it can wait on stdin. Set `small_model` so title generation doesn't load another model.
- **Codex: not supported** (decided 2026-11-11). Codex 0.166 offers file edits only as a Responses `custom` tool, which vLLM drops. Even with a translating shim, a 4B model couldn't write its patch format (0/7 runs). See `docs/compat-matrix.md`. Users can still point Codex at `code-on env` by hand, unsupported.
- **ollama CLI:** `OLLAMA_HOST` points at the tunnel when the backend is ollama.
- **Generic:** `code-on env` prints `export` lines for aider, Zed, Continue, scripts and notebooks.

### 3.8 Remote-workspace mode (secondary)
For code or data that lives on the target (e.g. big datasets on `/ceph`). `code-on attach <profile> claude` SSHes in, opens or reattaches tmux, and runs the harness there against `localhost`.

## 4. Making it feel like Claude Code

- **Model quality matters most.** You need reliable multi-turn tool calling and at least 64k context. Claude Code's system prompt plus tool schemas is about 15–25k tokens on its own.
- **Prefix caching is required.** Agents resend the whole conversation every turn. Verify the hit rate in `bench`.
- **Single-user tuning:** low `max-num-seqs`, generous KV cache, `gpu-memory-utilization` from the fit-checker.
- **Cold-start UX:** live status line, `queued (Priority) → running on gpu-sr670-21 → loading 62% → ready`.
- Be honest about what won't work (Anthropic server-side web search, some extended-thinking behaviour). `code-on doctor` lists these.

## 5. Security

- A random API key per backend session, passed to the job through a 0600 file, never on the sbatch command line, which other users can see in `squeue`/`ps`.
- Compute nodes are shared:
  - Preferred: bind to `127.0.0.1` and tunnel via SSH to the node. This works if `pam_slurm_adopt` allows it.
  - Fallback: bind to `0.0.0.0`, require the API key, and tunnel to `node:port` through `hpc-gw2`.
- The gateway binds to loopback only and needs a local token.
- Credential files must be 0600 and are never copied to a target. Passwords never go in logs.
- Code and prompts only reach machines you control or your institution's machines. State this in the README.

## 6. Tool footprint at runtime

- The client side is one small Python process and SSH. It holds no GPU and little memory.
- `hpc-gw2` runs only `sbatch`, `squeue`, `scancel` and file polling at a modest interval. Heavy work goes in jobs.
- The idle reaper releases HPC GPUs, and on the workstation the engine stops after an idle timeout too.
- `[limits]` in each profile are hard caps checked before anything starts.

## 7. Language and layout

**Python 3.12 + uv:** typer for the CLI, httpx + Starlette/uvicorn for the gateway, asyncio for the tunnel supervisor.

```
code_on/
  cli.py  setup.py  config.py  profiles.py  credentials.py  askpass.py
  catalog/models.toml  fit.py  models.py
  targets/{base,local,ssh,slurm}.py
  engines/{base,vllm,llamacpp,ollama}.py
  envs.py  tunnel.py  daemon.py  switch.py
  gateway/{app,passthrough,translate,anthropic_compat}.py
  harness/{claude,opencode,ollama,generic}.py
  remote/{launch.sh, sbatch.tmpl, watchdog.py}
tests/  (fake backends, golden configs, e2e agent tasks)
docs/compat-matrix.md
```

## 8. Phased roadmap

**Phase 0: validation spikes (no product code, ~1–2 days).** Write the results to `docs/compat-matrix.md`.

*Access (run by the user, output shared with the username removed):*
- [x] Login form: plain username. Two password prompts, one per step.
- [x] ProxyJump: works (2026-11-11, one verbose test). The earlier "not allowed" was wrong.
- [x] Can a command run on the bastion non-interactively, and is `nc`, `ncat` or `socat` there? (`proxycommand` chain) Yes, all three.
- [x] `ProxyCommand` with `nc` reaches `hpc-gw2`. Two password prompts.
- [x] TCP forwarding allowed at the bastion. Yes.
- [x] TCP forwarding allowed at `hpc-gw2`. Yes, through the `proxycommand` route.
- [ ] Does `ssh -tt bastion ssh hpc-gw2 hostname` work? (`relay` chain, only needed as a fallback)
- [x] SSH key login: not available. Trying to set up keys got the user temporarily logged out. Don't test it again.
- [ ] Does `ControlMaster` work through `proxyjump`? Test in Phase 1, with as few logins as possible.
- [ ] Does `ssh.swc.ucl.ac.uk` resolve from the Mac off-site, or is VPN needed?

*HPC discovery (light commands on `hpc-gw2`, run by the user until code-on can connect):*
- [x] `sbatch` and `squeue` are on `hpc-gw2`. Not yet tried with a real job.
- [ ] Is `scancel` on `hpc-gw2`?
- [x] HPC model folder: `/ceph/harris/ai/models` is the default. Its contents are still unchecked.
- [x] `sinfo -o "%P %N %G %m %c"`: GPU types and counts per node (recorded above).
- [ ] `module avail cuda`, apptainer, `/ceph` quota, outbound internet from compute nodes (the engine install job needs PyPI and, without the module, astral.sh).
- [x] uv: `module load uv` on `hpc-gw2` (0.12.11 default). Whether it loads inside a compute-node batch job shows up in the first `engine install`.
- [ ] SSH into a node while holding a job there (`pam_slurm_adopt`), using one minimal CPU job.

*Workstation, small model, within §9 budgets (or the §10 exception):*
- [x] Serve small tool-capable models with an existing local vLLM install.
- [x] Point claude, opencode and codex at it directly. All three connect, all three dialects handle tool calls, and `hermes` works. Only opencode finished the task, because the models are too small for the others.
- [x] Prove Claude Code end to end on `Qwen/Qwen3-4B` (3/3, 2026-11-11). Codex was dropped from code-on the same day (see §3.7).
- [x] First harness comparison on `Qwen/Qwen3-4B` (§9), toy repo only: Claude Code 3/3, opencode 3/3 with the reasoning fix. A harder, multi-file task is still to do.
- [ ] Test each harness's in-session switching option (§3.3).
- [x] Gateway: passthrough for vLLM, plus the Claude Code compat fixes. No LiteLLM needed.

*Deferred until the user approves a larger run:* real tokens/s, TTFT at 30k context and prefix-cache effect with coding-grade models.

**Phase 1: setup, profiles, connection.** Config, `setup`, `profile`, credentials, askpass, chained SSH transport with `chain = "auto"`, `auth`, and basic `doctor`. Uses no GPU. Done when the user runs `code-on doctor hpc` and it reaches `hpc-gw2` from the workstation in both `prompt` and `credentials` modes.

**Phase 2: first working session on the workstation.** Remote env creation, vLLM engine, model scan and picker, fit-checker, minimal gateway, harness adapters. Done when `code-on workstation claude` works locally and from the Mac, with the model picked at start.

**Phase 3: switching and resilience.** `code-on switch`, in-harness switching, request holding during warm-up, Claude Code compatibility fixes, leases, metrics.

**Phase 4: HPC.** sbatch template, job state files, queue UX, partition selection, idle reaper, transparent resubmit, switching within a job, `pull`. `hpc` becomes the working default. Done when `code-on claude` on the workstation runs a model on an HPC GPU and can switch it.

**Phase 5: breadth.** llama.cpp and ollama engines, wider catalog, full `doctor`, `bench` including the repeatable harness comparison (§9), and a documented example of a non-SWC cluster profile.

**Phase 6: polish.** `attach`, several models at once (big one plus a small one for background calls), several clients sharing a backend, packaging and docs.

## 9. Testing and resource budgets

**Tests, mostly without a GPU:**
- **Unit tests:** config, profiles, precedence, credentials permissions, askpass prompt matching, fit-checker, sbatch rendering, harness config generation (golden files).
- **Gateway tests:** a fake backend streaming scripted Anthropic and OpenAI chat SSE, including drops mid-stream, a backend still warming up, and a model switch mid-session. This is the default for gateway and switching work.
- **SSH tests:** a local `sshd` or fake `ssh` shim, so login-chain logic can be tested without touching SWC.
- **No-footprint check:** snapshot the harnesses' config and state locations, and the project folder, before and after a code-on session (and `setup`, `switch`, `down`). Anything that changed outside code-on-owned folders fails the test (standing rule 10).
- **End-to-end agent check:** a toy repo with one failing test. Run `claude -p` and `opencode run` against a small model and pass when the test goes green. Run it occasionally, not on every change.

**Harness comparison:** run Claude Code and opencode on the same model to see how each performs, since a model that fails in one harness can succeed in another (`docs/compat-matrix.md`).
- **Keep it fair:** same model, engine settings, context limit and task, with a fresh repo copy for each run. Each harness is otherwise used normally, and any non-default setting is recorded.
- **Tasks:** a small fixed set in `tests/`, from the one-failing-test toy repo up to a multi-file change, each with a check that decides pass or fail.
- **Repeats:** at least 3 runs per task and harness, because models and harnesses aren't deterministic.
- **Measures:** pass rate, wall time, turns, input and output tokens, prefix-cache hit rate, tool-call errors, and whether the harness stopped on its own or hit a limit.
- **Output:** a table per model in `docs/compat-matrix.md`, plus which harness code-on should suggest for which model size. The picker (§3.3) uses this for its harness suitability column.
- **Scope:** Phase 0 is a first comparison on `Qwen/Qwen3-4B`. `code-on bench --harnesses` makes it repeatable in Phase 5. Runs on larger models need the user's go-ahead (§9 budgets).

**Budgets during development** (the bar is what a shared machine would barely notice; larger needs the user's go-ahead):

| Resource | Workstation | HPC |
|---|---|---|
| GPU | ≤ 10 GB VRAM (`--gpu-memory-utilization` set from the card's size) | 1 GPU, lowest suitable tier, not `a100` |
| CPU / RAM | ≤ 4 cores, ≤ 16 GB, `nice`d | ≤ 4 cores, ≤ 16 GB |
| Model weights | ≤ 6 GB per model, two at most | same, on `/ceph` |
| Duration | Stop the engine after each test | Walltime ≤ 30 min, `scancel` when done |
| Concurrency | One engine at a time | One job at a time, none left running |
| Login node | n/a | Light commands only, modest polling |

Also: at most 2 parallel agents, and test runs limited to a few workers.

### 9.1 Model performance and resource use (hpc)

Goal: measure the recommended models (README "Recommended models") on the GPUs the picker gives them, check the fit maths against what vLLM really uses, then tune defaults so each session takes no more of the cluster than it needs.

**Rules for these runs.** They exceed the §9 development budgets, so each model needs the user's explicit go-ahead first, like the Qwen3-4B exception in §10. Each one is an HPC command: ask first and explain (standing rule 9). One job at a time, walltime ≤ 1 h, `scancel` when done, and none left running. Check `sinfo -p gpu` first and prefer quiet hours. Download with `code-on pull hpc` beforehand (one CPU job per model).

**Order** (cheapest first; stop and review after each):
1. `openai/gpt-oss-20b`, 1 A4500: the baseline, and a check that MXFP4 runs on Ampere with code-on's env.
2. Gemma-4-31B-it in FP8, 1 L40S: the `gemma4` parsers, tool calls and reasoning (known vLLM template issues, see README sources).
3. `openai/gpt-oss-120b`, 2× L40S: the first tensor-parallel run (NCCL over PCIe, the watchdog's GPU count check, `--tensor-parallel-size 2`).
4. Gemma-4-31B-it in BF16, 2× L40S: compare with run 2 for speed and quality.
5. Qwen3-Coder-Next 4-bit AWQ, 2× L40S. FP8 on 1 H200 (`lowp`) only if the user wants the comparison and accepts preemption.

**What to measure each run:**
- **Queue and start:** time queued (and SLURM's reason), cold start and warm start, split by the watchdog's loading stages (weights, torch.compile, CUDA graphs).
- **Memory:** vLLM's "model weights took X GiB" and "KV cache: N tokens" from the engine log, plus peak `nvidia-smi memory.used` per GPU. Compare these with `fit.plan`'s weights, overhead, `NCCL_BYTES` and context.
- **Speed:** time to first token and decode tokens/s, at 1, 2 and 4 concurrent requests, with short (2k) and long (32k) prompts. Also prefix-cache hit rate and preemptions from vLLM's `/metrics`.
- **Host use:** `sacct -j <job> --format=JobID,Elapsed,AllocTRES,MaxRSS,TotalCPU`, comparing CPU time and peak RAM with what was asked for (`slurm.cpus` and `mem_gb` per GPU).
- **Idle share:** the fraction of the job's time with no requests during a real coding session. The watchdog already records last activity; add a per-minute busy/idle count to its state.
- **Agent quality:** the §9 harness tasks (3 runs each, Claude Code and opencode), pass rate and tool-call errors.

**Tooling to build first** (small, client side): `code-on bench [PROFILE] MODEL` (the Phase 5 item, narrowed). It starts or attaches a session, sends the fixed prompt set through the gateway at each concurrency, scrapes `/metrics`, and prints and saves one JSON row. The watchdog adds an optional `nvidia-smi` sample every 30 s to its log while a bench runs. Rows go to `docs/compat-matrix.md` (no machine details, rule 11; SWC GPU types are fine).

**What the numbers decide:**
- **fit maths:** correct `overhead_bytes` and `NCCL_BYTES` if the measured memory is off by more than about 1 GiB. A model that "fits" but fails to start is the costliest error.
- **CPUs and memory per GPU:** lower `slurm.cpus` and `mem_gb` if sacct shows most of them unused, so other users get them.
- **1 vs 2 GPUs:** if 2× L40S is much slower than 1 H100 for gpt-oss-120b, document the trade-off. Keep "fewest GPUs first" unless the user decides otherwise.
- **Card choice among equals:** prefer GPU types with more cards (A4500 over the single RTX 4000 Ada) if queue waits show it. That would mean adding a count field to the gpu types.
- **Context and agents:** if sessions rarely go past 32k, lower the default `max_context` so smaller allocations fit. Also check `--max-num-seqs` (agents × 2) against the preemption counts.
- **FP8 KV cache** (`--kv-cache-dtype fp8`) on L40S and H100: about half the KV memory. Adopt it per family only if the agent pass rate holds.
- **Idle timeout:** if multi-GPU jobs sit idle a lot, use a shorter idle timeout for them (e.g. 15 min when gpus > 1).
- **Preemption on `gpu_lowp`:** what the user sees when a job is preempted (job state, gateway message), and whether it should resubmit.
- Update the README's recommended-model table with measured numbers, and change defaults only with the user's agreement.

## 10. Needed from the user

Decided 2026-10-30: `model_dir` for `hpc` is `/ceph/harris/ai/models`, and small test models are downloaded for vLLM. The workstation's model folders live only in the user's local profile.

Approved 2026-10-30: a one-off exception to the §9 weights limit for `Qwen/Qwen3-4B` (8.04 GB, 2 GB over budget), run through vLLM. Models of 1.5–1.7B can't complete agent tasks in Claude Code or Codex. The other §9 limits still apply, and this doesn't approve any larger model.

Approved 2026-11-11: a one-off exception to the §9 VRAM limit for the `Qwen/Qwen3-4B` tests, `--gpu-memory-utilization 0.20` instead of 0.14. At 0.14 the bf16 weights leave room for only about 10k tokens of context, and the agent tests need 32k. The engine is still stopped after each test, and every other limit applies.

Should be settled before regular HPC use, but doesn't block workstation work:
2. **Does SWC policy allow this route?** Mostly settled 2026-11-11: ProxyJump works, so SSH forwarding through the bastion to `hpc-gw2` is enabled, not blocked. Still unconfirmed: whether SWC is happy with a long-lived `-L` tunnel from `hpc-gw2` to a model server on a compute node. Worth a short note to SWC IT before regular use, but it doesn't block work. Key setup caused a temporary logout, so still don't try keys.
   - Bastion check, 2026-11-11 (1 login, read-only): the banner reads "Ubuntu 24.04 LTS - Puppet controlled - Environment swc_ubuntu2404_generic", with no usage rules. Grepping the sshd config for forwarding settings printed nothing, so the config is either unreadable to users or sets no forwarding directives. Inconclusive, so still ask SWC IT.

Not blocking:
4. The workstation's address lives only in the user's local profile. Is it stable, and reachable from the laptop directly (institute network or VPN) or only through the gateway? `route = "auto"` handles both.
5. Whether SWC policy allows a stored password in a credential file. If not, `key` or `password_command` is the route.
6. Git repo setup when you want it. Parallel worktrees aren't possible until then.

### Access tests for the user to run

Run these in your own terminal, not through an agent. Each step asks for your password. Remove your username from anything you share. Start with `read U` and type your username, so it isn't in the commands themselves.

```bash
# 1. Can the bastion run commands, and what tools does it have?
ssh -l "$U" ssh.swc.ucl.ac.uk 'command -v nc ncat socat python3'

# 2. Only if test 1 shows nc: does the proxycommand route work?
ssh -l "$U" -o ProxyCommand="ssh -l $U ssh.swc.ucl.ac.uk nc %h %p" hpc-gw2 hostname

# 3. Does the bastion allow port forwarding?
# Terminal A (stay logged in):
ssh -L 18022:hpc-gw2:22 -l "$U" ssh.swc.ucl.ac.uk
# Terminal B (prints a host key if forwarding works):
ssh-keyscan -p 18022 127.0.0.1

# 4. Does a nested command work?
ssh -tt -l "$U" ssh.swc.ucl.ac.uk ssh hpc-gw2 hostname
```

Then, logged in on `hpc-gw2`:

```bash
command -v sbatch squeue uv nc
sinfo -o "%P %N %G %m %c"
```

How to read the results:

| Result | Route |
|---|---|
| Test 2 prints a hostname | `proxycommand` |
| Test 3 prints a host key | `forward` |
| Only test 4 works | `relay` |
| None work | Re-plan the transport before Phase 1 |

Result, 2026-10-30: tests 2 and 3 both passed, so `proxycommand` is the route, subject to the check below. Superseded 2026-11-11: ProxyJump also works and is now the default, with `proxycommand` as the fallback.

### Forwarding test at `hpc-gw2`

```bash
# Terminal A (stay logged in):
ssh -L 18023:127.0.0.1:22 -l "$U" -o ProxyCommand="ssh -l $U ssh.swc.ucl.ac.uk nc %h %p" hpc-gw2
# Terminal B (prints a host key if forwarding works):
ssh-keyscan -p 18023 127.0.0.1
```
