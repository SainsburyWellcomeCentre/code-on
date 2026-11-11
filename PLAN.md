# code-on — Implementation Plan

> Status: v1 built and tested locally (2026-11-11). Revision 5.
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

## Start here next session

Last updated 2026-11-11. **code-on v1 is built** (`code_on/`, README) and tested locally: 44 tests without a GPU (fake engine, fake SLURM, user-level `sshd`, real `claude`/`opencode` with a no-footprint check) plus an opt-in GPU test (`pytest -m gpu`, Qwen3-1.7B within §9 budgets). Results are in `docs/compat-matrix.md`. Nothing has touched the HPC.

What v1 covers: setup and profiles, credentials and askpass, SSH transport (`proxyjump`, `proxycommand`, `direct`) with one ControlMaster per profile, model scan (HF folders and HF cache) and picker, fit-checker, watchdog (sizes context on the GPU, idle stop, in-place switch), local/ssh/slurm targets, gateway (hold, switch on request, compat fixes, context-overflow message), Claude Code and opencode adapters, `doctor`, `engine install`.

Not in v1: `forward`/`relay` chains, llama.cpp and ollama engines, walltime resubmission, keeping the old job serving while a new GPU type starts, `bench`, `attach`, `pull`.

Added 2026-11-11: README "Install" now spells out client side (code-on, harness, ssh) vs server side (`engine install` from the client; uv from PATH, `target.uv_module`, or download). `engine install` tries the `uv` module first (tests cover it with a fake `module`).

Next, in order:
1. The user runs `code-on setup`, then `code-on doctor hpc` (one login, 2 password prompts). This is the Phase 1 done check. Ask before any HPC command (rule 9).
2. With the user's go-ahead: `code-on engine install hpc --gpu-type <type>` (one CPU job), then a first `code-on hpc claude` with a small model (one GPU job, ≤ 30 min, §9).
3. The user tries the TUI switching flows by hand (`/model`, `/switch`, opencode's model list).
4. Remaining §8 discovery items, then Phase 5 items above.

### Known environment facts (workstation, checked 2026-10-30)
- Hostname `sthitapati-ws`, Ubuntu 26.04.1, IP 172.24.162.18, 48 CPUs, 122 GB RAM.
- NVIDIA RTX PRO 5000 72 GB (Blackwell), 73415 MiB, 1.2 GB in use by the desktop right now (0.7 GB on 2026-10-28). Driver 595.91.07, CUDA 13.2.
- Tool versions: `vllm` 0.28.0, `uv` 0.12.9, Claude Code 2.1.314, `codex` 0.166.0, `opencode` 1.18.29, OpenSSH 10.2. Also installed: `ollama`, `llama-server`.
- `ssh.swc.ucl.ac.uk` resolves here to a private address (192.168.238.250), so this machine is on the institute network or VPN. It may not resolve from the Mac off-site.
- `hpc-gw2` doesn't resolve here. That's fine: with ProxyJump it's resolved by the bastion.
- `~/.ssh/config` has no hosts. There's one key, `id_ed25519`.
- `~/python_envs` doesn't exist yet. `/ceph` isn't mounted here, so the workstation can't see HPC paths directly.
- Tailscale isn't installed.

### Models already on the workstation (checked 2026-10-30)

| Model | Source | Size | Parameters | Quant | Tools | Thinking | Vision |
|---|---|---|---|---|---|---|---|
| gpt-oss:120b | ollama | 65 GB | 116.8B | MXFP4 | yes | yes | no |
| qwen3-coder-next:q4_K_M | ollama | 51 GB | 79.7B | Q4_K_M | yes | no | no |
| gemma4:31b | ollama | 19 GB | 31.3B | Q4_K_M | yes | yes | yes |
| qwen3.8:27b | ollama | 17 GB | 27.3B | Q4_K_M | yes | yes | yes |
| Qwen/Qwen3.8-27B | HF cache, for vLLM | 52 GB on disk | 27B | bfloat16, unquantized | not tested | not tested | yes (`Qwen3_5ForConditionalGeneration`) |

- Every model above is over the §9 development budget. The HF download is complete (18 of 18 shards).
- Added 2026-10-30 for testing, in `/mnt/ssd01/ai/models`: `Qwen3-1.7B` and `Qwen2.5-1.5B-Instruct`, both within budget.
- The ollama service runs as user `ollama`, stores models in `/usr/share/ollama/.ollama/models` (145 GB), and has nothing loaded. The shell's `OLLAMA_MODELS=/mnt/ssd01/ai/models/ollama` points at an empty path the service doesn't use, so code-on must ask the ollama server what it has rather than trust that variable.
- `HF_HOME=/mnt/ssd01/ai/hf-cache`, in the standard HF cache layout, so the model scanner must read `hub/models--org--name/snapshots/<hash>/` as well as plain folders.
- `vllm` is a wrapper script around `~/serving/vllm/.venv`. It sets its own tuning variables and falls back to `HF_HOME=/mnt/nvme/hf` when the variable is unset.
- `/mnt/ssd01/ai/{models,gguf,venvs}` are empty, and the disk has 3.4 TB free. `llama.cpp/models` holds only 74 MB of vocab test files, not usable models.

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

- None of these is Blackwell, so the HPC env builds differ from the workstation's. The fit-checker should read VRAM from `nvidia-smi` on the allocated node.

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

[paths]
env_root = "/ceph/python_envs/{username}"
model_dir = "/ceph/harris/ai/models"   # default, changeable in setup

[slurm]
partition = "auto"                     # chosen by the fit-checker
walltime = "8:00:00"
idle_timeout_min = 30

[limits]                               # hard caps enforced before anything starts
max_gpus = 1
max_cpus = 8
max_mem_gb = 64
```

```toml
# profiles/workstation.toml
type = "ssh"

[access]
jump_hosts = []
host = ""                              # IP asked during setup
username = ""
auth = "prompt"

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
- **`credentials`:** a TOML file holds the username, domain and password, in sections named after profiles. The password can instead come from a `password_command` (macOS Keychain, `pass`, and so on), which keeps it out of plain text.
- **`key`:** ordinary SSH keys. This wasn't requested but costs nothing, because system `ssh` already supports it. It's useful for the workstation and other hosts. SWC didn't allow key setup, so the `hpc` profile doesn't offer it.

```toml
# ~/.local/share/code-on/credentials.toml, 0600 (or config.toml `credentials_file`, or CODE_ON_CREDENTIALS)
[hpc]
username = "..."
domain = "ad.swc.ucl.ac.uk"
password = "..."                       # or password_command = "..."
entry_password = "..."                 # only if hpc-gw2 differs from the bastion
```

Mechanics:
- OpenSSH can't read a password from a file, so `credentials` mode uses `SSH_ASKPASS` with `SSH_ASKPASS_REQUIRE=force` (OpenSSH 8.4+, confirmed here at 10.2). A small `code-on _askpass` helper answers password prompts. The password never appears on a command line or in an environment variable.
- The helper answers only prompts that look like a password prompt for a known host. Anything else, such as a one-time code, is passed to the user.
- code-on refuses a credential file with permissions looser than 0600.
- `setup` asks a default login method (`default_auth` in config.toml) that new profiles get (`hpc` never gets `key`). Choosing `credentials` makes setup create the file and ask for a `password_command`, a stored password, or later (2026-11-11).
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

- **Login limits at SWC:** the `hpc` profile sets `chain = "proxyjump"` rather than `auto`, so setup makes no extra login attempts. After a failed password, code-on stops and asks the user instead of retrying. Automatic reconnects use long backoff and a small attempt limit.
- One `ControlMaster`/`ControlPersist` connection per profile, so login happens once per session rather than on every command. The inner hop to `hpc-gw2` also reuses a connection in the `forward` and `relay` chains, so later commands don't prompt again.
- Port forward with `-N -L 127.0.0.1:<rand>:<backend_host>:<port>`. Supervise it and reconnect with backoff.
- Only the transport layer knows which chain is in use. Everything above it sees "run a command" and "open a port".
- `local` transport skips SSH entirely.

### 3.2 Remote environments (uv)
- The engine lives in a uv env under the profile's `env_root`, e.g. `/ceph/python_envs/USERNAME/code-on-vllm-<gpu-arch>`. code-on creates it on first use.
- GPU architecture is part of the env name, because one shared `/ceph` env can't assume the same CUDA build for Blackwell and A100 nodes.
- `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` also point under `env_root`, so nothing lands in a small home quota.
- On SLURM targets, env builds run as a short CPU job, not on `hpc-gw2`.
- uv source, in order: PATH, then `target.uv_module` (`module load`, sourcing the usual Lmod init files when `module` isn't defined in a batch shell), then a download into `env_root/.bin`.
- code-on is installed only on the client. The target gets the engine env and the three shipped files in `run_dir`, nothing else (README "Install").
- code-on itself on the workstation lives in `~/python_envs/code-on` (`UV_PROJECT_ENVIRONMENT`), not in a `.venv` in the repo.

### 3.3 Models
**There's no default model per harness.** A model is chosen for each session and can change during it.

- The source of truth is what's actually available on the target: the profile's `model_dir` (HF folders, HF cache layout and GGUFs), any extra paths in `extra_model_dirs` (e.g. `/mnt/ssd01/ai/hf-cache`), and whatever the ollama server reports. `code-on models` lists it. Existing models are used in place, never copied or moved.
- `code-on pull <model>` downloads into `model_dir`, with `HF_HOME` set there. On SLURM it runs as a short CPU job.
- `catalog/models.toml` is optional metadata only: tool-call parser, reasoning parser, VRAM, KV cost. For models it doesn't know, code-on reads `config.json`, then asks the user and saves the answer.
- **Fit-checker:** combines the metadata with the GPU's free memory, read live from `nvidia-smi` rather than a fixed allowance, and with the profile's `[limits]`. It picks a max context and refuses what won't fit.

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
  - Partition comes from the fit-checker. The opt-in `--lowp` flag uses the preemptible `gpu_lowp`.
  - Short jobs (default 8h) with transparent resubmission, instead of the full 10-day limit.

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
- [x] Serve small tool-capable models with vLLM, reusing `~/serving/vllm`.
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
| GPU | ≤ 10 GB VRAM (`--gpu-memory-utilization` ≈ 0.14) | 1 GPU, smallest suitable type, not `a100` |
| CPU / RAM | ≤ 4 cores, ≤ 16 GB, `nice`d | ≤ 4 cores, ≤ 16 GB |
| Model weights | ≤ 6 GB per model, two at most | same, on `/ceph` |
| Duration | Stop the engine after each test | Walltime ≤ 30 min, `scancel` when done |
| Concurrency | One engine at a time | One job at a time, none left running |
| Login node | n/a | Light commands only, modest polling |

Also: at most 2 parallel agents, and test runs limited to a few workers.

## 10. Needed from the user

Decided 2026-10-30: `model_dir` for `hpc` is `/ceph/harris/ai/models`, and small test models are downloaded for vLLM. The workstation uses `/mnt/ssd01/ai/models` plus the existing HF cache and ollama store unless the user prefers otherwise.

Approved 2026-10-30: a one-off exception to the §9 weights limit for `Qwen/Qwen3-4B` (8.04 GB, 2 GB over budget), run through vLLM. Models of 1.5–1.7B can't complete agent tasks in Claude Code or Codex. The other §9 limits still apply, and this doesn't approve any larger model.

Approved 2026-11-11: a one-off exception to the §9 VRAM limit for the `Qwen/Qwen3-4B` tests, `--gpu-memory-utilization 0.20` (about 15 GB) instead of 0.14. At 0.14 the bf16 weights leave room for only about 10k tokens of context, and the agent tests need 32k. The engine is still stopped after each test, and every other limit applies.

Should be settled before regular HPC use, but doesn't block workstation work:
2. **Does SWC policy allow this route?** Mostly settled 2026-11-11: ProxyJump works, so SSH forwarding through the bastion to `hpc-gw2` is enabled, not blocked. Still unconfirmed: whether SWC is happy with a long-lived `-L` tunnel from `hpc-gw2` to a model server on a compute node. Worth a short note to SWC IT before regular use, but it doesn't block work. Key setup caused a temporary logout, so still don't try keys.
   - Bastion check, 2026-11-11 (1 login, read-only): the banner reads "Ubuntu 24.04 LTS - Puppet controlled - Environment swc_ubuntu2404_generic", with no usage rules. Grepping the sshd config for forwarding settings printed nothing, so the config is either unreadable to users or sets no forwarding directives. Inconclusive, so still ask SWC IT.

Not blocking:
4. Workstation IP for the `workstation` profile. Is 172.24.162.18 stable and reachable from the Mac?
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
