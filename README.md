# code-on

Use Claude Code or opencode as usual, with the model running on a GPU you choose: your workstation, or a SLURM cluster reached through SSH jump hosts.

```
code-on claude                 # default profile, pick a model
code-on workstation opencode   # another profile
code-on hpc claude -m qwen3-4b # skip the picker
```

The harness runs where your code is. Only inference runs on the GPU host, so edits, git and the shell stay on your machine.

## Install

code-on is installed in **one place only: the machine you type on** (workstation or laptop). The GPU host gets an engine (vLLM) and nothing else. No sudo is needed on either side.

```
 client (you install)                         server / GPU host (code-on installs)
 code-on, claude and/or opencode, ssh   ──▶   python3 (already there), uv, vLLM env,
                                              3 small files copied to run_dir automatically
```

### Client side: the machine you type on

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), OpenSSH, and `claude` and/or `opencode` on your PATH.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # only if you don't have uv
uv tool install /path/to/code-on                    # from a clone of this repo
code-on setup                                       # asks for each default; Enter keeps it
```

`setup` writes plain TOML to `~/.config/code-on/`. Re-run it, or edit the files, whenever you like. It never touches your own `claude` or `opencode` config.

### Server side: the GPU host

You don't install code-on or a harness there. code-on needs `python3` on the host, then builds the engine with one command run **from the client**:

```bash
code-on engine install hpc --gpu-type a100     # SLURM: one short CPU job (4 CPUs, 16 GB, 1 h max)
code-on engine install workstation             # SSH host or this machine: runs directly
```

This makes a uv env at `<env_root>/code-on-vllm-sm<compute capability>`, for example `/ceph/python_envs/<username>/code-on-vllm-sm80`. Env names include the GPU architecture, so run it once per architecture you use (A100 = sm80, RTX 4000 Ada and L40S = sm89, H100 and H200 = sm90). code-on finds the right env by itself when it starts a model.

Where uv comes from, in order:
1. `uv` already on the host's PATH.
2. The module named by `target.uv_module` in the profile. The `hpc` profile sets `uv_module = "uv"` (SWC has `module load uv`).
3. A download into `<env_root>/.bin`.

uv's cache and its Python downloads also go under `env_root`, so a small home quota isn't touched.

The first time a session starts, code-on copies three standard-library Python files (`watchdog.py`, `scan.py`, `fit.py`) to the profile's `run_dir`. On a cluster, `run_dir` must be visible from the compute nodes. code-on copies them again only when they change.

**Models** are used where they are and never copied. Put HF-format models (plain folders or the HF cache layout) in the profile's `model_dir`. For `hpc` that's `/ceph/harris/ai/models`, and `extra_model_dirs` adds more folders. The `hpc` profile skips GPUs below compute capability 8.0 (`slurm.min_compute_cap`), because vLLM support for older cards is weak.

## First run

```bash
code-on doctor        # local checks; `code-on doctor hpc` also logs in and checks the cluster
code-on engine install hpc --gpu-type a100    # once per GPU architecture
code-on hpc claude    # or: code-on workstation claude
```

## Commands

| Command | What it does |
|---|---|
| `code-on [PROFILE] claude\|opencode` | Start a session. `-m MODEL` skips the picker. Other arguments go to the harness. |
| `code-on switch [MODEL]` | Change model mid-session. No argument lists the models. |
| `code-on status` | Model, host, context, traffic. |
| `code-on down` | Stop the model (cancels the SLURM job), the gateway and SSH connections. |
| `code-on models [PROFILE]` | Models on a target and whether they fit. |
| `code-on logs [--engine]` | Gateway log, or the engine log from the target. |
| `code-on auth [PROFILE]` | Log in again after the connection dropped. |
| `code-on up [PROFILE] -m MODEL` | Start a model without a harness. |
| `code-on env` | `export` lines for other tools (OpenAI and Anthropic variables). |
| `code-on engine install [PROFILE]` | Build vLLM on a target with uv, under `env_root`. |
| `code-on profile list\|show\|add\|edit\|remove\|use` | Manage profiles. |

## Switching models

Three ways, all through the same gateway, so the harness never needs restarting:

- `code-on switch qwen3-4b` from any terminal.
- In Claude Code: `/switch qwen3-4b`, or `/model qwen3-4b`.
- In opencode: pick another model in the model list.

A switch costs one cold start, and the next turn reprocesses the whole conversation. If the conversation is longer than the new model's context, code-on tells you to compact first.

## Profiles

A profile says where the model runs. Two ship by default:

- **hpc**: SLURM through `ssh.swc.ucl.ac.uk` to `hpc-gw2`. Picks the smallest GPU type that fits the model, submits a job, and tunnels to it. The job cancels itself after `idle_timeout_min` without requests.
- **workstation**: a GPU machine over SSH, or this machine when `host` is empty.

Add your own with `code-on profile add NAME --like hpc` and edit the file. The settings you are most likely to change:

```toml
type = "slurm"                 # slurm | ssh | local

[access]
jump_hosts = ["bastion.example.org"]
host = "login-node"
chain = "proxyjump"            # proxyjump | proxycommand | direct
auth = "prompt"                # prompt | credentials | key

[paths]
model_dir = "/shared/models"   # HF folders and HF cache layouts are both found
env_root = "/shared/envs/{username}"

[target]
uv_module = "uv"               # `module load` name for uv; empty = PATH or download

[session]
idle_timeout_min = 30
max_context = 65536

[limits]
max_gpu_mem_fraction = 0.92
```

**Logins.** Each profile has `auth = "prompt" | "credentials" | "key"`. `code-on setup` asks for a default login method, which new profiles get (the `hpc` profile never gets `key`, since SWC has no key login). A profile on this machine (empty `host`) needs no login at all.

- `prompt`: ssh asks for passwords in your terminal, once per session. The connection is shared after that.
- `key`: your normal SSH keys.
- `credentials`: code-on answers the password prompts from a credentials file. When you pick this, `setup` creates the file for you and asks how to get the password: a `password_command` that prints it from a keychain or `pass` (recommended, nothing on disk), the password itself, or "later". code-on never retries a rejected password.

```toml
# ~/.local/share/code-on/credentials.toml   (mode 600; code-on refuses looser modes)
[hpc]
password_command = "pass show swc"   # or: password = "..."
```

The credentials file lives outside `~/.config/code-on/` on purpose, so you can copy or sync your config without secrets. Move it with `credentials_file = "/path"` in `config.toml` (setup asks), or `CODE_ON_CREDENTIALS=/path` for one shell.

## What code-on stores, and where

On your machine (folders 700, files with secrets 600):

| What | Where |
|---|---|
| Settings and profiles, including your username | `~/.config/code-on/` |
| Credentials, only with `auth = "credentials"` | `~/.local/share/code-on/credentials.toml`, or where you put it |
| Gateway tokens, session state, gateway log (no prompts, username shown as `$U`) | `~/.local/state/code-on/` |
| Conversation history of code-on sessions | `~/.local/state/code-on/harness/` (separate from `~/.claude` and opencode's own folders) |

On a remote target: the three helper files, the session file and the per-session API key in `run_dir` (mode 600), plus the engine env under `env_root`. Credentials are never copied to a target.

**Network.** The gateway listens only on 127.0.0.1 and needs a random token. On SSH targets the engine listens only on the host's 127.0.0.1. On SLURM, the engine listens on the compute node's network so the login node can reach it, protected by a random per-session API key that never appears on a command line. That last hop inside the cluster is plain HTTP.

## How it works

```
 your machine                                          GPU host
 claude / opencode ──▶ gateway 127.0.0.1:4000 ══ssh══▶ watchdog ──▶ vLLM
                       (stable endpoint, model         (sizes the context for the GPU,
                        switching, compat fixes)        stops the engine when idle)
```

- The **gateway** gives the harness one fixed address while the model behind it moves. It holds requests while a job is queued or loading, and fixes a few incompatibilities (output-token limits, server-side tools, Qwen3 reasoning history on vLLM).
- The **watchdog** is one standard-library Python file copied to the target. It reads the free GPU memory, picks the context length, starts the engine, and applies switches without giving up the GPU.
- Harness settings go only into the environment of the process code-on starts. Your own `claude` and `opencode` setup is never touched.

## Good to know

- Your code and prompts go only to machines in your profiles.
- Engines: vLLM, or any OpenAI-compatible server through `engine.name = "custom"`. llama.cpp and ollama are planned.
- Small models (under ~4B) connect fine but rarely finish agent tasks. See `docs/compat-matrix.md`.
- Switching to a model that needs a different GPU type ends the current job and submits a new one.
- Jobs are not resubmitted when they reach their walltime yet.

## Development

```bash
UV_PROJECT_ENVIRONMENT=~/python_envs/code-on uv sync
~/python_envs/code-on/bin/pytest            # ~2 min, no GPU, no network logins
~/python_envs/code-on/bin/pytest -m gpu     # real vLLM on the local GPU, small models
```

The tests use a fake engine, a fake SLURM, and a user-level `sshd` on 127.0.0.1 for the SSH paths, so they never touch a real cluster.
