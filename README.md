# code-on

Use Claude Code or opencode as usual, with the model running on a GPU you choose: your workstation, or a SLURM cluster reached through SSH jump hosts.

```
code-on claude                 # default profile, pick a model
code-on workstation opencode   # another profile
code-on hpc claude -m qwen3-4b # skip the picker
```

The harness runs where your code is. Only inference runs on the GPU host, so edits, git and the shell stay on your machine.

## Install

No sudo needed. code-on needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if you don't have uv
uv tool install /path/to/code-on                   # from a clone of this repo
```

You also need `claude` and/or `opencode` on your PATH, and OpenSSH for remote targets.

## First run

```bash
code-on setup      # asks for each default; Enter keeps it
code-on doctor     # checks tools, login, GPU, models
code-on claude
```

`setup` writes plain TOML to `~/.config/code-on/`. Re-run it, or edit the files, whenever you like.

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

[session]
idle_timeout_min = 30
max_context = 65536

[limits]
max_gpu_mem_fraction = 0.92
```

**Logins.** With `auth = "prompt"`, ssh asks for passwords in your terminal, once per session, and the connection is shared after that. With `auth = "credentials"`, code-on answers the password prompts from `~/.config/code-on/credentials.toml` (mode 600; use `password_command` to read from a keychain). It never retries a rejected password.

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
