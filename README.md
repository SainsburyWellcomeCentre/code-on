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
code-on engine install hpc            # SLURM: one short CPU job (4 CPUs, 16 GB, 1 h max); see "Checking SLURM jobs"
code-on engine install workstation    # SSH host or this machine: runs directly
```

Each user has their own engine env, and `engine install` decides where it goes:

1. **Already installed?** If a working `code-on-vllm` env is in either folder below, nothing happens. `--upgrade` rebuilds it.
2. **`env_root`, if that folder exists.** On `hpc` that's `/ceph/python_envs/<username>`, on the fast partition. code-on doesn't create it.
3. **Otherwise `env_fallback`**, `~/python_envs`, created if needed. code-on warns you, because a vLLM env takes several GB of your home quota.

Sessions look in the same two places, in the same order. On the `workstation` profile both settings are `~/python_envs`.

The env is a plain uv venv, never `~/.local`. It needs no GPU and no GPU type: the vLLM and PyTorch wheels carry kernels for every current NVIDIA architecture, so one env serves every GPU a job lands on.

Each install goes into a new dated folder (`code-on-vllm-20261112-1530`). After the build, code-on imports vLLM as a check, and only then moves the `code-on-vllm` link to the new folder. A broken build never becomes current, sessions already running keep the folder they started from, and the previous folder stays for rollback (delete it when you like).

**Precompiled kernels.** vLLM uses FlashInfer, which otherwise compiles some kernels the first time an engine starts on a machine. That can add a minute or more to a start, and on a cluster every job may land on a fresh node. On a node without the CUDA compiler, FlashInfer may be switched off altogether. So after installing vLLM, `engine install` runs FlashInfer's own installer in the env (`python -m flashinfer download-kernels`, which is what `vllm download-kernels` runs). It doesn't use `vllm download-kernels` itself, because the vllm command looks for a GPU as it starts and fails on a CPU-only node such as the install job's. That adds FlashInfer's `flashinfer-cubin` wheel, plus `flashinfer-jit-cache` when the env's CUDA is 12.9 or newer, both pinned to the env's FlashInfer version and installed inside the env. Running `engine install` on an env that's already there adds them if they're missing, and otherwise does nothing. `code-on doctor` shows whether they're installed. This step is best effort: if the download fails, the engine still works and just starts slower. `--no-kernels` skips it. If you point `engine.vllm` at your own vLLM, code-on leaves it alone; run `<that vllm> download-kernels` yourself if its log asks for it. Older vLLM versions don't have that command (you get `invalid choice: 'download-kernels'`); a current vLLM, such as code-on's own env, does. Note that plain `vllm` runs whichever vLLM is first on your PATH, which may not be code-on's env (`<env_root>/code-on-vllm/bin/vllm`).

**Already have vLLM on the machine?** Point the profile at it instead of building a second copy:

```toml
[engine]
vllm = "~/.local/bin/vllm"   # e.g. from `uv tool install vllm`; "auto" = code-on's own env
```

`code-on setup` offers this when it finds a `vllm` on the machine you're setting up. With it set, `engine install` checks the path exists and builds nothing, and sessions start that vLLM. The trade-off: it's your vLLM, so if you upgrade it, code-on's engine changes too, in place. code-on's own env keeps its version separate and upgrades safely. `code-on uninstall` never removes a vLLM you installed yourself.

Where uv comes from, in order:
1. `uv` already on the host's PATH.
2. The module named by `target.uv_module` in the profile. The `hpc` profile sets `uv_module = "uv"` (SWC has `module load uv`).
3. A download into the chosen folder's `.code-on-uv/bin`.

uv's cache and the Python it downloads also go in `.code-on-uv/`. Everything code-on puts in that folder is named `code-on-vllm*` or `.code-on-uv`, which is how `code-on uninstall` knows what's its own.

The first time a session starts, code-on copies three standard-library Python files (`watchdog.py`, `scan.py`, `fit.py`) to the profile's `run_dir`. On a cluster, `run_dir` must be visible from the compute nodes. code-on copies them again only when they change.

**Models** are used where they are and never copied. Put HF-format models (plain folders or the HF cache layout) in the profile's `model_dir`. For `hpc` that's `/ceph/harris/ai/models`, and `extra_model_dirs` adds more folders. The `hpc` profile skips GPUs below compute capability 8.0 (`slurm.min_compute_cap`), because vLLM support for older cards is weak.

## Getting new models

```bash
code-on pull workstation Qwen/Qwen3-4B          # into the workstation's model folder
code-on pull hpc Qwen/Qwen3-4B --dry-run        # show the plan only
code-on pull hpc Qwen/Qwen3-4B                  # on hpc: one short CPU job
```

Give a Hugging Face model id (`org/name`, or its huggingface.co URL). Then:

1. **Check, before downloading anything.** From your machine, code-on asks the Hub for the repo's file list and `config.json`. It refuses a repo without safetensors weights (vLLM's format; GGUF isn't served), and a model that can't fit the profile's GPU, or the GPUs hpc allows (see "GPUs and fair use"), with at least `min_context`. It also refuses FP4 (NVFP4) checkpoints on GPUs older than Blackwell, which can't run them. On local and ssh profiles `--force` downloads it anyway and `--no-check` skips the Hub lookup; on SLURM profiles neither is allowed, so the shared cluster only gets models that run on one of its GPUs.
2. **Pick the place.** The model goes in the profile's first model folder (`paths.model_dir`). If that folder is a Hugging Face cache (it has `hub/` or `models--*` inside), the model goes in the cache. Otherwise it goes in `<model_dir>/<org>/<name>`. Either way the scan finds it under its repo name. code-on also checks the free space there.
3. **Download on the target**, with the `hf` command from the engine env (so run `engine install` first), fetching only what vLLM needs. Duplicate `.bin`, `.pth`, GGUF and ONNX copies stay on the Hub. The download runs in the background (`nohup` on this machine or an SSH host, a `code-on-pull` CPU job of up to 4 hours on SLURM), so a dropped connection doesn't stop it. code-on shows progress. Ctrl-C stops following, not the download, and running the same `pull` again picks up where it left off.

**No models yet?** `code-on claude` stops and tells you to pull one first, because there's nothing to start. Pull from a terminal, then start the session.

**During a session**, you can pull from inside Claude Code with its shell prefix: `! code-on pull workstation Qwen/Qwen3-4B -y` (`-y` because there's no prompt to answer there). When it's done, `/switch qwen3-4b` or `code-on switch qwen3-4b` starts it. The `/model` list is fixed when the session starts, so a model pulled during the session appears there from the next session on. You can still type `/model qwen3-4b` to switch to it.

**Finding model ids.** The id is the `org/name` part of the model's page, e.g. `https://huggingface.co/Qwen/Qwen3-4B` is `Qwen/Qwen3-4B`. Browse https://huggingface.co/models with the "Text Generation" task and the "Safetensors" library filters. Instruct or chat models suit coding agents; skip `-Base` and `GGUF` repos. Families with tuned tool-calling settings are Qwen3, Qwen3-Coder, Qwen2.5, gpt-oss, Llama 3, Mistral/Devstral, Gemma and Gemma 4 (`code_on/catalog.toml`); others run with a generic fallback. `--dry-run` tells you whether a model fits before anything downloads. For hpc, "Recommended models" under "GPUs and fair use" lists tested sizes.

Gated models (Llama, some Gemma) need your Hugging Face login on the target: accept the model's terms on huggingface.co, then run `hf auth login` on the target once. For the check from your machine, set `HF_TOKEN` (or pass `--no-check`, local and ssh profiles only). Downloaded models are yours: `code-on uninstall` never removes them.

## First run, and checking it works

**On a GPU machine you're sitting at** (the `workstation` profile with an empty host):

```bash
code-on setup                          # workstation: leave Host empty, give your model folder(s);
                                       # say yes if it offers a vLLM already installed here
code-on doctor workstation             # local checks: harnesses, GPU, models, which vLLM
code-on engine install workstation     # builds ~/python_envs/code-on-vllm, or does nothing if
                                       # there's one already or the profile uses your own vLLM
code-on models workstation             # models it found, and whether each fits the GPU
code-on up workstation -m <small model>   # start a model without a harness; waits until it's ready
code-on status                         # model, context, GPU memory share
code-on workstation claude             # a real session; ask it something, then quit
code-on status                         # after quitting: nothing running (the model was stopped)
```

**On the HPC** (from the same client; every step after `doctor` reuses the login):

```bash
code-on doctor hpc                     # logs in (2 passwords, both SWC) and checks sbatch, python, models
code-on engine install hpc             # one CPU job; does nothing if the env is already there
code-on models hpc                     # models in model_dir and the GPU type each would get
code-on hpc claude -m <small model>    # submits a GPU job, waits through the queue, opens claude
```

While the job waits in the SLURM queue, code-on says why in plain words (see Checking SLURM jobs). While a model starts, code-on shows what the engine is doing (loading weights 3/18, compiling, capturing CUDA graphs, and so on), read from the engine's log; `code-on status` shows the same. A first start of a large model can take a few minutes. Later starts reuse vLLM's compile caches and are much faster. While the session runs, `code-on status` in another terminal shows the job, node and state. Quit claude and code-on cancels the job; `code-on status` should then show nothing running. If anything looks stuck, `code-on down` stops everything, and `code-on logs --engine` shows the engine's log from the target.

## Commands

| Command | What it does |
|---|---|
| `code-on [PROFILE] claude\|opencode` | Start a session. `-m MODEL` skips the picker. Other arguments go to the harness. |
| `code-on switch [MODEL]` | Change model mid-session. No argument lists the models. |
| `code-on status` | Model, host, context, traffic. |
| `code-on down` | Stop the model (cancels the SLURM job), the gateway and SSH connections. Quitting the harness does this too. |
| `code-on models [PROFILE]` | Models on a target and whether they fit. |
| `code-on pull [PROFILE] REPO` | Download a model from Hugging Face into the profile's model folder, after checking it fits (see Getting new models). |
| `code-on logs [--engine]` | Gateway log, or the engine log from the target. |
| `code-on auth [PROFILE]` | Log in again after the connection dropped. |
| `code-on up [PROFILE] -m MODEL` | Start a model without a harness. |
| `code-on env` | `export` lines for other tools (OpenAI and Anthropic variables). |
| `code-on engine install [PROFILE] [--upgrade] [--no-kernels]` | Build your vLLM env on a target (in `env_root` if it exists, else `~/python_envs`), unless it's already there, with FlashInfer's precompiled kernels (added to an existing env if missing). No GPU needed. |
| `code-on profile list\|show\|add\|edit\|remove\|use` | Manage profiles. |
| `code-on engine remove [PROFILE]` | Remove the engine env code-on built on a target, nothing else. |
| `code-on uninstall [--target PROFILE]` | Remove code-on cleanly (see Uninstall). |

## Switching models

Three ways, all through the same gateway, so the harness never needs restarting:

- `code-on switch qwen3-4b` from any terminal.
- In Claude Code: `/model` lists the models that fit this profile, by name, with their context; pick one. `/model qwen3-4b` and `/switch qwen3-4b` work too. Claude's own models aren't listed, since they aren't served here.
- In opencode: pick another model in the model list.

A switch costs one cold start, and the next turn reprocesses the whole conversation. If the conversation is longer than the new model's context, code-on tells you to compact first.

## Profiles

A profile says where the model runs. Two ship by default:

- **hpc**: SLURM through `ssh.swc.ucl.ac.uk` to `hpc-gw2`. Picks the least capable GPU that fits the model, submits a job, and tunnels to it. See "GPUs and fair use" below.
- **workstation**: a GPU machine over SSH, or this machine when `host` is empty. It can go through a gateway when you're off the network (see below).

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
env_root = "/fast/envs/{username}"   # used if it exists
env_fallback = "~/python_envs"       # otherwise

[target]
uv_module = "uv"               # `module load` name for uv; empty = PATH or download

[session]
idle_timeout_min = 30
stop_on_exit = true            # free the GPU when your last session ends
agents = 1                     # agents working at once (at most limits.max_agents, 4); more needs a bigger GPU
max_context = 65536

[slurm]
walltime = "3-00:00:00"

[limits]
max_gpus = 2                   # GPUs per session (tensor parallel); 4 at most, only if you really need it
max_weights_gb = 130           # bigger models are refused on the cluster (160 at most)
max_agents = 4
max_gpu_mem_fraction = 0.92
max_walltime = "3-00:00:00"    # fair-use cap; raise only if you must
```

**On the network, or through a gateway.** A machine inside the institute (your workstation, say) is reachable directly when your laptop is on the office ethernet or VPN, and only through the bastion otherwise. One profile covers both:

```toml
[access]
host = "<workstation address>"
username = "<workstation username>"
jump_hosts = ["ssh.swc.ucl.ac.uk"]   # the gateway, used only when needed
jump_username = ""                   # your gateway (SWC) username, if it differs from username
route = "auto"                       # auto | jump | direct
```

- `auto` (the `workstation` default): code-on first checks whether the host's SSH port answers from where you are. That's a plain TCP connect, not a login, so it costs no password prompt. If it answers, code-on connects directly (one password). If not, it goes through the gateway (two passwords).
- `jump`: always through the gateway. The `hpc` profile uses this.
- `direct`: never use the gateway.
- `CODE_ON_ROUTE=direct code-on workstation claude` overrides the route for one run. `code-on doctor` shows which route it took.

`code-on setup` asks for the gateway (suggesting the `hpc` profile's bastion), the gateway username and the route. If you run code-on on the workstation itself, the profile counts as local and needs no login.

## GPUs and fair use (hpc)

**Which GPU.** You never name a GPU. When a session starts, code-on works out what the chosen model needs: its weights, plus a full context window for each agent working at once (`session.agents`, default 1). Then it requests the smallest allocation that fits: the fewest GPUs (1, then 2, then 4), then the lowest `tier` (1 for workstation-class cards like A4500 and RTX 4000 Ada, 2 for L40S, 3 for A100, 4 for H100 and H200), then the smallest memory. So one GPU is used whenever one is enough, and A100s and H100s only when a model needs them. `code-on models hpc` shows the choice for each model, e.g. `64k 2× l40s`.

**Several GPUs.** A model too big for one card is split over 2 GPUs on one node with vLLM's tensor parallel (`--tensor-parallel-size`), when its attention heads divide evenly. The job then asks for twice the CPUs and memory (`slurm.cpus` and `slurm.mem_gb` are per GPU, and memory is at least the model's size plus 16 GB). `limits.max_gpus` is 2 by default. You can raise it to 4 if you really need a model that only fits on four GPUs. code-on never asks for more than 4 GPUs.

**What's refused.** These limits keep one person's session from taking over the shared cluster:

- models over `limits.max_weights_gb` (130 GB; it can't go above 160);
- anything that needs more than `limits.max_gpus` GPUs;
- more than `limits.max_agents` (4) agents, since each agent reserves a full context;
- FP4 (NVFP4) checkpoints, which need Blackwell GPUs, and SWC has none.

H100 and H200 cards are only in the preemptible `gpu_lowp` partition. Set `slurm.lowp = true` to allow them, but the job can be stopped when higher-priority work arrives. When a model doesn't fit, the message says why and what would change that.

**Recommended models.** Check any of them first with `code-on pull hpc <id> --dry-run`, which shows the GPUs it would get.

| Use | Model (Hub id) | Weights | Runs on (defaults) | With `lowp = true` |
|---|---|---|---|---|
| Light, fast | `openai/gpt-oss-20b` | ~14 GB (MXFP4) | 1 A4500 / RTX 4000 Ada | same |
| Light, multimodal | `google/gemma-4-31B-it` | ~62 GB (BF16) | 2× L40S | 1 H100 |
| Light, 1 card | an FP8 or AWQ build of Gemma-4-31B-it | ~20–33 GB | 1 L40S | same |
| Advanced | `openai/gpt-oss-120b` | ~65 GB (MXFP4) | 2× L40S | 1 H100 |
| Advanced coding | `Qwen/Qwen3-Coder-Next-FP8` | ~82 GB (FP8) | needs `lowp`, or `max_gpus = 4` (4× L40S) | 1 H200 |
| Advanced coding | a 4-bit AWQ build of Qwen3-Coder-Next | ~46 GB | 2× L40S | 1 H100 |

The BF16 `Qwen/Qwen3-Coder-Next` (~160 GB) is over the size limit. Use the FP8 build instead. Kimi, GLM-5, DeepSeek V3/V4, MiniMax and Qwen3-Coder-480B are refused: they need most or all of a node. Tool-calling settings for these families are in `code_on/catalog.toml` (gpt-oss: `openai`; Gemma 4: `gemma4`; Qwen3-Coder: `qwen3_coder`).

**Freeing the GPU.** code-on releases the job in three ways:

- **When your session ends.** When you quit claude or opencode, code-on cancels the job and stops the gateway, unless another code-on session is still using the same model. If the terminal is killed instead, the gateway notices within about a minute that no session is left and does the same. Set `session.stop_on_exit = false` to keep the model up between sessions; the other two still apply.
- **After inactivity.** The job cancels itself after `session.idle_timeout_min` (30) minutes without requests, even if your laptop sleeps or loses its connection.
- **At most 3 days.** Jobs request `slurm.walltime = "3-00:00:00"`, and `limits.max_walltime = "3-00:00:00"` caps it. code-on refuses a longer walltime unless you raise `limits.max_walltime` in the profile yourself. SLURM may start shorter jobs sooner, so lower `walltime` if you only need a few hours.

`code-on down` stops everything immediately.

## Checking SLURM jobs

code-on follows its own jobs for you. While `engine install`, `pull` or a session waits for SLURM, it says what the job is waiting for, in plain words, with SLURM's own reason and start estimate next to it:

```
› Submitted install job 4036681 (CPU, 1 h max, partition cpu,cpu_backfill). Following it; Ctrl-C stops following, not the job.
› Install job 4036681 is waiting in the queue: other jobs are ahead of it in the queue (SLURM: Priority)
  SLURM estimates it starts at 15:40 (a guess that moves as other jobs finish)
› Install job 4036681 started on <node> after 12m00s in the queue
  building: /ceph/python_envs/<username>/code-on-vllm-20261112-1530
  Resolved 160 packages in 2.10s
  ...
  vllm ready: ...
```

**Which partition.** Install and download jobs need no GPU. They are submitted to every partition in `slurm.cpu_partitions` (default `["cpu", "cpu_backfill"]`) that the cluster has, and SLURM starts them in whichever can run them first. At SWC, `cpu_backfill` runs CPU jobs in the gaps on the GPU nodes, so the job still starts when the `cpu` nodes are down or busy. A backfill job may be stopped if the GPU node is needed. That's harmless: a half-built env never becomes current, and running the same command again picks up. To use only `cpu`, set `cpu_partitions = ["cpu"]` in the profile's `[slurm]` section.

It prints a new line only when something changes (a different reason, the job starting, each step of the job's log). For a session, `code-on status` shows the same explanation. Ctrl-C stops following and leaves the job running. Run the same command again later to pick it up, or cancel the job.

To look for yourself, log in to `hpc-gw2` (`ssh -J <username>@ssh.swc.ucl.ac.uk <username>@hpc-gw2`) and use:

| Command | What it shows or does |
|---|---|
| `squeue --me` | Your jobs. `ST` is the state: `PD` pending, `R` running, `CG` finishing. The last column is the node, or the reason a pending job waits. |
| `squeue -j <job> --start` | Why a pending job waits, and SLURM's estimate of when it starts. |
| `scontrol show job <job>` | Everything about one job: partition, resources asked for, reason, log path. |
| `sinfo -s` | Each partition's nodes as allocated/idle/other/total. |
| `sinfo -p <partition> -N -l` | Each node of a partition with its state and the reason it's down or drained. |
| `sacct --me -S today` | Your jobs from today, including finished ones, with their final state and exit code. |
| `scancel <job>` | Cancel one job. |
| `scancel --me -n code-on-install` | Cancel your jobs with that name (code-on's names all start with `code-on-`). |

Common reasons a job waits:

- **`Priority`**: other jobs are ahead of it.
- **`Resources`**: it's next, waiting for a node with enough free CPUs, memory or GPUs.
- **`ReqNodeNotAvail`**: every node it could use is down, drained or reserved (often maintenance). It starts when they come back.
- **`QOSMax…PerUser…`** and the like: you're at a per-user limit. It starts when one of your other jobs ends.
- **`PartitionTimeLimit`**: it asks for more time than the partition allows, so it will never start. Cancel it.

`code-on down` cancels a session's job. `code-on uninstall` cancels every `code-on-*` job of yours.

## Logins

Each profile has `auth = "prompt" | "credentials" | "key"`. `code-on setup` asks for a default login method, which new profiles get (the `hpc` profile never gets `key`, since SWC has no key login). A profile on this machine (empty `host`) needs no login at all.

- `prompt`: ssh asks for passwords in your terminal, once per session. The connection is shared after that.
- `key`: your normal SSH keys.
- `credentials`: code-on answers the password prompts from a credentials file. When you pick this, `setup` creates the file for you and asks how to get the password: a `password_command` that prints it from a keychain or `pass` (recommended, nothing on disk), the password itself, or "later". code-on never retries a rejected password.

**Two accounts, named once.** With SWC you have at most two passwords: your SWC account (the bastion and `hpc-gw2`) and your workstation's. The credentials file holds one entry per account, and each profile says which account answers each hop:

```toml
# ~/.local/share/code-on/credentials.toml   (mode 600; code-on refuses looser modes)
[swc]
password_command = "pass show swc"   # or: password = "..."

[workstation]
password_command = "pass show ws"
```

```toml
# profiles/hpc.toml                        # profiles/workstation.toml
[access]                                   [access]
account = "swc"                            account = "workstation"
                                           jump_account = "swc"
```

| Connection | Password 1 | Password 2 |
|---|---|---|
| hpc: bastion, then `hpc-gw2` | swc | swc |
| workstation through the gateway | swc | workstation |
| workstation direct (ethernet or VPN) | workstation | |

`jump_account` defaults to `account`, so the `hpc` profile needs only one. `setup` fills all of this in and asks for each account's password once. Usernames work the same way: `username` for the host, `jump_username` for the gateway (empty = the same).

**When code-on stops instead of logging in.** It never guesses. Before the first login it checks that every account in the chain has a password, and if one is missing it says which entry to add, without trying any login. During the login it answers a prompt only when it can tell which host is asking. If it can't (a bare `Password:` in a chain with two accounts), or a password is rejected, it stops and says what to fix, so your account isn't locked out. In `prompt` mode, code-on says up front which passwords you'll be asked for, in order.

The credentials file lives outside `~/.config/code-on/` on purpose, so you can copy or sync your config without secrets. Move it with `credentials_file = "/path"` in `config.toml` (setup asks), or `CODE_ON_CREDENTIALS=/path` for one shell.

## What code-on stores, and where

On your machine (folders 700, files with secrets 600):

| What | Where |
|---|---|
| Settings and profiles, including your username | `~/.config/code-on/` |
| Credentials, only with `auth = "credentials"` | `~/.local/share/code-on/credentials.toml`, or where you put it |
| Gateway tokens, session state, gateway log (no prompts, username shown as `$U`) | `~/.local/state/code-on/` |
| Conversation history of code-on sessions | `~/.local/state/code-on/harness/` (separate from `~/.claude` and opencode's own folders) |

On a remote target: the three helper files, the session file and the per-session API key in `run_dir` (mode 600), plus your engine env under `env_root` if you built one. Credentials are never copied to a target.

**Network.** The gateway listens only on 127.0.0.1 and needs a random token. On SSH targets the engine listens only on the host's 127.0.0.1. On SLURM, the engine listens on the compute node's network so the login node can reach it, protected by a random per-session API key that never appears on a command line. That last hop inside the cluster is plain HTTP.

## Uninstall

```bash
code-on uninstall --dry-run                  # show what would be removed; changes nothing
code-on uninstall                            # this machine only
code-on uninstall --target hpc --target workstation   # also clean those GPU hosts
code-on uninstall --target all               # every profile's GPU host
```

It shows the full list and asks before removing anything. Then, in this order:

1. **Stops the model and the gateway**, cancelling the SLURM job if one is running.
2. **On each `--target` host** (this logs in, like any other command):
   - removes `code-on-vllm`, every `code-on-vllm-<date>` build (with the precompiled kernels inside) and `.code-on-uv` from `env_root` and `env_fallback`;
   - removes `run_dir` (`~/.code-on`: helper files, session files, logs, `pull` scripts and logs);
   - cancels any SLURM job of yours whose name starts with `code-on-` (sessions, `code-on-install`, `code-on-pull`).
   
   This runs before anything on your machine is deleted, because logging in needs your credentials file. If it fails, nothing local is removed, and you can fix the problem and run it again.
3. **On this machine**, removes `~/.config/code-on/`, `~/.local/state/code-on/` (including code-on's conversation history), `~/.local/share/code-on/` and your credentials file (even if you moved it), plus code-on's SSH connection sockets.
4. **Uninstalls the program** with `uv tool uninstall code-on`, if that's how it was installed.

It removes those exact names and nothing else. Your other envs in `/ceph/python_envs/<username>`, that folder itself, your model folders (including models downloaded with `code-on pull`), your own SLURM jobs, and your own `claude` and `opencode` setup are never touched.

Options:
- `--keep-config` keeps your settings, profiles and credentials, for a reinstall.
- `--keep-program` leaves the `code-on` command installed.
- `-y` skips the question.

To remove only an engine env, for example to rebuild it from scratch, use `code-on engine remove hpc`.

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
- Jobs are not resubmitted when they reach their walltime (3 days at most).

## Development

```bash
UV_PROJECT_ENVIRONMENT=~/python_envs/code-on uv sync
~/python_envs/code-on/bin/pytest            # ~2 min, no GPU, no network logins
CODE_ON_TEST_MODELS=/path/to/models ~/python_envs/code-on/bin/pytest -m gpu   # real vLLM on a local GPU, small models
```

The tests use a fake engine, a fake SLURM, and a user-level `sshd` on 127.0.0.1 for the SSH paths, so they never touch a real cluster.

Keep details of your own machines out of the repo: no hostnames, IP addresses, GPU models, disk paths or home folders in docs, code or tests. Tests that need a local path read it from an environment variable. `test_no_machine_details_in_repo` checks for the common cases.

Tests run code-on with a private `HOME`, and a session-wide check fails the run if anything in your real `~/python_envs`, `~/.local/bin`, uv tools or `~/.code-on` changed.
