# code-on: working rules

## HPC commands: always ask first (non-negotiable)

Before running **any** command that touches the HPC (the SWC bastion `ssh.swc.ucl.ac.uk`, `hpc-gw2`, compute nodes, SLURM, `/ceph`, or any SSH/tunnel to them):

1. Stop and ask the user for permission. Do this for every command or batch, even if a similar one was approved earlier.
2. Explain in plain words what the command does, why it's needed, what it changes (if anything) and how many logins or password prompts it causes.
3. Show the exact command, with the username as a placeholder such as `$U`.
4. Wait for an explicit yes. Auto mode, earlier approvals and the plan don't count as permission.

Prefer giving the user the command to run themselves (`! <command>`), since they handle all logins. Keep logins to a minimum, and after a failed login stop and ask rather than retry.

## Credentials

Never ask for the HPC username or password, and never read credential files. code-on's credentials file is `~/.local/share/code-on/credentials.toml` by default (or `credentials_file` in config.toml, or `$CODE_ON_CREDENTIALS`); profiles in `~/.config/code-on/profiles/` hold the username, so don't print them either. Use placeholders, and ask the user to redact the username from any output they share.

## Plain `claude` and `opencode` stay untouched

Run without code-on, `claude` and `opencode` must start in their default configuration. Neither code-on nor agent testing may write to the harnesses' own config or state (`~/.claude/`, `~/.claude.json`, `~/.config/opencode/`, `~/.opencode/`, `~/.local/share/opencode/`), put harness config files into a project, or add harness variables to shell rc files. Set everything per process, pointing at code-on-owned or scratch folders. See PLAN standing rule 10.

## No machine details in the repo

Never write anything that identifies the user's machines into docs, code, comments, tests or commit messages: hostnames, IP addresses, GPU model or memory size, disk or mount paths, home-folder paths, OS or driver versions, or what's installed where. Say "the workstation" or "a local GPU", and use placeholders (`<host>`). Tests that need a machine-specific path read it from an environment variable (`CODE_ON_TEST_MODELS`). Shared SWC HPC facts (bastion, `hpc-gw2`, partitions, GPU types) are fine. `test_no_machine_details_in_repo` checks the common cases, but the rule covers more than it catches. See PLAN standing rule 11.

## Where things are installed

code-on, `claude` and `opencode` are installed only on the client, the machine the user types on. The GPU host gets the engine env from `code-on engine install` (run from the client) and three stdlib files copied to `run_dir`. There is one engine env, `code-on-vllm`, for every GPU type (no `--gpu-type`): a link to a dated build that only moves after an `import vllm` check. Each user has their own env: in `env_root` (`/ceph/python_envs/<username>` on hpc, the fast partition) if that folder exists, else `env_fallback` (`~/python_envs`); never `~/.local`. `engine install` does nothing when a working env is already there. A profile may instead set `engine.vllm` to a vLLM the user installed (e.g. `~/.local/bin/vllm`); then nothing is built, and uninstall must never remove it. Don't reintroduce sharing envs between users, or a shared uv-tool fallback, unless the user asks. Don't suggest installing code-on on the HPC. On SWC, uv comes from `module load uv` (`target.uv_module`). See README "Install".

`engine install` also adds FlashInfer's precompiled kernels (`<env>/bin/python -m flashinfer download-kernels`, or `install-cubin-wheel` below CUDA 12.9; not `vllm download-kernels`, whose CLI needs a GPU to start and fails in a CPU install job) inside code-on's own env, to a new build before its check, or to an existing env that lacks them. It's best effort and never fails the install. Never run it against a vLLM set in `engine.vllm`: that's the user's, so tell them the command instead.

## Getting models

`code-on pull [PROFILE] <org/name>` (`code_on/pull.py`) checks from the client first (Hub file list and `config.json`, safetensors only, fit check), then downloads on the target with the engine env's `hf` into the first model folder: HF cache layout if the folder is one, else `<model_dir>/<org>/<name>`. It runs with `nohup` on local/ssh and as a `code-on-pull` CPU job on SLURM, with its scripts and logs in `run_dir`. Don't change `HF_HOME` (the user's `hf auth login` must keep working), and never delete downloaded models: they're the user's data, not code-on's. A pull, or an `engine install`, aimed at `hpc` is an HPC command, so ask first.

## Harness model names

In Claude Code, `ANTHROPIC_MODEL` and `ANTHROPIC_DEFAULT_MODEL` are the running model's id, so `/model` and the header show its name. Background slots (haiku, opus, sonnet, small-fast, subagent) stay on the `code-on` alias, which always means whatever is running, so they never trigger a switch (the gateway only switches when the harness changes its pick). The `/model` rows come from a `modelPicker` setting passed with `--settings` on the command line (`harness.claude_picker`: models that fit, `replaceBuiltInOptions: true`), never from a settings file. Don't show "code-on" as a model name to the user.

## Logins, GPUs and freeing resources

- Passwords belong to accounts, not profiles: `credentials.toml` has `[swc]` (bastion and `hpc-gw2`) and `[workstation]`; profiles pick them with `access.account` and `access.jump_account`. code-on must stop with a clear message rather than guess which password a prompt wants, and must never retry a rejected password.
- `access.route` (`auto`/`jump`/`direct`) decides whether the gateway is used; `auto` only does a TCP connect, never a login.
- Never ask the user to pick a GPU type: the picker chooses the smallest allocation that fits the model and `session.agents` (fewest GPUs, then lowest `tier`, then VRAM).
- On hpc, jobs are capped at 3 days (`limits.max_walltime`), and code-on frees the GPU when the last harness session ends (`session.stop_on_exit`) or after `idle_timeout_min`. Don't weaken these defaults without the user asking.

## Cluster fair-use limits (SLURM)

The user set these to keep one session from taking over the shared cluster. Don't loosen them unless they ask.

- **GPUs.** A session uses up to `limits.max_gpus` (default 2) GPUs on one node with tensor parallel. A profile may raise it to 4 if the user really needs it; `config.HARD_MAX_GPUS = 4` can't be exceeded. Counts are 1, 2 or 4, within each GPU type's `max_per_node`, and only when `fit.tp_ok` says the model splits evenly.
- **Model size.** `limits.max_weights_gb` (default 130, hard ceiling `HARD_MAX_WEIGHTS_GB = 160`) refuses bigger models on SLURM: Kimi, GLM-5, DeepSeek, MiniMax, Qwen3-Coder-480B and the like.
- **Agents.** `session.agents` can't go above `limits.max_agents` (4).
- **Formats.** FP4/NVFP4 checkpoints need Blackwell and are refused on the SWC GPUs (`fit.min_compute_cap`).
- **Pull.** `code-on pull` on a SLURM profile always runs the fit check; `--force` and `--no-check` work only for local and ssh profiles.
- **Explain refusals.** A "doesn't fit" message names the reason and the fix (`models.why_no_gpu`).
- **Keep in step.** The README "GPUs and fair use" section, its recommended-model table and the tests in `tests/test_units.py` move together with these limits.
- **Measuring models.** Performance and resource runs for the recommended models follow PLAN §9.1. Each is an HPC command and exceeds the development budgets, so ask first, every time.

## Following SLURM jobs

Every SLURM job code-on submits is followed with `code_on/slurmjobs.py` (`follow` for CPU jobs like `code-on-install` and `code-on-pull`, `parse`/`explain` for session status). The user must always see what a job is waiting for and when it moves to the next phase: a line when the state or pending reason changes (SLURM's reason in plain words plus the raw reason and start estimate), the job's log lines as they appear, and on Ctrl-C how to check or cancel it (`squeue --me`, `scancel <job>`). Keep it to one `squeue` plus one `tail` per poll over the existing connection, never a new login. A new job type uses `follow` too, and new pending reasons go in `explain`. CPU jobs (install, pull) go to every partition in `slurm.cpu_partitions` (default `cpu,cpu_backfill`) that `sinfo` lists, so one unavailable partition doesn't block them; GPU jobs keep the picker's partition. README "Checking SLURM jobs" lists the commands for users; keep it in step.

When the user asks about a stuck job, give them the commands to run themselves on `hpc-gw2` (`squeue --me`, `squeue -j <job> --start`, `sinfo -p <partition> -N -l`, `scancel <job>`). Running any of them yourself is an HPC command, so ask first. Job output the user pastes may show their username: don't repeat it, and don't copy it into the repo or memory.

## Running tests

Use the dev env: `UV_PROJECT_ENVIRONMENT=~/python_envs/code-on uv run pytest -q`. Plain `uv run` creates a `.venv` in the repo. `pyproject.toml` already deselects GPU tests (`-m 'not gpu'`). Don't add `-k "not gpu"`: it also drops every test with "gpu" in its name.

## Tests must not touch the real home

Tests run the CLI with a private `HOME`, and `tests/conftest.py` fails the run if the real `~/python_envs`, `~/.local/bin`, `~/.local/share/uv/tools` or `~/.code-on` changed. Profiles in SSH tests must set every path explicitly (the test sshd logs in as the real user). Never weaken that guard to make a test pass.

## Uninstall must stay complete and exact

`code-on uninstall` (`code_on/uninstall.py`) removes exactly what code-on creates, by name, and nothing else. On the client: config, state and data folders, the credentials file, SSH sockets, and the uv tool. On targets: `code-on-vllm*` and `.code-on-uv` in env_root/env_fallback, `run_dir` (including `pull-*` scripts and logs), and the user's `code-on-*` SLURM jobs (sessions, `code-on-install`, `code-on-pull`). Batch job names must start with `code-on-` (`envbuild.sbatch` asserts it). Whenever you add a new file, folder or job name that code-on creates, update the uninstall plan, its tests and the README "Uninstall" section in the same change. Never make it delete by pattern outside those names, and never touch the user's other envs, env_root itself, model folders or the harnesses' own config.

## Resume point

`PLAN.md`, section "Start here next session".
