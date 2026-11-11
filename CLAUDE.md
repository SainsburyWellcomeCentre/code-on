# code-on: working rules

## HPC commands: always ask first (non-negotiable)

Before running **any** command that touches the HPC (the SWC bastion `ssh.swc.ucl.ac.uk`, `hpc-gw2`, compute nodes, SLURM, `/ceph`, or any SSH/tunnel to them):

1. Stop and ask the user for permission. Do this for every command or batch, even if a similar one was approved earlier.
2. Explain in plain words what the command does, why it's needed, what it changes (if anything) and how many logins or password prompts it causes.
3. Show the exact command, with the username as a placeholder such as `$U`.
4. Wait for an explicit yes. Auto mode, earlier approvals and the plan don't count as permission.

Prefer giving the user the command to run themselves (`! <command>`), since they handle all logins. Keep logins to a minimum, and after a failed login stop and ask rather than retry.

## Credentials

Never ask for the HPC username or password, and never read credential files. Use placeholders, and ask the user to redact the username from any output they share.

## Plain `claude` and `opencode` stay untouched

Run without code-on, `claude` and `opencode` must start in their default configuration. Neither code-on nor agent testing may write to the harnesses' own config or state (`~/.claude/`, `~/.claude.json`, `~/.config/opencode/`, `~/.opencode/`, `~/.local/share/opencode/`), put harness config files into a project, or add harness variables to shell rc files. Set everything per process, pointing at code-on-owned or scratch folders. See PLAN standing rule 10.

## Resume point

`PLAN.md`, section "Start here next session".
