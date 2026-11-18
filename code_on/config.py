"""config.toml and profiles.

Precedence for any value: flag > environment > credentials file > profile > built-in default.
"""
from __future__ import annotations

import copy
import os
import re
import socket
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomli_w

from . import paths

AUTH_METHODS = ("prompt", "credentials", "key")
ROUTES = ("auto", "jump", "direct")
# credentials_file: empty means the default, ~/.local/share/code-on/credentials.toml
DEFAULT_CONFIG = {"default_profile": "hpc", "gateway_port": 4000, "default_auth": "prompt", "credentials_file": ""}

# Fair-use ceilings no profile can raise. A job uses at most HARD_MAX_GPUS GPUs (default limit 2), and
# a model's weights can't exceed HARD_MAX_WEIGHTS_GB (default limit 130): bigger models (Kimi, GLM-5,
# DeepSeek, Qwen3-Coder-480B) need most of a shared node and are refused on SLURM.
HARD_MAX_GPUS = 4
HARD_MAX_WEIGHTS_GB = 160

# Built-in defaults for every profile; a profile file only needs what differs.
BASE_PROFILE: dict[str, Any] = {
    "type": "local",
    "access": {
        "host": "", "port": 0, "jump_hosts": [], "chain": "direct", "route": "jump", "username": "",
        "jump_username": "", "account": "", "jump_account": "", "auth": "prompt", "identity_file": "", "ssh_config": "", "ssh_options": [],
    },
    "paths": {"env_root": "~/python_envs", "env_fallback": "~/python_envs", "model_dir": "", "extra_model_dirs": [], "run_dir": "~/.code-on"},
    "target": {"python": "python3", "path_prefix": "", "bind": "", "uv_module": ""},
    "engine": {"name": "vllm", "vllm": "auto", "command": [], "extra_args": [], "prefix": [], "health_path": "/health"},
    "session": {"idle_timeout_min": 30, "max_context": 65536, "min_context": 16384, "max_output_tokens": 8192,
                "switch_on_model_request": True, "agents": 1, "stop_on_exit": True},
    "slurm": {"partition": "auto", "walltime": "3-00:00:00", "cpus": 8, "mem_gb": 64, "lowp": False,
              "extra_sbatch": [], "gpu_types": [], "min_compute_cap": 8.0,
              "cpu_partitions": ["cpu", "cpu_backfill"]},
    "limits": {"max_gpus": 2, "max_cpus": 32, "max_mem_gb": 256, "max_gpu_mem_fraction": 0.92,
               "max_walltime": "3-00:00:00", "max_agents": 4, "max_weights_gb": 130},
}

# Text of the profiles written by `code-on setup`, with comments for hand editing.
HPC_PROFILE = '''\
# code-on profile: SWC HPC. Edit freely, or re-run `code-on setup --profile hpc`.
type = "slurm"

[access]
jump_hosts = ["ssh.swc.ucl.ac.uk"]
host = "hpc-gw2"
chain = "proxyjump"          # proxyjump | proxycommand
route = "jump"               # jump: always through jump_hosts | auto: straight to host when it answers | direct
username = ""                # your SWC username, stored only on this machine
auth = "prompt"              # prompt | credentials (key login isn't available at SWC)
account = "swc"              # credentials.toml entry with the password; the bastion uses the same one

[paths]
env_root = "/ceph/python_envs/{username}"   # your engine env, on the fast partition (used if the folder exists)
env_fallback = "~/python_envs"   # used when env_root doesn't exist; a vLLM env is several GB
model_dir = "/ceph/harris/ai/models"
extra_model_dirs = []
run_dir = "~/.code-on"       # on the cluster; must be visible from the compute nodes

[target]
uv_module = "uv"             # `module load` this for uv; code-on downloads uv into env_root if it can't

[session]
idle_timeout_min = 30        # the job cancels itself after this long without requests
stop_on_exit = true          # cancel the job when your last claude/opencode session ends
max_context = 65536
agents = 1                   # agents working at once (at most limits.max_agents); each gets a full context

[slurm]
partition = "auto"           # auto picks the least capable GPU that fits (see tier below)
walltime = "3-00:00:00"      # job length; can't exceed limits.max_walltime
cpus = 8                     # per GPU; a 2-GPU job asks for twice this (up to limits.max_cpus)
mem_gb = 64                  # per GPU, and at least the model's size plus 16 GB (up to limits.max_mem_gb)
lowp = false                 # allow the preemptible gpu_lowp partition
min_compute_cap = 8.0        # skip older GPUs (no bf16, weak vLLM support)
cpu_partitions = ["cpu", "cpu_backfill"]   # for install and pull jobs; SLURM uses whichever can start first

[limits]
max_gpus = 2                 # GPUs one job may use (tensor parallel); 4 at most, only if you really need it
max_weights_gb = 130         # refuse bigger models; they'd take over a shared node (160 at most)
max_cpus = 32
max_mem_gb = 256
max_walltime = "3-00:00:00"  # fair use: raise it here only if you really need longer jobs
max_agents = 4               # fair use: session.agents can't go above this

# GPU types the picker may request. It takes the fewest GPUs that fit, then the lowest tier, then
# the smallest VRAM, so scarce high-end cards (a100, h100, h200) are used only when a model needs them.
# max_per_node: the most GPUs of this type on one node (a multi-GPU job must fit on one node).
[[slurm.gpu_types]]
gres = "nvidia_geforce_rtx_2080"
max_per_node = 1
tier = 1
vram_gb = 8
compute_cap = "7.5"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "quadro_rtx_5000"
max_per_node = 2
tier = 1
vram_gb = 16
compute_cap = "7.5"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "nvidia_rtx_4000_ada_generation"
max_per_node = 1
tier = 1
vram_gb = 20
compute_cap = "8.9"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "a4500"
max_per_node = 3
tier = 1
vram_gb = 20
compute_cap = "8.6"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "a100"
max_per_node = 4
tier = 3
vram_gb = 40
compute_cap = "8.0"
partitions = ["gpu", "a100"]

[[slurm.gpu_types]]
gres = "l40s"
max_per_node = 8
tier = 2
vram_gb = 48
compute_cap = "8.9"
partitions = ["gpu", "gpu_lowp"]

[[slurm.gpu_types]]
gres = "h100"
max_per_node = 8
tier = 4
vram_gb = 80
compute_cap = "9.0"
partitions = ["gpu_lowp"]

[[slurm.gpu_types]]
gres = "h200"
max_per_node = 8
tier = 4
vram_gb = 141
compute_cap = "9.0"
partitions = ["gpu_lowp"]
'''

WORKSTATION_PROFILE = '''\
# code-on profile: your workstation. Leave host empty when this machine is the workstation.
type = "ssh"

[access]
host = ""                    # IP or hostname; empty means this machine
username = ""
auth = "prompt"              # prompt | credentials | key
account = "workstation"      # credentials.toml entry with this machine's password
# Off the institute network, reach the workstation through a gateway (bastion). With route = "auto",
# code-on goes straight to host when it answers on its SSH port (office network or VPN) and uses
# jump_hosts otherwise.
jump_hosts = []              # e.g. the hpc profile's bastion; empty = always direct
jump_username = ""           # your username on the gateway (SWC), if different from username
jump_account = "swc"         # credentials.toml entry for the gateway: the same account as the hpc profile
chain = "proxyjump"          # how to go through the gateway: proxyjump | proxycommand
route = "auto"               # auto | jump (always through the gateway) | direct (never)

[paths]
env_root = "~/python_envs"   # where `code-on engine install` puts the engine env
model_dir = ""
extra_model_dirs = []

[session]
idle_timeout_min = 30
stop_on_exit = true          # stop the model when your last claude/opencode session ends
max_context = 65536
agents = 1

[limits]
max_gpu_mem_fraction = 0.92
'''

SHIPPED = {"hpc": HPC_PROFILE, "workstation": WORKSTATION_PROFILE}


class ConfigError(Exception):
    pass


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_toml(p: Path) -> dict:
    try:
        with open(p, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{p}: {e}") from None


def write_toml(p: Path, data: dict, mode: int = 0o600) -> None:
    paths.ensure_private(p.parent)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "wb") as f:
        tomli_w.dump(data, f)
    os.replace(tmp, p)


def load_config() -> dict:
    cfg = deep_merge(DEFAULT_CONFIG, read_toml(paths.config_dir() / "config.toml"))
    if os.environ.get("CODE_ON_PROFILE"):
        cfg["default_profile"] = os.environ["CODE_ON_PROFILE"]
    if os.environ.get("CODE_ON_PORT"):
        cfg["gateway_port"] = int(os.environ["CODE_ON_PORT"])
    if cfg["default_auth"] not in AUTH_METHODS:
        raise ConfigError(f"config.toml: default_auth must be one of {', '.join(AUTH_METHODS)} (got {cfg['default_auth']!r})")
    return cfg


def auth_for(kind: str, wanted: str) -> str:
    """The login method a new profile gets: the user's default, unless the target can't use it."""
    if kind == "slurm" and wanted == "key":
        return "prompt"  # the shipped hpc profile is SWC, where key login isn't available
    return wanted


def save_config(cfg: dict) -> None:
    write_toml(paths.config_dir() / "config.toml", cfg, 0o644)


def profile_names() -> list[str]:
    d = paths.profiles_dir()
    return sorted(p.stem for p in d.glob("*.toml")) if d.is_dir() else []


def _local_addresses() -> set[str]:
    names = {"", "localhost", "127.0.0.1", "::1", socket.gethostname(), socket.getfqdn()}
    try:
        names.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None))
    except OSError:
        pass
    return names


_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@dataclass
class Profile:
    name: str
    data: dict = field(default_factory=dict)

    def __getitem__(self, k):
        return self.data[k]

    @property
    def kind(self) -> str:
        """Effective target type: an ssh profile pointing at this machine runs locally."""
        t, a = self.data["type"], self.data["access"]
        host = a["host"]
        # This machine's own name or address means local, even when the profile also has a gateway
        # for use from elsewhere. "localhost" behind a jump host is the jump host's localhost.
        if t == "ssh" and host in _local_addresses() and (not a["jump_hosts"] or host not in _LOOPBACK):
            return "local"
        return t

    @property
    def username(self) -> str:
        return self.data["access"]["username"]

    @property
    def jump_username(self) -> str:
        """Username on the jump hosts: its own setting, else the profile's username."""
        return self.data["access"]["jump_username"] or self.username

    @property
    def account(self) -> str:
        """credentials.toml entry for the profile's own host (default: the profile's name)."""
        return self.data["access"]["account"] or self.name

    @property
    def jump_account(self) -> str:
        """credentials.toml entry for the jump hosts (default: the same account as the host)."""
        return self.data["access"]["jump_account"] or self.account

    def env_roots(self) -> list[str]:
        """Where the engine env is looked for: env_root, then env_fallback."""
        roots = [self.expand(self.data["paths"]["env_root"])]
        if (f := self.data["paths"]["env_fallback"]) and self.expand(f) not in roots:
            roots.append(self.expand(f))
        return roots

    def expand(self, s: str) -> str:
        """Fill {username} in path settings."""
        return s.replace("{username}", self.username or "$USER")

    def gpu_types(self) -> list[dict]:
        """The profile's GPU types. Keys an older profile lacks (e.g. max_per_node) come from the shipped
        hpc profile when the gres matches, else safe defaults (one GPU per node)."""
        shipped = shipped_gpu_types()
        out = []
        for g in self.data["slurm"].get("gpu_types") or []:
            out.append({"max_per_node": 1, **shipped.get(g.get("gres"), {}), **g})
        return out


def shipped_gpu_types() -> dict[str, dict]:
    return {g["gres"]: g for g in tomllib.loads(HPC_PROFILE.replace("{username}", "u"))["slurm"]["gpu_types"]}


def validate(p: Profile) -> list[str]:
    d, errs = p.data, []
    if d["type"] not in ("local", "ssh", "slurm"):
        errs.append(f"type must be local, ssh or slurm (got {d['type']!r})")
    a = d["access"]
    if d["type"] in ("ssh", "slurm") and p.kind != "local" and not a["host"]:
        errs.append("access.host is empty")
    if a["chain"] not in ("auto", "proxyjump", "proxycommand", "direct"):
        errs.append(f"access.chain must be proxyjump, proxycommand or direct (got {a['chain']!r})")
    if a["route"] not in ROUTES:
        errs.append(f"access.route must be auto, jump or direct (got {a['route']!r})")
    if a["auth"] not in ("prompt", "credentials", "key"):
        errs.append(f"access.auth must be prompt, credentials or key (got {a['auth']!r})")
    if d["engine"]["name"] not in ("vllm", "custom"):
        errs.append(f"engine.name must be vllm or custom (got {d['engine']['name']!r})")
    if d["engine"]["name"] == "custom" and not d["engine"]["command"]:
        errs.append("engine.command is required for a custom engine")
    lim, s = d["limits"], d["slurm"]
    if d["type"] == "slurm":
        if s["cpus"] > lim["max_cpus"]:
            errs.append(f"slurm.cpus ({s['cpus']}) is over limits.max_cpus ({lim['max_cpus']})")
        if s["mem_gb"] > lim["max_mem_gb"]:
            errs.append(f"slurm.mem_gb ({s['mem_gb']}) is over limits.max_mem_gb ({lim['max_mem_gb']})")
        wall, cap = walltime_minutes(s["walltime"]), walltime_minutes(lim["max_walltime"])
        if wall is None:
            errs.append(f"slurm.walltime must look like 8:00:00 or 3-00:00:00 (got {s['walltime']!r})")
        elif cap is None:
            errs.append(f"limits.max_walltime must look like 3-00:00:00 (got {lim['max_walltime']!r})")
        elif wall > cap:
            errs.append(f"slurm.walltime ({s['walltime']}) is over limits.max_walltime ({lim['max_walltime']}); "
                        "raise limits.max_walltime in the profile if you really need longer jobs")
    cp = s["cpu_partitions"]
    if not isinstance(cp, list) or not cp or not all(isinstance(x, str) and x.strip() and "," not in x for x in cp):
        errs.append('slurm.cpu_partitions must be a list of partition names, e.g. ["cpu", "cpu_backfill"]')
    ag, cap = d["session"]["agents"], lim["max_agents"]
    if not isinstance(ag, int) or ag < 1:
        errs.append("session.agents must be a whole number, 1 or more")
    elif not isinstance(cap, int) or cap < 1:
        errs.append("limits.max_agents must be a whole number, 1 or more")
    elif ag > cap:
        errs.append(f"session.agents ({ag}) is over limits.max_agents ({cap}); each agent reserves a full context "
                    "on the GPU, so more agents push the job onto scarcer cards")
    mg = lim["max_gpus"]
    if not isinstance(mg, int) or not 1 <= mg <= HARD_MAX_GPUS:
        errs.append(f"limits.max_gpus must be 1 to {HARD_MAX_GPUS} (got {mg!r}); code-on never asks for more "
                    f"than {HARD_MAX_GPUS} GPUs for one session")
    mw = lim["max_weights_gb"]
    if not isinstance(mw, (int, float)) or not 0 < mw <= HARD_MAX_WEIGHTS_GB:
        errs.append(f"limits.max_weights_gb must be above 0 and at most {HARD_MAX_WEIGHTS_GB} (got {mw!r}); "
                    "larger models would take over a shared node")
    if not 0 < lim["max_gpu_mem_fraction"] <= 1:
        errs.append("limits.max_gpu_mem_fraction must be between 0 and 1")
    return errs


def walltime_minutes(s: str) -> int | None:
    """SLURM time ("8:00:00", "3-00:00:00", "3-12:00") in minutes, or None if it doesn't parse."""
    m = re.fullmatch(r"(?:(\d+)-)?(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?", str(s).strip())
    if not m:
        return None
    days, hours, mins, secs = (int(x) if x else 0 for x in m.groups())
    if not m.group(1) and m.group(4) is None:  # "8:00" without days is minutes:seconds in SLURM; keep it strict
        return None
    return days * 1440 + hours * 60 + mins + (1 if secs else 0)


def load_profile(name: str, *, username: str | None = None) -> Profile:
    from . import credentials, ui

    f = paths.profiles_dir() / f"{name}.toml"
    if not f.exists():
        known = ", ".join(profile_names()) or "none yet; run `code-on setup`"
        raise ConfigError(f"no profile named {name!r} (profiles: {known})")
    data = deep_merge(BASE_PROFILE, read_toml(f))
    a = data["access"]
    # Older credentials files have one section per profile; use it when the named account is missing.
    if a["account"] and not credentials.section(a["account"]) and credentials.section(name):
        a["account"] = name
    # credentials file > profile; environment > credentials; flag > environment
    account = a["account"] or name
    jump_account = a["jump_account"] or account
    if (u := credentials.section(account).get("username")):
        a["username"] = u
    if jump_account != account and (u := credentials.section(jump_account).get("username")):
        a["jump_username"] = u
    if os.environ.get("CODE_ON_ROUTE"):
        data["access"]["route"] = os.environ["CODE_ON_ROUTE"]
    if os.environ.get("CODE_ON_USERNAME"):
        data["access"]["username"] = os.environ["CODE_ON_USERNAME"]
    if username:
        data["access"]["username"] = username
    p = Profile(name, data)
    ui.add_redaction(p.username)
    ui.add_redaction(p.jump_username)
    if (errs := validate(p)):
        raise ConfigError(f"profile {name!r}: " + "; ".join(errs))
    return p


def write_shipped_profile(name: str, overrides: dict | None = None) -> Path:
    """Write a shipped profile, keeping its comments, with simple key overrides applied."""
    text = SHIPPED[name]
    for dotted, value in (overrides or {}).items():
        text = set_toml_value(text, dotted, value)
    f = paths.profiles_dir() / f"{name}.toml"
    paths.ensure_private(paths.config_dir())
    paths.ensure_private(f.parent)
    f.write_text(text)
    f.chmod(0o600)
    return f


def set_toml_value(text: str, dotted: str, value: Any) -> str:
    """Replace `key = ...` inside `[section]` in commented TOML, adding it if missing."""
    section, key = dotted.rsplit(".", 1) if "." in dotted else ("", dotted)
    if isinstance(value, list):  # keep arrays on one line, so a trailing comment stays readable
        rendered = "[" + ", ".join(tomli_w.dumps({"v": x}).split("=", 1)[1].strip() for x in value) + "]"
    else:
        rendered = tomli_w.dumps({"v": value}).split("=", 1)[1].strip()
    lines, cur, done = text.splitlines(), "", False
    out = []
    for line in lines:
        m = re.match(r"\s*\[([^\[\]]+)\]\s*$", line)
        if m:
            if cur == section and not done:
                out.append(f"{key} = {rendered}")
                done = True
            cur = m.group(1).strip()
        elif cur == section and not done and re.match(rf"\s*{re.escape(key)}\s*=", line):
            new = f"{key} = {rendered}"
            if " #" in line:
                new = new.ljust(28) + " # " + line.split(" #", 1)[1].strip()
            out.append(new)
            done = True
            continue
        out.append(line)
    if not done:
        if cur != section:
            out.append(f"\n[{section}]")
        out.append(f"{key} = {rendered}")
    return "\n".join(out) + "\n"


def save_profile_data(name: str, data: dict) -> Path:
    f = paths.profiles_dir() / f"{name}.toml"
    write_toml(f, data)
    return f
