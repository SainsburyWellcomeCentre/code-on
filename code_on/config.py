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
# credentials_file: empty means the default, ~/.local/share/code-on/credentials.toml
DEFAULT_CONFIG = {"default_profile": "hpc", "gateway_port": 4000, "default_auth": "prompt", "credentials_file": ""}

# Built-in defaults for every profile; a profile file only needs what differs.
BASE_PROFILE: dict[str, Any] = {
    "type": "local",
    "access": {
        "host": "", "port": 0, "jump_hosts": [], "chain": "direct", "username": "",
        "auth": "prompt", "identity_file": "", "ssh_config": "", "ssh_options": [],
    },
    "paths": {"env_root": "~/python_envs", "model_dir": "", "extra_model_dirs": [], "run_dir": "~/.code-on"},
    "target": {"python": "python3", "path_prefix": "", "bind": "", "uv_module": ""},
    "engine": {"name": "vllm", "vllm": "auto", "command": [], "extra_args": [], "prefix": [], "health_path": "/health"},
    "session": {"idle_timeout_min": 30, "max_context": 65536, "min_context": 16384, "max_output_tokens": 8192,
                "switch_on_model_request": True},
    "slurm": {"partition": "auto", "walltime": "8:00:00", "cpus": 8, "mem_gb": 64, "lowp": False,
              "extra_sbatch": [], "gpu_types": [], "min_compute_cap": 8.0},
    "limits": {"max_gpus": 1, "max_cpus": 8, "max_mem_gb": 64, "max_gpu_mem_fraction": 0.92},
}

# Text of the profiles written by `code-on setup`, with comments for hand editing.
HPC_PROFILE = '''\
# code-on profile: SWC HPC. Edit freely, or re-run `code-on setup --profile hpc`.
type = "slurm"

[access]
jump_hosts = ["ssh.swc.ucl.ac.uk"]
host = "hpc-gw2"
chain = "proxyjump"          # proxyjump | proxycommand | direct
username = ""                # stored only on this machine
auth = "prompt"              # prompt | credentials (key login isn't available at SWC)

[paths]
env_root = "/ceph/python_envs/{username}"
model_dir = "/ceph/harris/ai/models"
extra_model_dirs = []
run_dir = "~/.code-on"       # on the cluster; must be visible from the compute nodes

[target]
uv_module = "uv"             # `module load` this for uv; code-on downloads uv into env_root if it can't

[session]
idle_timeout_min = 30        # the job cancels itself after this long without requests
max_context = 65536

[slurm]
partition = "auto"           # auto picks the smallest GPU that fits
walltime = "8:00:00"
cpus = 8
mem_gb = 64
lowp = false                 # allow the preemptible gpu_lowp partition
min_compute_cap = 8.0        # skip older GPUs (no bf16, weak vLLM support)

[limits]
max_gpus = 1
max_cpus = 8
max_mem_gb = 64

# GPU types the picker may request. compute_cap selects the engine build.
[[slurm.gpu_types]]
gres = "nvidia_geforce_rtx_2080"
vram_gb = 8
compute_cap = "7.5"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "quadro_rtx_5000"
vram_gb = 16
compute_cap = "7.5"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "nvidia_rtx_4000_ada_generation"
vram_gb = 20
compute_cap = "8.9"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "a4500"
vram_gb = 20
compute_cap = "8.6"
partitions = ["gpu"]

[[slurm.gpu_types]]
gres = "a100"
vram_gb = 40
compute_cap = "8.0"
partitions = ["gpu", "a100"]

[[slurm.gpu_types]]
gres = "l40s"
vram_gb = 48
compute_cap = "8.9"
partitions = ["gpu", "gpu_lowp"]

[[slurm.gpu_types]]
gres = "h100"
vram_gb = 80
compute_cap = "9.0"
partitions = ["gpu_lowp"]

[[slurm.gpu_types]]
gres = "h200"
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

[paths]
env_root = "~/python_envs"
model_dir = ""
extra_model_dirs = []

[session]
idle_timeout_min = 30
max_context = 65536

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


@dataclass
class Profile:
    name: str
    data: dict = field(default_factory=dict)

    def __getitem__(self, k):
        return self.data[k]

    @property
    def kind(self) -> str:
        """Effective target type: an ssh profile pointing at this machine runs locally."""
        t = self.data["type"]
        if t == "ssh" and not self.data["access"]["jump_hosts"] and self.data["access"]["host"] in _local_addresses():
            return "local"
        return t

    @property
    def username(self) -> str:
        return self.data["access"]["username"]

    def expand(self, s: str) -> str:
        """Fill {username} in path settings."""
        return s.replace("{username}", self.username or "$USER")

    def gpu_types(self) -> list[dict]:
        return self.data["slurm"].get("gpu_types") or []


def validate(p: Profile) -> list[str]:
    d, errs = p.data, []
    if d["type"] not in ("local", "ssh", "slurm"):
        errs.append(f"type must be local, ssh or slurm (got {d['type']!r})")
    a = d["access"]
    if d["type"] in ("ssh", "slurm") and p.kind != "local" and not a["host"]:
        errs.append("access.host is empty")
    if a["chain"] not in ("auto", "proxyjump", "proxycommand", "direct"):
        errs.append(f"access.chain must be proxyjump, proxycommand or direct (got {a['chain']!r})")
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
        if not re.fullmatch(r"(\d+-)?\d{1,2}:\d{2}:\d{2}", s["walltime"]):
            errs.append(f"slurm.walltime must look like 8:00:00 (got {s['walltime']!r})")
    if not 0 < lim["max_gpu_mem_fraction"] <= 1:
        errs.append("limits.max_gpu_mem_fraction must be between 0 and 1")
    return errs


def load_profile(name: str, *, username: str | None = None) -> Profile:
    from . import credentials, ui

    f = paths.profiles_dir() / f"{name}.toml"
    if not f.exists():
        known = ", ".join(profile_names()) or "none yet; run `code-on setup`"
        raise ConfigError(f"no profile named {name!r} (profiles: {known})")
    data = deep_merge(BASE_PROFILE, read_toml(f))
    # credentials file > profile; environment > credentials; flag > environment
    cred = credentials.section(name)
    if cred.get("username"):
        data["access"]["username"] = cred["username"]
    if os.environ.get("CODE_ON_USERNAME"):
        data["access"]["username"] = os.environ["CODE_ON_USERNAME"]
    if username:
        data["access"]["username"] = username
    p = Profile(name, data)
    ui.add_redaction(p.username)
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
