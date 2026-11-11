"""`code-on setup`: write config.toml and the shipped profiles, asking for each default."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from rich.prompt import Prompt

from . import config, paths, ui


def _detect_model_dirs() -> list[str]:
    cands = [os.environ.get("HF_HOME", ""), "~/.cache/huggingface"]
    out = []
    for c in cands:
        if c and Path(c).expanduser().is_dir() and c not in out:
            out.append(c)
    return out


def _ask(label: str, default: str, interactive: bool, choices: list[str] | None = None) -> str:
    if not interactive:
        return default
    return Prompt.ask(f"  {label}", default=default, choices=choices, show_choices=bool(choices),
                      show_default=bool(default), console=ui.console)


def _update_profile(name: str, values: dict) -> Path:
    f = paths.profiles_dir() / f"{name}.toml"
    if not f.exists():
        return config.write_shipped_profile(name, values)
    text = f.read_text()
    for k, v in values.items():
        text = config.set_toml_value(text, k, v)
    f.write_text(text)
    return f


def run(only: str | None = None, interactive: bool = True) -> None:
    cfg = config.load_config()
    existing = set(config.profile_names())
    ui.console.print(f"[bold]code-on setup[/]  [muted]{paths.config_dir()}[/]")
    if interactive:
        ui.console.print("[muted]Press Enter to keep a value. Everything can be changed later.[/]\n")

    if only is None:
        cfg["default_profile"] = _ask("Default profile", cfg["default_profile"], interactive)
        cfg["gateway_port"] = int(_ask("Gateway port", str(cfg["gateway_port"]), interactive))
        config.save_config(cfg)

    def current(name: str) -> dict:
        if name in existing:
            return config.deep_merge(config.BASE_PROFILE, config.read_toml(paths.profiles_dir() / f"{name}.toml"))
        return config.deep_merge(config.BASE_PROFILE, tomllib.loads(config.SHIPPED[name]))

    if only in (None, "hpc"):
        p = current("hpc")
        ui.console.print("\n[accent]hpc[/] [muted]SLURM cluster through the SWC bastion[/]")
        user = _ask("Username (kept on this machine only)", p["access"]["username"], interactive)
        auth = _ask("Login", p["access"]["auth"], interactive, ["prompt", "credentials"])
        mdir = _ask("Model folder", p["paths"]["model_dir"], interactive)
        _update_profile("hpc", {"access.username": user, "access.auth": auth, "paths.model_dir": mdir})
        ui.add_redaction(user)

    if only in (None, "workstation"):
        p = current("workstation")
        ui.console.print("\n[accent]workstation[/] [muted]a GPU machine over SSH, or this one[/]")
        host = _ask("Host (empty = this machine)", p["access"]["host"], interactive)
        values: dict = {"access.host": host}
        if host:
            values["access.username"] = _ask("Username", p["access"]["username"], interactive)
            values["access.auth"] = _ask("Login", p["access"]["auth"], interactive, ["prompt", "credentials", "key"])
        dirs = [d for d in [p["paths"]["model_dir"], *p["paths"]["extra_model_dirs"]] if d]
        if not dirs and not host:
            dirs = _detect_model_dirs()
        answer = _ask("Model folders, comma-separated", ", ".join(dirs), interactive)
        dirs = [d.strip() for d in answer.split(",") if d.strip()]
        values["paths.model_dir"] = dirs[0] if dirs else ""
        values["paths.extra_model_dirs"] = dirs[1:]
        _update_profile("workstation", values)

    if only and only not in ("hpc", "workstation"):
        f = paths.profiles_dir() / f"{only}.toml"
        if not f.exists():
            raise config.ConfigError(f"no profile named {only!r}. Create it with `code-on profile add {only}`.")
        ui.info(f"Edit {f} by hand; setup only knows the shipped profiles.")
        return

    ui.console.print()
    ui.ok(f"Saved to {paths.config_dir()}")
    if interactive and only is None:
        ui.console.print("[muted]Next: [/]code-on doctor[muted], then [/]code-on claude")
