"""`code-on setup`: write config.toml and the shipped profiles, asking for each default."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from rich.prompt import Prompt

from . import config, credentials, paths, ui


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


def _setup_credentials(profile: str, cfg: dict, interactive: bool) -> None:
    """auth = credentials: choose where the file lives and how the password is found."""
    cf = paths.credentials_file()
    if not interactive:
        if not credentials.section(profile):
            ui.warn(f"auth = credentials for {profile}: add a [{profile}] section to {cf} (mode 600)")
        return
    if not os.environ.get("CODE_ON_CREDENTIALS"):
        loc = _ask("Credentials file", str(cf), True)
        if loc != str(cf):
            cfg["credentials_file"] = loc
            config.save_config(cfg)
            cf = paths.credentials_file()
    have = credentials.section(profile)
    if have.get("password") or have.get("password_command"):
        if _ask(f"A password for {profile} is already set up. Change it?", "no", True, ["no", "yes"]) == "no":
            return
    ui.console.print("  [muted]command: a command that prints the password (keychain, pass, ...); nothing on disk\n"
                     "  store: keep the password in the file (mode 600)\n  later: edit the file yourself[/]")
    how = _ask("How should code-on get the password?", "command", True, ["command", "store", "later"])
    if how == "command":
        cmd = _ask("Command", have.get("password_command", ""), True)
        if cmd:
            credentials.save_section(profile, {"password_command": cmd, "password": ""})
            ui.ok(f"Saved to {cf}")
    elif how == "store":
        pw = Prompt.ask("  Password (hidden)", password=True, console=ui.console)
        if pw:
            credentials.save_section(profile, {"password": pw, "password_command": ""})
            ui.ok(f"Saved to {cf} (mode 600)")
    else:
        ui.info(f"[muted]Add to {cf} (mode 600):[/] [{profile}] password_command = \"...\"")


def run(only: str | None = None, interactive: bool = True) -> None:
    cfg = config.load_config()
    existing = set(config.profile_names())
    ui.console.print(f"[bold]code-on setup[/]  [muted]{paths.config_dir()}[/]")
    if interactive:
        ui.console.print("[muted]Press Enter to keep a value. Everything can be changed later.[/]\n")

    if only is None:
        cfg["default_profile"] = _ask("Default profile", cfg["default_profile"], interactive)
        cfg["gateway_port"] = int(_ask("Gateway port", str(cfg["gateway_port"]), interactive))
        cfg["default_auth"] = _ask("Default login method for new profiles", cfg["default_auth"], interactive,
                                   list(config.AUTH_METHODS))
        config.save_config(cfg)

    def current(name: str) -> dict:
        if name in existing:
            return config.deep_merge(config.BASE_PROFILE, config.read_toml(paths.profiles_dir() / f"{name}.toml"))
        d = config.deep_merge(config.BASE_PROFILE, tomllib.loads(config.SHIPPED[name]))
        d["access"]["auth"] = config.auth_for(d["type"], cfg["default_auth"])
        return d

    if only in (None, "hpc"):
        p = current("hpc")
        ui.console.print("\n[accent]hpc[/] [muted]SLURM cluster through the SWC bastion[/]")
        user = _ask("Username (kept on this machine only)", p["access"]["username"], interactive)
        auth = _ask("Login", p["access"]["auth"], interactive, ["prompt", "credentials"])
        mdir = _ask("Model folder", p["paths"]["model_dir"], interactive)
        _update_profile("hpc", {"access.username": user, "access.auth": auth, "paths.model_dir": mdir})
        ui.add_redaction(user)
        if auth == "credentials":
            _setup_credentials("hpc", cfg, interactive)

    if only in (None, "workstation"):
        p = current("workstation")
        ui.console.print("\n[accent]workstation[/] [muted]a GPU machine over SSH, or this one[/]")
        host = _ask("Host (empty = this machine)", p["access"]["host"], interactive)
        values: dict = {"access.host": host, "access.auth": p["access"]["auth"]}
        if host:
            values["access.username"] = _ask("Username", p["access"]["username"], interactive)
            values["access.auth"] = _ask("Login", p["access"]["auth"], interactive, list(config.AUTH_METHODS))
        dirs = [d for d in [p["paths"]["model_dir"], *p["paths"]["extra_model_dirs"]] if d]
        if not dirs and not host:
            dirs = _detect_model_dirs()
        answer = _ask("Model folders, comma-separated", ", ".join(dirs), interactive)
        dirs = [d.strip() for d in answer.split(",") if d.strip()]
        values["paths.model_dir"] = dirs[0] if dirs else ""
        values["paths.extra_model_dirs"] = dirs[1:]
        _update_profile("workstation", values)
        if host and values["access.auth"] == "credentials":
            _setup_credentials("workstation", cfg, interactive)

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
