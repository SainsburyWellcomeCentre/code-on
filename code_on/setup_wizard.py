"""`code-on setup`: write config.toml and the shipped profiles, asking for each default."""
from __future__ import annotations

import os
import shutil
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


def _credentials_file(cfg: dict) -> Path:
    """Ask once where the credentials file lives."""
    cf = paths.credentials_file()
    if not os.environ.get("CODE_ON_CREDENTIALS") and not getattr(_credentials_file, "asked", False):
        _credentials_file.asked = True
        loc = _ask("Credentials file", str(cf), True)
        if loc != str(cf):
            cfg["credentials_file"] = loc
            config.save_config(cfg)
            cf = paths.credentials_file()
    return cf


def _setup_account(account: str, label: str, cfg: dict, interactive: bool) -> None:
    """auth = credentials: make sure one account (e.g. swc, workstation) has a password source."""
    if not interactive:
        if not credentials.has_password(account):
            ui.warn(f"auth = credentials: add [{account}] with password_command to {paths.credentials_file()} (mode 600)")
        return
    cf = _credentials_file(cfg)
    if credentials.has_password(account):
        if _ask(f"The {account} password ({label}) is already set up. Change it?", "no", True, ["no", "yes"]) == "no":
            return
    ui.console.print(f"  [muted]{account} password, for {label}\n"
                     "  command: a command that prints it (keychain, pass, ...); nothing on disk\n"
                     "  store: keep it in the file (mode 600)   later: edit the file yourself[/]")
    how = _ask("How should code-on get it?", "command", True, ["command", "store", "later"])
    have = credentials.section(account)
    if how == "command":
        cmd = _ask("Command", have.get("password_command", ""), True)
        if cmd:
            credentials.save_section(account, {"password_command": cmd, "password": ""})
            ui.ok(f"Saved [{account}] to {cf}")
    elif how == "store":
        pw = Prompt.ask("  Password (hidden)", password=True, console=ui.console)
        if pw:
            credentials.save_section(account, {"password": pw, "password_command": ""})
            ui.ok(f"Saved [{account}] to {cf} (mode 600)")
    else:
        ui.info(f"[muted]Add to {cf} (mode 600):[/] [{account}] password_command = \"...\"")


def run(only: str | None = None, interactive: bool = True) -> None:
    cfg = config.load_config()
    _credentials_file.asked = False  # ask for the file's location at most once per run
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
        account = p["access"]["account"] or "swc"
        _update_profile("hpc", {"access.username": user, "access.auth": auth, "access.account": account,
                                "paths.model_dir": mdir})
        ui.add_redaction(user)
        if auth == "credentials":
            _setup_account(account, "the SWC bastion and hpc-gw2", cfg, interactive)

    if only in (None, "workstation"):
        p = current("workstation")
        ui.console.print("\n[accent]workstation[/] [muted]a GPU machine over SSH, or this one[/]")
        host = _ask("Host (empty = this machine)", p["access"]["host"], interactive)
        values: dict = {"access.host": host, "access.auth": p["access"]["auth"]}
        gateway = ""
        if host:
            values["access.username"] = _ask("Username", p["access"]["username"], interactive)
            values["access.auth"] = _ask("Login", p["access"]["auth"], interactive, list(config.AUTH_METHODS))
            # Off-site, the workstation is usually reached through the hpc profile's bastion.
            hpc_file = paths.profiles_dir() / "hpc.toml"
            hpc = config.deep_merge(config.BASE_PROFILE, config.read_toml(hpc_file)) if hpc_file.exists() else {}
            hpc_jump = (hpc["access"]["jump_hosts"] or [""])[0] if hpc else ""
            have = p["access"]["jump_hosts"]
            ui.console.print("  [muted]On the office network or VPN, code-on connects straight to the host.\n"
                             "  Elsewhere it can go through a gateway (bastion). Empty = never.[/]")
            gateway = _ask("Gateway when off the network", have[0] if have else hpc_jump, interactive)
            values["access.jump_hosts"] = [gateway] if gateway else []
            if gateway:
                hpc_user = hpc["access"]["username"] if hpc else ""
                default_ju = p["access"]["jump_username"] or (hpc_user if hpc_user != values["access.username"] else "")
                values["access.jump_username"] = _ask("Username on the gateway (empty = same as above)", default_ju,
                                                      interactive)
                ui.add_redaction(values["access.jump_username"])
                ui.console.print("  [muted]auto: direct when the host answers, else through the gateway\n"
                                 "  jump: always through the gateway   direct: never[/]")
                route = p["access"]["route"] if have else "auto"
                values["access.route"] = _ask("Route", route, interactive, list(config.ROUTES))
                values["access.jump_account"] = p["access"]["jump_account"] or (
                    hpc["access"]["account"] if hpc and hpc["access"]["account"] else "swc")
                values["access.chain"] = p["access"]["chain"] if p["access"]["chain"] != "direct" else "proxyjump"
        dirs = [d for d in [p["paths"]["model_dir"], *p["paths"]["extra_model_dirs"]] if d]
        if not dirs and not host:
            dirs = _detect_model_dirs()
        answer = _ask("Model folders, comma-separated", ", ".join(dirs), interactive)
        dirs = [d.strip() for d in answer.split(",") if d.strip()]
        values["paths.model_dir"] = dirs[0] if dirs else ""
        values["paths.extra_model_dirs"] = dirs[1:]
        if not host:  # this machine: offer a vLLM that's already installed, instead of a second copy
            found = shutil.which("vllm")
            current = p["engine"]["vllm"]
            if found or current not in ("", "auto"):
                home = str(Path.home())
                path = current if current not in ("", "auto") else found
                shown = "~" + path[len(home):] if path.startswith(home + "/") else path
                ui.console.print(f"  [muted]A vLLM is already installed here: {shown}. Using it avoids building a second\n"
                                 "  copy; code-on's own env (`engine install`) keeps its version separate from yours.[/]")
                keep = current not in ("", "auto") or interactive  # --defaults never adopts one by itself
                use = _ask("Use it for code-on?", "yes" if keep else "no", interactive, ["yes", "no"])
                values["engine.vllm"] = shown if use == "yes" else "auto"
        if host:
            values["access.account"] = p["access"]["account"] or "workstation"
        _update_profile("workstation", values)
        if host and values["access.auth"] == "credentials":
            _setup_account(values["access.account"], f"the workstation {host}", cfg, interactive)
            if gateway:  # usually the swc account, already set up with the hpc profile
                _setup_account(values["access.jump_account"], f"the gateway {gateway}", cfg, interactive)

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
