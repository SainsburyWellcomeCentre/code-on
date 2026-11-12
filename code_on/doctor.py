"""`code-on doctor`: check setup, tools, the login and the target, one line each."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from . import config, credentials, daemon, envbuild, harness, models, paths, transport, ui


class Report:
    def __init__(self):
        self.t = ui.table("", "check", "result")
        self.failed = 0

    def add(self, status: str, check: str, result: str = "") -> None:
        icon = {"ok": "[ok]✓[/]", "warn": "[warn]![/]", "fail": "[err]✗[/]", "skip": "[muted]–[/]"}[status]
        self.failed += status == "fail"
        self.t.add_row(icon, check, ui.redact(result))


def _version(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def run(profile_name: str | None, offline: bool) -> bool:
    rep = Report()
    cfg = config.load_config()
    name = profile_name or cfg["default_profile"]

    # Setup
    if not config.profile_names():
        rep.add("fail", "setup", "no profiles. Run: code-on setup")
        ui.console.print(rep.t)
        return False
    try:
        p = config.load_profile(name)
        rep.add("ok", "profile", f"{name} ({p.kind})")
    except config.ConfigError as e:
        rep.add("fail", "profile", str(e))
        ui.console.print(rep.t)
        return False

    cf = paths.credentials_file()
    if cf.exists():
        try:
            credentials.check_permissions(cf)
            rep.add("ok", "credentials file", "mode 600")
        except credentials.CredentialsError as e:
            rep.add("fail", "credentials file", str(e))
    elif p["access"]["auth"] == "credentials":
        rep.add("fail", "credentials file", f"auth = credentials but {cf} doesn't exist")

    # Local tools
    for h in harness.HARNESSES:
        exe = shutil.which(h)
        rep.add("ok" if exe else "warn", h, _version([exe, "--version"]) if exe else f"not installed. {harness.install_hint(h)}")
    if p.kind != "local":
        v = _version(["ssh", "-V"])
        m = re.search(r"OpenSSH_(\d+)\.(\d+)", v)
        good = m and (int(m.group(1)), int(m.group(2))) >= (8, 4)
        rep.add("ok" if good else ("fail" if p["access"]["auth"] == "credentials" else "warn"), "ssh",
                v + ("" if good else " (credentials mode needs OpenSSH 8.4+)"))

    info = daemon.read_info()
    if info and daemon.ping(info):
        rep.add("ok", "gateway", f"running on 127.0.0.1:{info['port']} for {info['profile']}")
    elif daemon.port_free(int(cfg["gateway_port"])):
        rep.add("ok", "gateway port", f"{cfg['gateway_port']} is free")
    else:
        rep.add("fail", "gateway port", f"{cfg['gateway_port']} is in use by another program; change gateway_port")

    if (w := harness.project_override_warning(Path.cwd())):
        rep.add("warn", "opencode project config", w)

    # Target
    if offline:
        rep.add("skip", "target", "skipped (--offline)")
        ui.console.print(rep.t)
        return rep.failed == 0
    tr = transport.for_profile(p)
    if p.kind != "local":
        if not tr.alive():
            a = p["access"]
            if a["auth"] == "prompt":
                ui.step(f"Logging in to {p.name} {tr.via()} ({tr.login_plan()})")
            try:
                tr.connect(interactive=True)
            except transport.TransportError as e:
                rep.add("fail", "login", str(e))
                ui.console.print(rep.t)
                return False
        route = f" (route = {p['access']['route']})" if p["access"]["jump_hosts"] else ""
        rep.add("ok", "login", " → ".join([*tr.jumps(), p["access"]["host"]]) + route)
    py = p["target"]["python"]
    probe = (f"echo host=$(hostname); echo py=$({py} -c 'import sys;print(sys.version.split()[0])' 2>/dev/null); "
             "for c in nvidia-smi vllm uv sbatch squeue scancel; do echo \"$c=$(command -v $c)\"; done")
    try:
        r = tr.run(probe, timeout=60)
    except transport.TransportError as e:
        rep.add("fail", "target", str(e))
        ui.console.print(rep.t)
        return False
    facts = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    rep.add("ok", "target host", facts.get("host", "?"))
    rep.add("ok" if facts.get("py") else "fail", "python on target", facts.get("py") or f"{py} not found")
    if p["type"] == "slurm":
        for c in ("sbatch", "squeue", "scancel"):
            rep.add("ok" if facts.get(c) else "fail", c, facts.get(c) or "not found on the login host")
    else:
        rep.add("ok" if facts.get("nvidia-smi") else "warn", "nvidia-smi", facts.get("nvidia-smi") or "not found: no GPU?")
    if p["engine"]["name"] == "vllm":
        own = p["engine"]["vllm"]
        if own not in ("", "auto"):  # engine.vllm: a vLLM installed another way
            path = p.expand(own)
            ok = tr.run(f"[ -x {envbuild.remote_path(path)} ] && echo ok").stdout.strip() == "ok"
            e = f"{path} (engine.vllm)" if ok else ""
        kern = ""
        if own in ("", "auto"):
            found = tr.run(envbuild.quick_check(p.env_roots())).stdout.strip()
            e, kern = found.rsplit(" ", 1) if found else ("", "")
        where = e or facts.get("vllm", "")
        hint = "run: code-on engine install" + (f" {p.name}" if profile_name else "")
        rep.add("ok" if where else "warn", "vllm", where or ("not on the login host (fine if the env is built); " if p["type"] == "slurm" else "not found; ") + ("" if where else hint))
        if kern == "kernels-ok":
            rep.add("ok", "kernels", "FlashInfer precompiled kernels installed (or not needed)")
        elif kern == "kernels-missing":
            rep.add("warn", "kernels", "FlashInfer's precompiled kernels are missing, so each engine start compiles "
                                       f"them (a minute or more); {hint}")
    try:
        data = models.scan(p, tr, gpus=p["type"] != "slurm")
        dirs = ", ".join(models.model_dirs(p)) or "none set"
        n = len(data["models"])
        rep.add("ok" if n else "warn", "models", f"{n} found in {dirs}")
        if data["gpus"]:
            g = data["gpus"][0]
            rep.add("ok", "gpu", f"{g['name']}, {ui.human_bytes(g['free'])} free")
    except (RuntimeError, transport.TransportError) as e:
        rep.add("fail", "models", str(e))
    ui.console.print(rep.t)
    return rep.failed == 0
