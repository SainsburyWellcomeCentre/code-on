"""code-on command line.

    code-on [PROFILE] claude|opencode [-m MODEL] [--no-wait] [harness args...]
    code-on <command> ...   (setup, models, switch, status, down, ...)
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import typer
from rich.prompt import Prompt

from . import config, daemon, harness, models, paths, slurmjobs, transport, ui
from .config import ConfigError

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False, no_args_is_help=False, rich_markup_mode=None,
                  context_settings={"help_option_names": ["-h", "--help"]},
                  help="Use Claude Code and opencode with a model on your own GPUs.")
profile_app = typer.Typer(help="Manage profiles.", no_args_is_help=True)
engine_app = typer.Typer(help="Manage the engine on a target.", no_args_is_help=True)
app.add_typer(profile_app, name="profile")
app.add_typer(engine_app, name="engine")

USAGE = """[bold]code-on[/] [muted]— Claude Code and opencode on your own GPUs[/]

[bold]Start a session[/]
  code-on claude                  default profile, pick a model
  code-on workstation opencode    another profile
  code-on hpc claude -m qwen3-4b  skip the picker

[bold]During a session[/]
  code-on switch [MODEL]          change model (no argument lists them)
  code-on status                  what's running, where, and how busy
  code-on logs [--engine]         gateway or engine log
  code-on down                    stop the model and the gateway

[bold]Setup[/]
  code-on setup                   first run; re-run to change defaults
  code-on doctor [PROFILE]        check everything, including the login
  code-on models [PROFILE]        models on a target and whether they fit
  code-on pull [PROFILE] REPO     download a model from Hugging Face (e.g. Qwen/Qwen3-4B)
  code-on profile list|show|add|remove|use
  code-on auth [PROFILE]          log in again after the connection dropped
  code-on engine install [PROFILE]  build the vLLM env on a target (with precompiled kernels)
  code-on up [PROFILE] -m MODEL   start a model without a harness
  code-on env                     export lines for other tools
  code-on engine remove [PROFILE]   remove the engine env from a target
  code-on uninstall [--target P]  remove code-on (and, with --target, its files on GPU hosts)
"""

ACTIVE = ("queued", "starting", "loading", "switching", "ready")


def fail(msg: str, code: int = 1):
    ui.error(msg)
    raise typer.Exit(code)


def get_profile(name: Optional[str]) -> config.Profile:
    cfg = config.load_config()
    name = name or cfg["default_profile"]
    if not config.profile_names():
        fail("code-on isn't set up yet. Run: code-on setup")
    try:
        return config.load_profile(name)
    except ConfigError as e:
        fail(str(e))


def connect(profile: config.Profile, tr=None):
    """Open the profile's SSH connection on this terminal (prompts appear here)."""
    tr = tr or transport.for_profile(profile)
    if profile.kind == "local" or tr.alive():
        return tr
    a = profile["access"]
    if a["auth"] == "prompt":
        ui.step(f"Logging in to [key]{profile.name}[/] {tr.via()} ({tr.login_plan()})")
    else:
        ui.step(f"Connecting to [key]{profile.name}[/] {tr.via()}")
    try:
        tr.connect(interactive=True)
    except transport.TransportError as e:
        fail(f"{e}\nNot retrying, so the account isn't locked out. Check the profile, then try again.")
    return tr


# ---------- models and picker ----------
def scan(profile: config.Profile, tr, refresh: bool = True) -> dict:
    if not refresh and (c := models.cached(profile.name)):
        return c
    with ui.console.status(f"Looking for models on {profile.name}", spinner="dots"):
        try:
            return models.scan(profile, tr, gpus=profile["type"] != "slurm")
        except (RuntimeError, transport.TransportError) as e:
            fail(str(e))


def model_rows(profile: config.Profile, data: dict) -> list[tuple[models.Model, dict]]:
    rows = [(m, models.fit_for(profile, m, data["gpus"])) for m in data["models"]]
    last = models.last_used(profile.name)
    rows.sort(key=lambda r: (r[0].name != last, not r[1]["fits"], r[0].weights_bytes))
    return rows


def model_table(profile: config.Profile, rows, current: str | None = None, numbered: bool = False):
    t = ui.table(*(["#"] if numbered else []), "model", "size", "type", "context", "", title=None)
    for i, (m, f) in enumerate(rows, 1):
        mark = "[ok]● running[/]" if current == m.name else ""
        if f["fits"]:
            where = f" [muted]{models.gpu_label(f)}[/]" if f.get("gpu_type") else ""
            ctx = ui.human_tokens(f["context"]) + where
        else:
            ctx = "[muted]doesn't fit[/]"
        note = mark or ("" if f["fits"] else f"[muted]{f['reason']}[/]")
        cells = [str(i)] if numbered else []
        name = m.name if f["fits"] else f"[muted]{m.name}[/]"
        t.add_row(*cells, name, ui.human_bytes(m.weights_bytes), m.quant, ctx, note)
    return t


def gpu_line(profile: config.Profile, data: dict) -> str:
    if profile["type"] == "slurm":
        return f"GPU chosen per model from {len(profile.gpu_types())} types in the profile"
    if not data["gpus"]:
        return "no GPU found"
    g = data["gpus"][0]
    return f"{g['name']}, {ui.human_bytes(g['free'])} free of {ui.human_bytes(g['total'])}"


def pick(profile: config.Profile, data: dict, wanted: str | None) -> models.Model:
    if not data["models"]:
        dirs = models.model_dirs(profile)
        if not dirs:
            fail(f"no model folder set for {profile.name}. Set paths.model_dir in the profile.")
        fail(f"no models found on {profile.name} (model folders: {', '.join(dirs)}). "
             f"Download one with: code-on pull {profile.name} <org/name>  (e.g. Qwen/Qwen3-4B)")
    if wanted:
        m = models.find(data["models"], wanted)
        if not m:
            fail(f"no model matching {wanted!r} on {profile.name}. See: code-on models {profile.name}")
        return m
    rows = model_rows(profile, data)
    fitting = [r for r in rows if r[1]["fits"]]
    if not ui.is_tty():
        ui.console.print(model_table(profile, rows))
        fail("no terminal for the picker; pass -m MODEL", 2)
    ui.console.print(f"[bold]Models on {profile.name}[/]  [muted]{gpu_line(profile, data)}[/]")
    ui.console.print(model_table(profile, rows, numbered=True))
    if not fitting:
        fail("none of these fit. Free GPU memory, or raise limits in the profile.")
    choice = Prompt.ask("Model", default="1", console=ui.console)
    if choice.isdigit() and 1 <= int(choice) <= len(rows):
        m, f = rows[int(choice) - 1]
    else:
        m = models.find(data["models"], choice)
        f = models.fit_for(profile, m, data["gpus"]) if m else None
        if not m:
            fail(f"no model matching {choice!r}")
    if not f["fits"]:
        fail(f"{m.name} doesn't fit: {f['reason']}")
    return m


def follow_local(tr, alive_cmd: str, q_dest: str, poll: float, progress) -> None:
    """Follow a background download on a local or SSH target until its process ends."""
    with ui.console.status("", spinner="dots", spinner_style="accent") as s:
        t0 = time.time()
        while True:
            rr = tr.run(f"{alive_cmd}; echo; du -sb {q_dest} 2>/dev/null | cut -f1", timeout=60)
            lines = rr.stdout.split("\n")
            state, got = lines[0].strip(), (lines[1].strip() if len(lines) > 1 else "")
            if not state:
                return
            s.update(progress(int(got) if got.isdigit() else 0, f"{int(time.time() - t0)}s"))
            time.sleep(poll)


# ---------- waiting for the backend ----------
def describe(st: dict) -> str:
    s, model = st.get("state"), st.get("model") or ""
    where = st.get("host") or ""
    if s == "queued":
        why = slurmjobs.explain(st.get("detail") or "", st.get("partition") or "")
        est = f", SLURM estimates it starts {slurmjobs.nice_time(st['start'])}" if st.get("start") else ""
        return f"queued: {why}{est} [muted](job {st.get('job')}, SLURM: {st.get('detail') or '-'})[/]"
    if s == "starting":
        return f"starting {model}" + (f" on {where}" if where else "")
    if s == "loading":
        return f"loading {model}" + (f" on {where}" if where else "") + (f" [muted]{st['detail']}[/]" if st.get("detail") else "")
    if s == "switching":
        return f"switching [muted]{st.get('detail') or ''}[/]"
    if s == "ready":
        return f"ready: {model}" + (f" on {where}" if where else "")
    return s or "?"


def wait_ready(info: dict, label: str = "") -> dict:
    t0 = time.time()
    st = daemon.call(info, "status")
    try:
        with ui.console.status("", spinner="dots", spinner_style="accent") as status:
            while st.get("state") not in ("ready", "failed", "stopped", "idle", "needs-auth"):
                status.update(f"{ui.redact(describe(st))}  [muted]{int(time.time() - t0)}s[/]")
                time.sleep(0.5)
                st = daemon.call(info, "status")
    except KeyboardInterrupt:
        ui.console.print()
        ui.warn("Stopped waiting. The model keeps starting; `code-on status` follows it, `code-on down` cancels it.")
        raise typer.Exit(130)
    if st["state"] != "ready":
        err = st.get("error") or st.get("state")
        fail(f"the backend didn't start: {err}\nMore: code-on logs --engine")
    ui.ok(f"{ui.redact(describe(st))} [muted]· {ui.human_tokens(st['context'])} context · {int(time.time() - t0)}s[/]")
    return st


# ---------- launching a harness ----------
def parse_launch(args: list[str]) -> tuple[Optional[str], str, Optional[str], bool, list[str]]:
    """[PROFILE] HARNESS [-m MODEL] [--no-wait] [harness args...]"""
    names = set(config.profile_names())
    profile = None
    if args and args[0] not in harness.HARNESSES:
        profile, args = args[0], args[1:]
        if profile not in names:
            fail(f"unknown command or profile {profile!r}. Run `code-on --help`.")
    if not args or args[0] not in harness.HARNESSES:
        fail(f"which harness? Use one of: {', '.join(harness.HARNESSES)}")
    name, rest = args[0], args[1:]
    model, wait, extra = None, True, []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--":
            extra += rest[i + 1:]
            break
        if a in ("-m", "--model") and i + 1 < len(rest):
            model = rest[i + 1]
            i += 2
            continue
        if a.startswith("--model="):
            model = a.split("=", 1)[1]
        elif a == "--no-wait":
            wait = False
        else:
            extra.append(a)
        i += 1
    return profile, name, model, wait, extra


def ensure_backend(profile: config.Profile, model: Optional[str], wait: bool) -> tuple[dict, dict]:
    tr = connect(profile)
    try:
        info = daemon.ensure(profile.name)
    except daemon.DaemonError as e:
        fail(str(e))
    st = daemon.call(info, "status")
    if st.get("state") in ACTIVE:
        if model and not models.find([models.Model(st["model"], "", 0)], model):
            data = scan(profile, tr, refresh=False)
            m = pick(profile, data, model)
            ui.step(f"Switching to {m.name}")
            st = daemon.call(info, "switch", {"model": m.name})
        else:
            ui.step(f"Using the running model, {st['model']}")
    else:
        data = scan(profile, tr)
        m = pick(profile, data, model)
        try:
            st = daemon.call(info, "start", {"model": m.name})
        except daemon.DaemonError as e:
            fail(str(e))
    if wait:
        st = wait_ready(info)
    return info, st


def launch(args: list[str]) -> None:
    pname, hname, model, wait, extra = parse_launch(args)
    profile = get_profile(pname)
    if not harness.find_binary(hname):
        fail(f"{hname} isn't installed. {harness.install_hint(hname)}")
    if hname == "opencode" and (w := harness.project_override_warning(Path.cwd())):
        ui.warn(w)
    info, st = ensure_backend(profile, model, wait)
    cur = models.find(models.cached(profile.name)["models"], st["model"]) if st.get("model") else None
    data = models.cached(profile.name)
    fits = {}
    for m in data["models"]:
        f = models.fit_for(profile, m, data["gpus"])
        f["output"] = min(profile["session"]["max_output_tokens"], max(f.get("context", 0) // 4, 1024))
        fits[m.name] = f
    if cur and st.get("context"):
        fits[cur.name] = {**fits.get(cur.name, {}), "fits": True, "context": st["context"],
                          "output": st.get("max_output") or 4096}
    if hname == "claude":
        argv, env = harness.claude(info["port"], info["token"], cur, st.get("context") or 0,
                                   st.get("max_output") or 4096, profile.name, data["models"], fits)
    else:
        argv, env = harness.opencode(info["port"], info["token"], data["models"], fits, cur, profile.name)
    argv = [harness.find_binary(argv[0])] + argv[1:] + extra
    if os.environ.get("CODE_ON_DRY_RUN"):
        import json
        print(json.dumps({"argv": argv, "env": {k: v for k, v in env.items() if k not in os.environ or os.environ[k] != v}}))
        return
    sys.stdout.flush()
    if not profile["session"]["stop_on_exit"]:
        os.execvpe(argv[0], argv, env)  # the model stays up until idle_timeout_min or `code-on down`
    raise typer.Exit(run_harness(profile, argv, env))


def run_harness(profile: config.Profile, argv: list[str], env: dict) -> int:
    """Run the harness as a child, then free the GPU if no other code-on session uses this gateway."""
    import signal
    daemon.register_client(profile.name)
    child = subprocess.Popen(argv, env=env)

    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except ProcessLookupError:
            pass

    old = {s: signal.signal(s, h) for s, h in ((signal.SIGINT, signal.SIG_IGN),  # Ctrl-C belongs to the harness
                                               (signal.SIGTERM, forward), (signal.SIGHUP, forward))}
    try:
        code = child.wait()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        daemon.unregister_client()
    try:
        release(profile)
    except Exception as e:  # never hide the harness's own exit code; the idle timeout is the backstop
        mins = profile["session"]["idle_timeout_min"]
        ui.warn(f"couldn't stop the model ({e}). It stops itself after {mins} min without requests, or run: code-on down")
    return code


def release(profile: config.Profile) -> None:
    """End of a harness session: stop the model and gateway unless another session still uses them."""
    others = daemon.live_clients(profile.name)
    if others:
        ui.info(f"[muted]Model left running for {len(others)} other code-on session{'s' if len(others) > 1 else ''}.[/]")
        return
    info = daemon.read_info()
    if not info or info.get("profile") != profile.name:
        return
    st = daemon.call(info, "status", timeout=30)
    if st.get("state") in ACTIVE and profile.kind != "local":
        tr = transport.for_profile(profile)
        if not tr.alive() and ui.is_tty():
            try:
                connect(profile, tr)  # prompt mode: the terminal is ours again, so the user can log in
            except typer.Exit:
                raise RuntimeError("the SSH connection was closed and logging in again failed") from None
    what = f"cancelling job {st['job']}" if st.get("job") else "stopping the model"
    with ui.console.status(f"Session ended: {what}", spinner="dots"):
        warning = daemon.stop_daemon(info)
    if warning:
        ui.warn(warning)
    elif st.get("state") in ACTIVE:
        ui.ok(f"Session ended: {what.replace('cancelling', 'cancelled').replace('stopping', 'stopped')}, GPU freed")


# ---------- commands ----------
@app.command()
def setup(profile: Optional[str] = typer.Option(None, "--profile", help="Edit one profile only."),
          defaults: bool = typer.Option(False, "--defaults", help="Write the defaults without asking.")):
    """First run: write config and profiles. Re-run any time to change a default."""
    from . import setup_wizard
    try:
        setup_wizard.run(profile, interactive=not defaults and ui.is_tty())
    except ConfigError as e:
        fail(str(e))


@app.command("models")
def models_cmd(profile: Optional[str] = typer.Argument(None),
               cached: bool = typer.Option(False, "--cached", help="Use the last scan, don't connect.")):
    """Models on a target and whether they fit."""
    p = get_profile(profile)
    if cached:
        data = models.cached(p.name) or fail("no saved scan; run without --cached")
    else:
        data = scan(p, connect(p))
    st = {}
    if (info := daemon.read_info()) and info["profile"] == p.name:
        st = daemon.call(info, "status")
    ui.console.print(f"[bold]Models on {p.name}[/]  [muted]{gpu_line(p, data)}[/]")
    if not data["models"]:
        ui.info(f"[muted]None found in: {', '.join(models.model_dirs(p)) or 'no model folders set'}[/]")
        return
    ui.console.print(model_table(p, model_rows(p, data), current=st.get("model") if st.get("state") in ACTIVE else None))


@app.command()
def pull(first: str = typer.Argument(..., metavar="[PROFILE] REPO"),
         second: Optional[str] = typer.Argument(None, hidden=True),
         revision: str = typer.Option("main", "--revision", help="Branch, tag or commit on the Hub."),
         force: bool = typer.Option(False, "--force", help="Download even if it doesn't fit (not on SLURM profiles)."),
         no_check: bool = typer.Option(False, "--no-check", help="Skip the Hub size and fit check (not on SLURM profiles)."),
         dry_run: bool = typer.Option(False, "--dry-run", help="Show the plan, then stop."),
         yes: bool = typer.Option(False, "-y", "--yes", help="Don't ask for confirmation.")):
    """Download a model from the Hugging Face Hub into a profile's model folder.

    Checks first, from this machine, that the repo has safetensors weights and that the model fits
    the profile's GPU. On SLURM the download runs as a short CPU job, and the check can't be skipped:
    a shared cluster gets only models that run on one of its GPUs.
    """
    from . import envbuild, pull as pl, targets
    pname, rtext = (first, second) if second else (None, first)
    p = get_profile(pname)
    if p["type"] == "slurm" and (force or no_check):
        fail(f"{'--force' if force else '--no-check'} isn't allowed for {p.name}: on a shared cluster code-on only "
             "downloads models it has checked will run on one of the profile's GPUs. If the Hub check fails, "
             "set HF_TOKEN here for gated models or check the network.")
    try:
        repo = pl.parse_repo(rtext)
    except pl.PullError as e:
        fail(str(e))
    dirs = models.model_dirs(p)
    if not dirs:
        fail(f"the {p.name} profile has no model folder. Set paths.model_dir (code-on profile edit {p.name}).")
    model_dir = dirs[0]

    files, size, fit = [], 0, None
    if not no_check:
        with ui.console.status(f"Asking the Hugging Face Hub about {repo}", spinner="dots"):
            try:
                info = pl.hub_info(repo, revision)
            except pl.PullError as e:
                fail(str(e))
        want = pl.wanted(info["files"])
        if not pl.weights_bytes(want):
            other = sorted({n.rsplit(".", 1)[-1] for n, _ in info["files"] if n.endswith((".gguf", ".bin", ".pth"))})
            fail(f"{repo} has no safetensors weights" + (f" (it has {', '.join(other)})" if other else "")
                 + ". code-on serves safetensors models with vLLM.")
        files, size = [n for n, _ in want], sum(s for _, s in want)
    tr = connect(p)
    data = scan(p, tr)
    if any(m.name.lower() == repo.lower() for m in data["models"]):
        ui.ok(f"{repo} is already in {p.name}'s model folders")
        ui.info(f"[muted]Use it: code-on {p.name} claude -m {models.Model(repo, '', 0).id}[/]")
        return
    if not no_check:
        from .remote.scan import slim
        m = models.Model(repo, "", pl.weights_bytes(want), slim(info["config"]))
        gpus = [{**g, "free": g["total"]} for g in data["gpus"]]  # whether it fits the card, not what's free now
        fit = models.fit_for(p, m, gpus)
        if not fit["fits"] and not force:
            fail(f"{repo} doesn't fit {p.name}: {fit['reason']}."
                 + ("" if p["type"] == "slurm" else " Pass --force to download it anyway."))

    r = tr.run(pl.probe(model_dir), timeout=60).stdout.split()
    if not r or r[0] != "exists":
        fail(f"the model folder {model_dir} doesn't exist on {p.name}. Create it, or set paths.model_dir.")
    layout, free = (r[1] if len(r) > 1 else "plain"), (int(r[2]) if len(r) > 2 and r[2].isdigit() else 0)
    mode, dest = pl.destination(model_dir, layout, repo)
    if size and free and free < size * 1.05:
        fail(f"not enough space in {model_dir}: {repo} needs {ui.human_bytes(size)}, {ui.human_bytes(free)} free.")

    where = {"local": "on this machine", "ssh": f"on {p['access']['host']}"}.get(p.kind, "as a CPU job on the cluster")
    t = ui.table("", "")
    t.columns[0].style = "muted"
    t.add_row("model", f"{repo} [muted]({revision})[/]")
    t.add_row("download", (f"{ui.human_bytes(size)} in {len(files)} files" if size else "whole repo (not checked)"))
    t.add_row("into", dest + (" [muted](Hugging Face cache)[/]" if mode == "cache" else ""))
    if free:
        t.add_row("free space", ui.human_bytes(free))
    if fit:
        gpu = f" on {models.gpu_label(fit)}" if fit.get("gpu_type") else ""
        t.add_row("fit", (f"[ok]fits[/]{gpu}, up to {ui.human_tokens(fit['context'])} context" if fit["fits"]
                          else f"[warn]doesn't fit[/] ({fit['reason']})"))
    t.add_row("runs", where)
    ui.console.print(t)
    if dry_run:
        return
    if not yes and not typer.confirm("Download it?", default=True):
        raise typer.Exit(1)

    tg = targets.for_profile(p, tr)
    pid_name = f"pull-{time.strftime('%Y%m%d-%H%M%S')}"
    sp, out = f"{tg.sessions()}/{pid_name}.sh", f"{tg.sessions()}/{pid_name}.out"
    tg.write(sp, pl.script(repo, revision, mode, model_dir, files, pl.hf_bindirs(p), f"{tg.sessions()}/{pid_name}.xet"),
             "700")
    if p["type"] == "slurm":
        parts = slurmjobs.cpu_partitions(tr, p["slurm"]["cpu_partitions"])
        tg.write(f"{tg.sessions()}/{pid_name}.sbatch",
                 envbuild.sbatch(sp, out, partition=parts, name="code-on-pull", time="4:00:00"), "700")
        rr = tr.run(f"sbatch --parsable {shlex.quote(tg.sessions() + '/' + pid_name + '.sbatch')}", timeout=60)
        if rr.returncode != 0:
            fail(f"sbatch failed: {rr.stderr.strip()}")
        job = rr.stdout.strip().split(";")[0]
        ui.step(f"Submitted download job {job} (CPU, 4 h max, partition {parts}). "
                "Following it; Ctrl-C stops following, not the job.")
        ui.info(f"  [muted]log on {p.name}: {out}[/]")
    else:
        rr = tr.run(f"nohup setsid bash {shlex.quote(sp)} > {shlex.quote(out)} 2>&1 < /dev/null & echo $!", timeout=30)
        pid = rr.stdout.strip().splitlines()[-1] if rr.stdout.strip() else ""
        if not pid.isdigit():
            fail(f"couldn't start the download: {rr.stderr.strip()}")
        alive_cmd = f"kill -0 {pid} 2>/dev/null && echo running"
    q_dest = envbuild.remote_path(dest)
    poll = 10 if p["type"] == "slurm" else 2

    def progress(have: int, extra: str) -> str:
        frac = f" of {ui.human_bytes(size)} ({min(have / size, 1):.0%})" if size else ""
        return f"downloading {repo}: {ui.human_bytes(have)}{frac} [muted]{extra}[/]"

    if p["type"] == "slurm":
        def on_poll(j, du, elapsed):
            got = du.strip().splitlines()[-1] if du.strip() else ""
            return progress(int(got) if got.isdigit() else 0, f"on {j['node'] or '?'} {slurmjobs.fmt_secs(elapsed)}")
        try:
            slurmjobs.follow(tr, job, "Download", out, poll=poll,
                             extra=f"du -sb {q_dest} 2>/dev/null | cut -f1", on_poll=on_poll)
        except KeyboardInterrupt:
            ui.console.print()
            ui.warn(f"Stopped following. Download job {job} keeps going on {p.name}; its log is {out}. "
                    "Run the same pull again later: it picks up where it is. " + slurmjobs.HELP.format(job=job))
            raise typer.Exit(130)
    else:
        try:
            follow_local(tr, alive_cmd, q_dest, poll, progress)
        except KeyboardInterrupt:
            ui.console.print()
            ui.warn(f"Stopped following. The download keeps going on {p.name}; its log is {out}. "
                    "Run the same pull again later: it picks up where it is, and is instant once everything is there.")
            raise typer.Exit(130)
    tail = tr.run(f"tail -n 15 {shlex.quote(out)} 2>/dev/null").stdout
    if "pull done:" not in tail:
        sys.stdout.write(ui.redact(tail))
        fail(f"the download didn't finish cleanly; see above (log: {out})")
    data = scan(p, tr)
    m = next((m for m in data["models"] if m.name.lower() == repo.lower()), None)
    if not m:
        fail(f"downloaded, but the model scan doesn't see {repo} in {model_dir}. Log: {out}")
    f = models.fit_for(p, m, [{**g, "free": g["total"]} for g in data["gpus"]])
    ui.ok(f"{repo} downloaded ({ui.human_bytes(m.weights_bytes)})"
          + (f", fits with up to {ui.human_tokens(f['context'])} context" if f["fits"] else ""))
    ui.info(f"[muted]Use it: code-on {p.name} claude -m {m.id}[/]")


@app.command()
def up(profile: Optional[str] = typer.Argument(None), model: Optional[str] = typer.Option(None, "-m", "--model"),
       no_wait: bool = typer.Option(False, "--no-wait")):
    """Start a model without a harness (for `code-on env` users)."""
    p = get_profile(profile)
    ensure_backend(p, model, not no_wait)
    ui.info("[muted]Gateway is up. `code-on env` prints the variables for other tools.[/]")


def _running() -> dict:
    info = daemon.read_info()
    if not info or not daemon.ping(info):
        fail("nothing is running. Start with: code-on claude", 1)
    return info


@app.command()
def switch(model: Optional[str] = typer.Argument(None),
           no_wait: bool = typer.Option(False, "--no-wait", help="Return before the new model is ready.")):
    """Change the model during a session. With no argument, list the choices."""
    info = _running()
    p = get_profile(info["profile"])
    st = daemon.call(info, "status")
    data = models.cached(p.name) or {"models": [], "gpus": []}
    if not model:
        ui.console.print(model_table(p, model_rows(p, data), current=st.get("model")))
        ui.info("[muted]Switch with: code-on switch <model>[/]")
        return
    m = models.find(data["models"], model)
    if not m:
        fail(f"no model matching {model!r}. List them with: code-on switch")
    if st.get("model") == m.name and st.get("state") in ACTIVE:
        ui.ok(f"{m.name} is already running")
        return
    try:
        r = daemon.call(info, "switch", {"model": m.name})
    except daemon.DaemonError as e:
        fail(str(e))
    ui.step(f"Switching to [key]{m.name}[/]. The next turn reprocesses the conversation (prefix cache is lost).")
    last, new_ctx = r.get("last_prompt_tokens") or 0, r.get("new_context") or 0
    if last and new_ctx and last > new_ctx:
        ui.warn(f"the conversation (~{ui.human_tokens(last)} tokens) is longer than {m.name}'s context "
                f"({ui.human_tokens(new_ctx)}). Compact it first (/compact).")
    if no_wait or not sys.stdout.isatty():
        return
    wait_ready(info)


@app.command()
def status():
    """What's running, where, and how busy."""
    info = daemon.read_info()
    if not info or not daemon.ping(info):
        ui.info("[muted]Nothing running.[/]")
        return
    st = daemon.call(info, "status")
    t = ui.table("", "")
    t.columns[0].style = "muted"
    t.add_row("profile", st["profile"])
    if st["state"] == "queued":
        t.add_row("state", f"[warn]{describe(st)}[/]")
        t.add_row("", f"[muted]{slurmjobs.HELP.format(job=st.get('job'))} `code-on down` cancels it too.[/]")
    else:
        t.add_row("state", f"[{'ok' if st['state'] == 'ready' else 'warn'}]{st['state']}[/]"
                  + (f" [muted]{st['detail']}[/]" if st.get("detail") else ""))
    if st.get("model"):
        t.add_row("model", f"{st['model']} [muted]as {st['served_name']}[/]")
    if st.get("host"):
        t.add_row("host", st["host"] + (f" [muted]job {st['job']}, {models.gpu_label(st)}[/]" if st.get("job") else ""))
    if st.get("context"):
        util = f", gpu util {st['gpu_util']}" if st.get("gpu_util") else ""
        t.add_row("context", f"{ui.human_tokens(st['context'])} [muted](max output {ui.human_tokens(st['max_output'])}{util})[/]")
    s = st.get("stats") or {}
    t.add_row("traffic", f"{s.get('requests', 0)} requests, {ui.human_tokens(s.get('prompt_tokens'))} in, "
                         f"{ui.human_tokens(s.get('completion_tokens'))} out")
    if st.get("last_request"):
        t.add_row("last request", f"{int(time.time() - st['last_request'])}s ago")
    t.add_row("gateway", f"http://127.0.0.1:{info['port']}")
    if st.get("error"):
        t.add_row("error", f"[err]{ui.redact(st['error'].splitlines()[0])}[/]")
    ui.console.print(t)


@app.command()
def down(keep_gateway: bool = typer.Option(False, "--keep-gateway", help="Stop the model but keep the gateway.")):
    """Stop the model (cancels the job on SLURM) and the gateway."""
    info = daemon.read_info()
    if info:
        # Stopping a remote model needs the connection; in prompt mode only the user can reopen it.
        try:
            p = config.load_profile(info["profile"])
            if p.kind != "local" and daemon.call(info, "status").get("state") in ACTIVE:
                connect(p)
        except (ConfigError, daemon.DaemonError):
            pass
    warning = None
    if info:
        with ui.console.status("Stopping", spinner="dots"):
            if keep_gateway:
                daemon.call(info, "stop", {})
            else:
                warning = daemon.stop_daemon(info)
        if warning:
            ui.warn(warning)
    closed = []
    if not keep_gateway:  # then close SSH connections kept open by doctor or auth
        closed = _close_ssh_connections()
    if info:
        ui.ok("Stopped" + (" the model" if keep_gateway else ""))
    else:
        ui.info("[muted]Nothing running.[/]" + (f" Closed the connection to {', '.join(closed)}." if closed else ""))


def _close_ssh_connections() -> list[str]:
    closed = []
    for sock in paths.ssh_control_dir().glob("*.sock"):
        r = subprocess.run(["ssh", "-o", f"ControlPath={sock}", "-O", "exit", "x"], capture_output=True)
        if r.returncode == 0:
            closed.append(sock.stem)
    return closed


@app.command()
def uninstall(target: list[str] = typer.Option([], "--target", metavar="PROFILE",
                                               help="Also remove code-on's engine env, files and jobs on this "
                                                    "profile's GPU host (may log in). Repeat it, or use 'all'."),
              keep_config: bool = typer.Option(False, "--keep-config",
                                               help="Keep settings, profiles and credentials, e.g. to reinstall."),
              keep_program: bool = typer.Option(False, "--keep-program", help="Don't run `uv tool uninstall code-on`."),
              dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be removed, then stop."),
              yes: bool = typer.Option(False, "-y", "--yes", help="Don't ask for confirmation.")):
    """Remove code-on cleanly: everything it created on this machine and, with --target, on GPU hosts."""
    from . import uninstall as un
    names = config.profile_names() if "all" in target else target
    profiles = []
    for n in names:
        try:
            profiles.append(config.load_profile(n))
        except ConfigError as e:
            fail(str(e))

    # Look first, delete nothing yet. Targets come before local files: logging in needs the credentials.
    plans, conns = {}, {}
    for p in profiles:
        try:
            conns[p.name] = connect(p)
            plans[p.name] = un.target(p, conns[p.name], apply=False)
        except (RuntimeError, transport.TransportError) as e:
            fail(f"can't check {p.name}: {e}")
    items = un.local_paths(keep_config)
    program = not keep_program and un.tool_install()

    ui.console.print("[bold]code-on uninstall[/]" + ("  [muted](dry run)[/]" if dry_run else ""))
    for p in profiles:
        where = "this machine" if p.kind == "local" else " → ".join([*conns[p.name].jumps(), p["access"]["host"]])
        ui.console.print(f"\n[accent]{p.name}[/] [muted]GPU host: {ui.redact(where)}[/]")
        for line in plans[p.name] or ["nothing of code-on's there"]:
            ui.info(f"  {line}")
    ui.console.print("\n[accent]this machine[/]")
    for line in un.describe_local(items) or ["nothing left"]:
        ui.info(f"  {line}")
    if program:
        ui.info("  the code-on program  [muted]uv tool uninstall code-on[/]")
    elif not keep_program:
        ui.info("  [muted]the program wasn't installed with `uv tool`; remove it the way you installed it[/]")
    ui.console.print("\n[muted]Not touched: your own claude and opencode config, model folders, and other envs in env_root.[/]")
    others = [n for n in config.profile_names() if n not in {p.name for p in profiles}]
    if others:
        ui.console.print(f"[muted]Engine envs on {', '.join(others)} stay. Add --target NAME (or --target all) to remove them.[/]")
    if dry_run:
        return
    if not yes and not typer.confirm("\nRemove all of this?"):
        raise typer.Exit(1)

    info = daemon.read_info()
    if info:
        with ui.console.status("Stopping the model and the gateway", spinner="dots"):
            if (w := daemon.stop_daemon(info)):
                ui.warn(w)
    for p in profiles:
        try:
            for line in un.target(p, conns[p.name], apply=True):
                ui.info(f"  [muted]{p.name}:[/] {line}")
        except (RuntimeError, transport.TransportError) as e:
            ui.warn(f"{p.name}: {e}. Nothing on this machine has been removed yet; fix it and run uninstall again.")
            raise typer.Exit(1)
    _close_ssh_connections()
    un.remove_local(items)
    ui.ok("Removed code-on's files from this machine" + (" (kept settings and credentials)" if keep_config else ""))
    if program:
        if un.remove_program():
            ui.ok("Uninstalled the code-on program")
        else:
            ui.warn("couldn't run `uv tool uninstall code-on`; run it yourself")


@app.command()
def logs(engine: bool = typer.Option(False, "--engine", help="Engine log from the target."),
         lines: int = typer.Option(60, "-n")):
    """Gateway log, or the engine log with --engine."""
    if engine:
        import json
        try:
            saved = json.loads((paths.state_dir() / "backend.json").read_text())
        except (OSError, ValueError):
            fail("no backend has run yet")
        p = get_profile(saved["profile"])
        from . import targets
        tr = transport.for_profile(p)
        if p.kind != "local" and not tr.alive():
            fail(f"not connected to {p.name}. Run: code-on auth {p.name}")
        t = targets.for_profile(p, tr)
        sys.stdout.write(ui.redact(t.engine_log(saved["session"], lines)))
        return
    f = daemon.log_file()
    if not f.exists():
        fail("no log yet")
    sys.stdout.write("".join(f.read_text().splitlines(keepends=True)[-lines:]))


@app.command()
def env(shell: bool = typer.Option(True, hidden=True)):
    """Print export lines so other tools can use the running gateway."""
    info = _running()
    st = daemon.call(info, "status")
    cur = models.find((models.cached(info["profile"]) or {"models": []})["models"], st.get("model") or "") \
        if st.get("model") else None
    for k, v in harness.generic_env(info["port"], info["token"], cur).items():
        print(f"export {k}={shlex.quote(v)}")


@app.command()
def auth(profile: Optional[str] = typer.Argument(None)):
    """Log in again (prompts appear here) and reconnect the gateway."""
    p = get_profile(profile)
    if p.kind == "local":
        ui.ok(f"{p.name} is this machine; no login needed")
        return
    tr = transport.for_profile(p)
    if tr.alive():
        ui.ok(f"Already connected to {p.name}")
    else:
        connect(p, tr)
        ui.ok(f"Connected to {p.name}")
    info = daemon.read_info()
    if info and info["profile"] == p.name and daemon.ping(info):
        daemon.call(info, "reconnect", {})


@app.command()
def doctor(profile: Optional[str] = typer.Argument(None),
           offline: bool = typer.Option(False, "--offline", help="Skip checks that log in to the target.")):
    """Check setup, tools, the login and the target."""
    from . import doctor as doc
    ok = doc.run(profile, offline)
    raise typer.Exit(0 if ok else 1)


# ---------- profiles ----------
@profile_app.command("list")
def profile_list():
    """List profiles."""
    cfg = config.load_config()
    names = config.profile_names()
    if not names:
        fail("no profiles yet. Run: code-on setup")
    t = ui.table("", "profile", "type", "host")
    for n in names:
        try:
            p = config.load_profile(n)
            a = p["access"]
            host = " → ".join([*a["jump_hosts"], a["host"]]) if p.kind != "local" else "this machine"
            if p.kind != "local" and a["jump_hosts"] and a["route"] != "jump":
                host += f"  [muted](route {a['route']})[/]"
            t.add_row("[accent]*[/]" if n == cfg["default_profile"] else "", n, p.kind, host)
        except ConfigError as e:
            t.add_row("", n, "[err]invalid[/]", str(e))
    ui.console.print(t)


@profile_app.command("show")
def profile_show(name: Optional[str] = typer.Argument(None)):
    """Print a profile's file."""
    p = get_profile(name)
    f = paths.profiles_dir() / f"{p.name}.toml"
    ui.console.print(f"[muted]{f}[/]")
    sys.stdout.write(ui.redact(f.read_text()))


@profile_app.command("add")
def profile_add(name: str, like: str = typer.Option("workstation", "--like", help="hpc or workstation")):
    """Create a profile from a shipped one, then edit the file."""
    f = paths.profiles_dir() / f"{name}.toml"
    if f.exists():
        fail(f"{name!r} already exists: {f}")
    if like not in config.SHIPPED:
        fail("--like must be hpc or workstation")
    text = config.SHIPPED[like].replace(f"profile: {'SWC HPC' if like == 'hpc' else 'your workstation'}", f"profile: {name}")
    kind = "slurm" if like == "hpc" else "ssh"
    text = config.set_toml_value(text, "access.auth", config.auth_for(kind, config.load_config()["default_auth"]))
    paths.ensure_private(paths.config_dir())
    paths.ensure_private(f.parent)
    f.write_text(text)
    f.chmod(0o600)
    ui.ok(f"Created {f}")
    ui.info("[muted]Edit it, then check it with:[/] code-on doctor " + name)


@profile_app.command("edit")
def profile_edit(name: Optional[str] = typer.Argument(None)):
    """Open a profile in $EDITOR."""
    p = get_profile(name)
    f = paths.profiles_dir() / f"{p.name}.toml"
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
    os.execvp(editor, [editor, str(f)])


@profile_app.command("remove")
def profile_remove(name: str, yes: bool = typer.Option(False, "-y", "--yes")):
    """Delete a profile."""
    f = paths.profiles_dir() / f"{name}.toml"
    if not f.exists():
        fail(f"no profile named {name!r}")
    if not yes and not typer.confirm(f"Delete {f}?"):
        raise typer.Exit(1)
    f.unlink()
    ui.ok(f"Removed {name}")


@profile_app.command("use")
def profile_use(name: str):
    """Make a profile the default."""
    if name not in config.profile_names():
        fail(f"no profile named {name!r}")
    cfg = config.load_config()
    cfg["default_profile"] = name
    config.save_config(cfg)
    ui.ok(f"Default profile: {name}")


# ---------- engine ----------
@engine_app.command("install")
def engine_install(profile: Optional[str] = typer.Argument(None),
                   package: str = typer.Option("vllm", "--package", help="Package spec, e.g. vllm==0.28.0."),
                   upgrade: bool = typer.Option(False, "--upgrade", help="Rebuild even if an env already works."),
                   no_kernels: bool = typer.Option(False, "--no-kernels",
                                                   help="Skip FlashInfer's precompiled kernels (the engine then compiles them at startup).")):
    """Build your vLLM env on a target with uv, unless one is already there.

    Goes in env_root if that folder exists (on hpc /ceph/python_envs/<username>), else in env_fallback
    (~/python_envs). One env works on every GPU type, so this needs no GPU. Also adds FlashInfer's
    precompiled kernels (FlashInfer's installer), to a new env or to an existing one that lacks them,
    so engines don't compile them at startup.
    """
    from . import envbuild, targets
    p = get_profile(profile)
    roots = p.env_roots()
    tr = connect(p)
    own = p["engine"]["vllm"]
    if p["engine"]["name"] == "vllm" and own not in ("", "auto"):  # the profile uses a vLLM installed another way
        path = p.expand(own)
        r = tr.run(f"[ -x {envbuild.remote_path(path)} ] && echo ok")
        if r.stdout.strip() != "ok":
            fail(f"engine.vllm in the {p.name} profile points at {path}, which isn't there. "
                 f'Fix the path, or set engine.vllm = "auto" to use code-on\'s own env.')
        ui.ok(f"{p.name} uses the vLLM at {path} (engine.vllm); nothing to install")
        ui.info(f"[muted]code-on doesn't change a vLLM it didn't install. If that vLLM's startup log says FlashInfer's "
                f"precompiled kernels are missing, run `{path} download-kernels` yourself on a machine with a GPU "
                f"(older vLLM versions don't have that command; a current one does).[/]")
        ui.info(f'[muted]For code-on\'s own env instead, set engine.vllm = "auto" in the profile and run this again.[/]')
        return
    script = envbuild.script(roots[0], roots[-1], package, uv_module=p["target"]["uv_module"], upgrade=upgrade,
                             kernels=not no_kernels)
    adding = False
    if not upgrade:  # a quick look first, so an existing env never costs a build or a SLURM job
        found = tr.run(envbuild.quick_check(roots)).stdout.strip()
        if found:
            exe, kern = found.rsplit(" ", 1)
            if kern == "kernels-ok" or no_kernels:
                ui.ok(f"Engine already installed on {p.name}: {exe}")
                ui.info("[muted]Rebuild with: code-on engine install " + p.name + " --upgrade[/]")
                return
            ui.step(f"Engine already installed on {p.name} ({exe}); adding FlashInfer's precompiled kernels "
                    "so it doesn't compile them at startup (skip with --no-kernels)")
            adding = True
    if p["type"] != "slurm":
        if not adding:
            ui.step(f"Installing {package} on {p.name} (in {roots[0]} if it exists, else {roots[-1]})")
        r = tr.run("bash -s", input=script, timeout=3600)
        sys.stdout.write(ui.redact(r.stdout[-3000:]))
        if r.returncode != 0:
            fail(ui.redact(r.stderr.strip()[-2000:]))
        ui.ok("Engine ready")
        return
    t = targets.for_profile(p, tr)
    t.install()
    sp, out = f"{t.sessions()}/install.sh", f"{t.sessions()}/install.out"
    t.write(sp, script, "700")
    parts = slurmjobs.cpu_partitions(tr, p["slurm"]["cpu_partitions"])
    t.write(f"{t.sessions()}/install.sbatch", envbuild.sbatch(sp, out, partition=parts), "700")
    r = tr.run(f"sbatch --parsable {shlex.quote(t.sessions() + '/install.sbatch')}")
    if r.returncode != 0:
        fail(f"sbatch failed: {r.stderr.strip()}")
    job = r.stdout.strip().split(";")[0]
    ui.step(f"Submitted install job {job} (CPU, 1 h max, partition {parts}). "
            "Following it; Ctrl-C stops following, not the job.")
    ui.info(f"  [muted]log on {p.name}: {out}[/]")
    try:
        slurmjobs.follow(tr, job, "Install", out)
    except KeyboardInterrupt:
        ui.console.print()
        ui.warn(f"Stopped following. Install job {job} keeps going on {p.name}; its log is {out}. "
                f"Running `code-on engine install {p.name}` again once it's done is instant. "
                + slurmjobs.HELP.format(job=job))
        raise typer.Exit(130)
    tail = tr.run(f"tail -n 20 {shlex.quote(out)}").stdout
    if "vllm ready:" in tail:
        ui.ok("Engine ready")
    else:
        sys.stdout.write(ui.redact(tail))
        how = slurmjobs.final_state(tr, job)
        fail(f"the install job didn't finish cleanly{f' ({how})' if how else ''}; see the output above (log: {out})")


@engine_app.command("remove")
def engine_remove(profile: Optional[str] = typer.Argument(None),
                  dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be removed, then stop."),
                  yes: bool = typer.Option(False, "-y", "--yes", help="Don't ask for confirmation.")):
    """Remove the engine env code-on built on a target (code-on-vllm*, .code-on-uv). Nothing else."""
    from . import uninstall as un
    p = get_profile(profile)
    tr = connect(p)
    try:
        lines = un.target(p, tr, apply=False, full=False)
    except (RuntimeError, transport.TransportError) as e:
        fail(str(e))
    if not lines:
        ui.info(f"[muted]No code-on engine env on {p.name}.[/]")
        return
    for line in lines:
        ui.info(f"  {line}")
    if dry_run:
        return
    info = daemon.read_info()
    if info and info.get("profile") == p.name and daemon.call(info, "status").get("state") in ACTIVE:
        fail("a model is running from this env. Run `code-on down` first.")
    if not yes and not typer.confirm("Remove it?"):
        raise typer.Exit(1)
    for line in un.target(p, tr, apply=True, full=False):
        ui.info(f"  {line}")
    ui.ok(f"Engine env removed from {p.name}. `code-on engine install {p.name}` builds it again.")


# ---------- entry ----------
def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_askpass":
        from . import askpass
        sys.exit(askpass.main(argv[1:]))
    if argv and argv[0] == "_daemon":
        daemon.run(argv[1], int(argv[2]))
        return
    if not argv or argv[0] in ("-h", "--help", "help"):
        ui.console.print(USAGE)
        return
    if argv[0] in ("--version", "-V"):
        from . import __version__
        print(f"code-on {__version__}")
        return
    commands = {c.name or c.callback.__name__.replace("_", "-") for c in app.registered_commands}
    commands |= {"profile", "engine"}
    if argv[0] in commands:
        try:
            app(argv, prog_name="code-on")
        except (ConfigError, daemon.DaemonError, transport.TransportError) as e:
            ui.error(str(e))
            sys.exit(1)
        return
    try:
        launch(argv)
    except typer.Exit as e:
        sys.exit(e.exit_code)
    except (ConfigError, daemon.DaemonError, transport.TransportError) as e:
        ui.error(str(e))
        sys.exit(1)
