"""Follow a SLURM batch job from the client and say, in plain words, what it's waiting for.

Used by `engine install` and `pull` on SLURM targets (CPU jobs), and by session status for GPU jobs.
One squeue call per poll (plus a tail of the job's log), over the existing connection: no extra logins.
"""
from __future__ import annotations

import re
import shlex
import time

# squeue fields: state | reason | estimated start | time used | nodes | partition
FORMAT = "%T|%r|%S|%M|%N|%P"

# How to check and cancel jobs by hand, shown when the user stops following.
HELP = ("On the cluster: `squeue --me` lists your jobs, `squeue -j {job} --start` shows why it waits, "
        "`scancel {job}` cancels it.")


def cpu_partitions(tr, wanted: list[str]) -> str:
    """The profile's CPU partitions that exist on this cluster, as sbatch's comma list (SLURM starts the job in
    whichever can run it first). Names sinfo doesn't list are dropped, so a partition another cluster lacks
    doesn't fail the submission. If sinfo says nothing, the list is used as it is."""
    r = tr.run("sinfo -h -o %P 2>/dev/null", timeout=30)
    have = {x.strip().rstrip("*") for x in r.stdout.split() if x.strip()}
    keep = [w for w in wanted if w in have] if have else list(wanted)
    return ",".join(keep or wanted[:1])


def query(job: str) -> str:
    return f"squeue -h -j {shlex.quote(str(job))} -o {shlex.quote(FORMAT)} 2>/dev/null"


def parse(line: str) -> dict:
    """One squeue line -> {state, reason, start, used, node, partition}. Empty dict if the job is gone."""
    line = line.strip()
    if not line:
        return {}
    f = (line.split("|") + [""] * 6)[:6]
    start = f[2].strip()
    return {"state": f[0].strip(), "reason": f[1].strip(), "start": "" if start in ("N/A", "Unknown", "") else start,
            "used": f[3].strip(), "node": f[4].strip(), "partition": f[5].strip()}


def explain(reason: str, partition: str = "") -> str:
    """SLURM's pending reason, in plain words."""
    r = (reason or "").strip()
    names = [x for x in (partition or "").split(",") if x]
    part = (f"the {names[0]} partition" if len(names) == 1 else
            f"the {', '.join(names[:-1])} and {names[-1]} partitions" if names else "the partition")
    if r in ("", "None"):
        return "about to start"
    if r == "Priority":
        return "other jobs are ahead of it in the queue"
    if r == "Resources":
        return "it's next in line, waiting for a node with enough free CPUs, memory or GPUs"
    if r.startswith("ReqNodeNotAvail") or "maintenance" in r.lower():
        return (f"the nodes in {part} are unavailable right now (down, drained or reserved for maintenance); "
                f"it starts when they come back")
    if r in ("PartitionDown", "PartitionInactive"):
        return f"{part} {'is' if len(names) < 2 else 'are'} down; it starts when the admins bring it back"
    if r == "PartitionTimeLimit":
        return f"its time limit is longer than {part} allows, so it will never start; cancel it"
    if r in ("PartitionNodeLimit", "PartitionConfig"):
        return f"it asks for more than {part} allows, so it may never start; cancel it"
    if "PerUser" in r or r.startswith(("QOSMax", "AssocMax", "AssocGrp", "QOSGrp")):
        return "you're at a per-user or group limit (jobs, CPUs or GPUs at once); it starts when one of your jobs ends"
    if r.startswith("Dependency"):
        return "it waits for another job to finish"
    if r == "BeginTime":
        return "it's scheduled to start later"
    if r.startswith("JobHeld"):
        return "it's on hold (`scontrol release <job>` releases a hold you set)"
    if r == "launch failed requeued held":
        return "its launch failed and SLURM held it; cancel it and try again"
    return "waiting"


def summary(j: dict) -> str:
    """One line for a job's current state, e.g. for `code-on status`."""
    if not j:
        return "finished"
    s = j["state"]
    if s == "PENDING":
        est = f", SLURM estimates it starts {nice_time(j['start'])}" if j.get("start") else ""
        return f"waiting in the queue: {explain(j['reason'], j.get('partition', ''))}{est}"
    if s == "RUNNING":
        return f"running on {j['node']}" if j.get("node") else "running"
    if s == "CONFIGURING":
        return f"starting on {j['node']}" if j.get("node") else "starting"
    if s == "COMPLETING":
        return "finishing"
    return s.lower()


def nice_time(iso: str) -> str:
    """SLURM's 2026-11-12T14:30:00 -> 'at 14:30' today, else 'on 2026-11-13 at 14:30'."""
    m = re.match(r"(\d{4}-\d\d-\d\d)T(\d\d:\d\d)", iso or "")
    if not m:
        return iso
    day, hm = m.groups()
    return f"at {hm}" if day == time.strftime("%Y-%m-%d") else f"on {day} at {hm}"


# Lines from the job's log worth showing as they appear. uv lists every package as " + name==ver": skip those.
_NOISE = re.compile(r"^\s*[+\-~] \S+==|^\s*$")


def log_lines(chunk: str) -> list[str]:
    """New log text -> lines to show. Progress bars redraw with \\r: keep only the last redraw of each line."""
    out = []
    for raw in chunk.split("\n"):
        line = raw.split("\r")[-1].rstrip()
        if _NOISE.search(line):
            continue
        out.append(line[:200])
    return out


def follow(tr, job: str, label: str, log: str, *, poll: float = 10, extra: str = "", on_poll=None, console=None):
    """Follow `job` until it leaves the queue. Prints a line whenever its state or pending reason changes, and the
    job's new log lines as they appear (the phases). `extra` is a shell command whose output is passed to
    `on_poll(j, extra_output, elapsed)`, which returns the spinner text while the job runs.
    Returns the last job dict seen. KeyboardInterrupt propagates (the job keeps going)."""
    from . import ui
    console = console or ui.console
    seen_lines = 0  # complete lines of the log already shown
    last_key = None
    t0 = time.time()
    t_run = None
    last: dict = {}
    sep = "@@code-on@@"
    with console.status("", spinner="dots", spinner_style="accent") as s:
        while True:
            cmd = (f"{query(job)}; echo {sep}; tail -n +{seen_lines + 1} {shlex.quote(log)} 2>/dev/null | head -n 400"
                   + (f"; echo {sep}; {extra}" if extra else ""))
            r = tr.run(cmd, timeout=60)
            parts = r.stdout.split(sep + "\n")
            j = parse(parts[0].splitlines()[0] if parts[0].strip() else "")
            chunk = parts[1] if len(parts) > 1 else ""
            more = parts[2] if len(parts) > 2 else ""
            if j:
                key = (j["state"], j["reason"] if j["state"] == "PENDING" else "")
                if key != last_key:
                    if j["state"] == "PENDING":
                        ui.step(f"{label} job {job} is waiting in the queue: {explain(j['reason'], j['partition'])}"
                                + (f" [muted](SLURM: {j['reason']})[/]" if j["reason"] not in ("", "None") else ""))
                        if j["start"]:
                            ui.info(f"  [muted]SLURM estimates it starts {nice_time(j['start'])} "
                                    "(a guess that moves as other jobs finish)[/]")
                    elif j["state"] in ("RUNNING", "CONFIGURING") and t_run is None:
                        t_run = time.time()
                        waited = int(t_run - t0)
                        ui.step(f"{label} job {job} started" + (f" on {j['node']}" if j["node"] else "")
                                + (f" after {fmt_secs(waited)} in the queue" if waited >= 20 else ""))
                    elif j["state"] == "COMPLETING":
                        ui.step(f"{label} job {job} is finishing")
                    last_key = key
            if not j and chunk.strip():  # the job is over, so a last line without a newline is complete too
                chunk += "\n"
            if "\n" in chunk:  # only complete lines; a half-written one waits for the next poll
                complete = chunk[:chunk.rfind("\n")]
                seen_lines += complete.count("\n") + 1
                for line in log_lines(complete):
                    console.print(f"  [muted]{ui.redact(line)}[/]", highlight=False)
            if not j:
                return last
            last = j
            elapsed = int(time.time() - (t_run or t0))
            if j["state"] == "PENDING":
                s.update(f"{label} job {job}: queued [muted]{fmt_secs(elapsed)}[/]")
            else:
                text = on_poll(j, more, elapsed) if on_poll else None
                s.update(text or f"{label} job {job}: {summary(j)} [muted]{fmt_secs(elapsed)}[/]")
            time.sleep(poll)


def fmt_secs(n: int) -> str:
    if n < 60:
        return f"{n}s"
    if n < 3600:
        return f"{n // 60}m{n % 60:02d}s"
    return f"{n // 3600}h{(n % 3600) // 60:02d}m"


def final_state(tr, job: str) -> str:
    """How the job ended, from sacct (best effort; '' if accounting isn't available)."""
    r = tr.run(f"sacct -n -X -P -j {shlex.quote(str(job))} -o State,ExitCode 2>/dev/null | head -n 1", timeout=30)
    return r.stdout.strip().replace("|", " exit ")
