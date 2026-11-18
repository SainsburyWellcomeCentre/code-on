"""SLURM target: submit the watchdog as a batch job, follow it with squeue, tunnel to node:port."""
from __future__ import annotations

import shlex
import time

from .. import slurmjobs
from . import REMOTE, Target, TargetError


def render_sbatch(profile, session: str, run_dir: str, spec_path: str, gpu: dict) -> str:
    sl, lim = profile["slurm"], profile["limits"]
    extra = "\n".join(f"#SBATCH {x}" for x in sl["extra_sbatch"])
    n = min(int(gpu.get("gpus") or 1), lim["max_gpus"])
    # CPUs and memory scale with the GPUs; memory also covers loading the weights (plus 16 GB).
    mem = max(sl["mem_gb"] * n, int(gpu.get("weights_bytes", 0) / 1e9) + 16)
    return (REMOTE / "sbatch.tmpl").read_text().format(
        session=session, partition=gpu["partition"], gres=gpu["gpu_type"], gpus=n,
        cpus=min(sl["cpus"] * n, lim["max_cpus"]), mem_gb=min(mem, lim["max_mem_gb"]),
        walltime=sl["walltime"], sessions=f"{run_dir}/sessions", run_dir=shlex.quote(run_dir),
        python=profile["target"]["python"], spec=shlex.quote(spec_path), extra=extra)


class Slurm(Target):
    # Compute nodes are shared: bind on the node's network and require the per-session API key.
    default_bind = "0.0.0.0"

    def start(self, session: str, spec: dict, api_key: str, *, gpu: dict | None = None) -> dict:
        if not gpu or not gpu.get("gpu_type"):
            raise TargetError("no GPU type chosen for the job")
        path = self.prepare(session, {**spec, "bind": self.bind}, api_key)
        script = render_sbatch(self.profile, session, self.run_dir, path, gpu)
        sfile = f"{self.sessions()}/{session}.sbatch"
        self.write(sfile, script, "700")
        r = self.tr.run(f"sbatch --parsable {shlex.quote(sfile)}", timeout=60)
        if r.returncode != 0:
            raise TargetError(f"sbatch failed: {r.stderr.strip()}")
        job = r.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise TargetError(f"unexpected sbatch output: {r.stdout.strip()!r}")
        return {"job": job, "partition": gpu["partition"], "gpu_type": gpu["gpu_type"], "gpus": int(gpu.get("gpus") or 1)}

    def status(self, session: str, info: dict) -> dict:
        job = info.get("job")
        q = self.tr.run(slurmjobs.query(str(job)), timeout=30)
        j = slurmjobs.parse(q.stdout.strip().splitlines()[0] if q.stdout.strip() else "")
        st = self.read_state(session) or {}
        if j:
            jstate, node = j["state"], j["node"]
            if jstate in ("PENDING", "CONFIGURING"):
                return {"state": "queued", "detail": j["reason"], "start": j["start"],
                        "partition": j["partition"] or info.get("partition", ""), "job": job}
            if not st:
                return {"state": "starting", "host": node, "job": job, "detail": f"running on {node}"}
            return {**st, "job": job, "node": node}
        # Job gone from the queue
        if st.get("state") in ("stopped", "failed"):
            return st
        out = self.tr.run(f"tail -n 20 {shlex.quote(self.sessions())}/{session}.job.out 2>/dev/null").stdout
        return {**st, "state": "failed", "error": f"job {job} ended unexpectedly\n{out}".strip()}

    def address(self, st: dict) -> tuple[str, int]:
        return st["host"], int(st["port"])

    def stop(self, session: str, info: dict) -> None:
        job = info.get("job")
        try:
            self.send(session, {"action": "stop"})
            for _ in range(15):
                st = self.read_state(session) or {}
                if st.get("state") in ("stopped", "failed"):
                    break
                time.sleep(1)
        finally:
            if job:
                self.tr.run(f"scancel {shlex.quote(str(job))} 2>/dev/null; true", timeout=30)
