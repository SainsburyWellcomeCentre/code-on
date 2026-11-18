"""code-on watchdog. Runs on the target (standard library only).

usage: python3 watchdog.py <spec.json>

Starts the engine, sizes its context for the GPU it finds, reports state to
<run_dir>/sessions/<session>.state.json, applies switch/stop commands from
<session>.cmd.json, and stops everything after idle_timeout_min without requests.
Inside a SLURM job, exiting ends the job.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit  # noqa: E402  (shipped next to this file)

POLL = float(os.environ.get("CODE_ON_WATCHDOG_POLL", "1"))
IDLE_POLL = float(os.environ.get("CODE_ON_IDLE_POLL", "15"))


def now():
    return time.time()


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def free_port(host, prefer=None):
    for port in ([prefer] if prefer else []) + [0]:
        s = socket.socket()
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("no free port")


def gpu_info(count=1):
    """The first `count` visible GPUs as one: the smallest total and the least free memory among them.
    SLURM limits the visible GPUs to the job's own."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free,compute_cap",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        rows = [[p.strip() for p in line.split(",")] for line in out.strip().splitlines() if line.strip()]
        rows = rows[:max(int(count or 1), 1)]
        if not rows or len(rows) < count:
            return None
        return {"total": min(int(float(r[0])) for r in rows) * 1024 * 1024,
                "free": min(int(float(r[1])) for r in rows) * 1024 * 1024, "compute_cap": rows[0][2],
                "count": len(rows)}
    except Exception:
        return None


# What a loading engine is doing, from its log (vLLM's wording). Checked against the last lines; the
# latest stage found wins. Each entry: (substring, label). A label may use {n} for "done/total".
STAGES = [
    ("non-default args", "starting vLLM"),
    ("Initializing a V1 LLM engine", "setting up the engine"),
    ("Loading safetensors checkpoint shards", "loading weights{n}"),
    ("Loading weights took", "weights loaded"),
    ("Starting torch.compile", "compiling the model (torch.compile, cached after the first start)"),
    ("Compiling a graph", "compiling the model (torch.compile, cached after the first start)"),
    ("profiling/warmup run", "warming up"),
    ("flashinfer.jit: Building JIT module",
     "compiling FlashInfer kernels (slow; `code-on engine install` adds precompiled ones)"),
    ("Capturing CUDA graphs", "capturing CUDA graphs{n}"),
    ("GPU KV cache size", "allocating the KV cache"),
    ("Autotuning process starts", "tuning kernels"),
    ("init engine", "starting the API server"),
    ("Starting vLLM server", "starting the API server"),
]


def stage_from_log(text):
    """The latest loading stage in an engine log excerpt, or None."""
    lines = text.replace("\r", "\n").splitlines()
    for line in reversed(lines):
        for key, label in reversed(STAGES):
            if key in line:
                n = ""
                if "{n}" in label:
                    tail = line.split(key, 1)[1]
                    for part in reversed(tail.split("|")):
                        part = part.strip().split(" ")[0]
                        if "/" in part and part.replace("/", "").isdigit():
                            n = " " + part
                            break
                return label.replace("{n}", n)
    return None


class Watchdog:
    def __init__(self, spec_path):
        with open(spec_path) as f:
            self.spec = json.load(f)
        s = self.spec
        self.dir = os.path.join(os.path.expanduser(s["run_dir"]), "sessions")
        os.makedirs(self.dir, exist_ok=True)
        base = os.path.join(self.dir, s["session"])
        self.state_path, self.cmd_path, self.log_path = base + ".state.json", base + ".cmd.json", base + ".engine.log"
        with open(os.path.expanduser(s["api_key_file"])) as f:
            self.api_key = f.read().strip()
        self.proc = None
        self.port = None
        self.state = {"session": s["session"], "state": "starting",
                      "host": os.environ.get("CODE_ON_NODE_HOST") or socket.gethostname(),
                      "pid": os.getpid(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "log": self.log_path,
                      "cmd_id": 0, "started": now()}
        self.ready = False
        self.last_activity = now()
        self.last_counter = None
        self.metrics_ok = None
        self.stopping = False

    # ---------- state ----------
    def write(self, **kw):
        self.state.update(kw, updated=now())
        atomic_write(self.state_path, self.state)

    def log(self, msg):
        with open(self.log_path, "a") as f:
            f.write("[code-on %s] %s\n" % (time.strftime("%H:%M:%S"), msg))

    def log_end(self, size=65536):
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - size))
                return f.read().decode(errors="replace")
        except OSError:
            return ""

    def tail(self, n=25):
        try:
            with open(self.log_path, errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""

    # ---------- engine ----------
    def resolve_bin(self, engine):
        # A vLLM set in engine.vllm may be written as ~/...; expand it here, on the target.
        argv = [os.path.expanduser(a) if a.startswith("~/") else a for a in engine["argv"]]
        idx = next((i for i, a in enumerate(argv) if a.startswith("auto:")), None)
        if idx is not None:
            tool = argv[idx][5:]
            # env_root first (the fast partition on hpc), then env_fallback. One env serves every GPU
            # type. `code-on-vllm` links to the current dated build, and the engine's scripts point
            # into that build, so a later install never changes a running engine.
            roots = [os.path.expanduser(r) for r in (engine.get("env_roots") or [engine.get("env_root") or ""]) if r]
            cands = [os.path.join(r, "code-on-%s" % tool, "bin", tool) for r in roots]
            found = next((c for c in cands if os.access(c, os.X_OK)), None) or shutil.which(tool)
            if not found:
                raise RuntimeError("%s not found on %s. Run `code-on engine install`." % (tool, socket.gethostname()))
            argv[idx] = found
        return argv

    def start_engine(self, model, engine):
        f = self.spec["fit"]
        n = int(f.get("gpus") or 1)
        gpu = gpu_info(n)
        if n > 1 and not gpu and not f.get("fixed_context"):
            raise RuntimeError("the job should have %d GPUs, but nvidia-smi shows fewer" % n)
        if f.get("fixed_context") or not gpu:
            ctx, util = f.get("fixed_context") or f["max_context"], f.get("fixed_gpu_util") or 0.0
        else:
            p = fit.plan(model["weights_bytes"], model["kv_per_token"], gpu["total"], gpu["free"],
                         mem_fraction=f["mem_fraction"], max_context=f["max_context"],
                         min_context=f["min_context"], model_max=model.get("model_max"), agents=f.get("agents", 1),
                         gpus=n, shards=max(1, min(n, model.get("kv_heads") or n)))
            if not p["fits"]:
                raise RuntimeError("%s doesn't fit this GPU: %s" % (model["name"], p["reason"]))
            ctx, util = p["context"], p["gpu_util"]
        bind = self.spec.get("bind", "127.0.0.1")
        self.port = free_port(bind, self.port)
        values = {"model_path": model["path"], "served_name": model["served_name"], "host": bind,
                  "port": str(self.port), "max_model_len": str(ctx), "gpu_util": "%.2f" % util}
        argv = [a.format(**values) for a in self.resolve_bin(engine)]
        env = dict(os.environ)
        env.update(engine.get("env") or {})
        env["VLLM_API_KEY"] = self.api_key
        self.log("starting %s on port %d, context %d, gpu util %.2f" % (model["name"], self.port, ctx, util))
        self.log("command: " + " ".join(argv))
        logf = open(self.log_path, "a")
        self.proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     env=env, start_new_session=True)
        logf.close()
        self.ready, self.metrics_ok, self.last_counter = False, None, None
        self.last_activity = now()
        self.write(state="loading", model=model["name"], served_name=model["served_name"], port=self.port,
                   bind=bind, context=ctx, gpu_util=util, engine_pid=self.proc.pid, error=None,
                   engine_started=now(), detail="starting the engine")

    def stop_engine(self):
        if not self.proc or self.proc.poll() is not None:
            self.proc = None
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=10)
        self.log("engine stopped")
        self.proc = None

    def http(self, path, timeout=3):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path),
                                     headers={"Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")

    def check_health(self):
        try:
            status, _ = self.http(self.spec["engine"].get("health_path") or "/health")
            return status == 200
        except Exception:
            return False

    def activity_counter(self):
        """(requests finished, requests in flight) from the engine's Prometheus metrics (vLLM names)."""
        try:
            _, text = self.http("/metrics", timeout=5)
        except Exception:
            return None
        done = active = 0.0
        seen = False
        for line in text.splitlines():
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name in ("vllm:request_success_total", "vllm:num_requests_running", "vllm:num_requests_waiting"):
                try:
                    v = float(line.rsplit(" ", 1)[1])
                except ValueError:
                    continue
                seen = True
                if name == "vllm:request_success_total":
                    done += v
                else:
                    active += v
        return (done, active) if seen else None

    # ---------- loop ----------
    def handle_cmd(self):
        try:
            with open(self.cmd_path) as f:
                cmd = json.load(f)
        except (OSError, ValueError):
            return
        if cmd.get("id", 0) <= self.state["cmd_id"]:
            return
        self.write(cmd_id=cmd["id"])
        if cmd.get("action") == "stop":
            self.log("stop requested")
            self.shutdown("stopped")
        elif cmd.get("action") == "switch":
            self.log("switching to %s" % cmd["model"]["name"])
            self.stop_engine()
            if cmd.get("engine"):
                self.spec["engine"] = cmd["engine"]
            self.spec["model"] = cmd["model"]
            self.write(state="starting", model=cmd["model"]["name"], detail=None)
            try:
                self.start_engine(cmd["model"], self.spec["engine"])
            except Exception as e:
                self.log("switch failed: %s" % e)
                self.write(state="failed", error=str(e))

    def shutdown(self, final="stopped", error=None):
        if self.stopping:
            return
        self.stopping = True
        self.stop_engine()
        self.write(state=final, error=error)
        sys.exit(0)

    def run(self):
        signal.signal(signal.SIGTERM, lambda *a: self.shutdown("stopped"))
        signal.signal(signal.SIGINT, lambda *a: self.shutdown("stopped"))
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        if os.path.exists(self.cmd_path):  # stale commands from an earlier session
            try:
                with open(self.cmd_path) as f:
                    self.state["cmd_id"] = json.load(f).get("id", 0)
            except (OSError, ValueError):
                pass
        try:
            self.start_engine(self.spec["model"], self.spec["engine"])
        except Exception as e:
            self.log("start failed: %s" % e)
            self.write(state="failed", error=str(e))
        idle_limit = self.spec.get("idle_timeout_min", 30) * 60
        next_idle = now() + IDLE_POLL
        while True:
            time.sleep(POLL)
            self.handle_cmd()
            if self.state["state"] == "failed":
                if idle_limit and now() - self.last_activity > idle_limit:
                    self.shutdown("stopped", "idle after failure")
                continue
            if self.proc and self.proc.poll() is not None:
                code = self.proc.returncode
                self.proc = None
                self.write(state="failed", error="engine exited with code %s\n%s" % (code, self.tail()))
                self.last_activity = now()
                continue
            if not self.ready:
                if self.check_health():
                    self.ready = True
                    self.last_activity = now()
                    self.write(state="ready", ready_at=now(), detail=None)
                else:
                    st = stage_from_log(self.log_end())
                    if st and st != self.state.get("detail"):
                        self.write(detail=st)
                continue
            if idle_limit and now() >= next_idle:
                next_idle = now() + IDLE_POLL
                c = self.activity_counter()
                if c is None:
                    if self.metrics_ok is None:
                        self.log("engine has no request metrics; idle shutdown disabled")
                    self.metrics_ok = False
                else:
                    self.metrics_ok = True
                    if c[1] > 0 or c[0] != self.last_counter:
                        self.last_counter = c[0]
                        self.last_activity = now()
                    elif now() - self.last_activity > idle_limit:
                        self.log("idle for %d min, stopping" % (idle_limit // 60))
                        self.shutdown("stopped", "idle timeout")
                self.write(last_activity=self.last_activity)


if __name__ == "__main__":
    Watchdog(sys.argv[1]).run()
