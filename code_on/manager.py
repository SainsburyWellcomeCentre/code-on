"""Backend manager: one model on one target, started, watched, tunnelled and switched.

Runs inside the daemon. Transport calls block, so they run in threads.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import socket
import time

import httpx

from . import engines, models, paths, targets, transport
from .config import Profile

log = logging.getLogger("code-on")

ACTIVE = ("queued", "starting", "loading", "switching", "ready")


def free_local_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Manager:
    def __init__(self, profile: Profile):
        self.profile = profile
        self.tr = transport.for_profile(profile)
        self.target = targets.for_profile(profile, self.tr)
        self.session: str | None = None
        self.info: dict = {}
        self.model: models.Model | None = None
        self.state: dict = {"state": "idle"}
        self.ready = asyncio.Event()
        self.changed = asyncio.Event()
        self.api_key = ""
        self.local_port: int | None = None
        self.forwarded: tuple | None = None
        self.task: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "last_prompt_tokens": 0}
        self.started_at = 0.0

    # ---------- info ----------
    @property
    def catalog(self) -> list[models.Model]:
        c = models.cached(self.profile.name)
        return c["models"] if c else []

    @property
    def gpus(self) -> list[dict]:
        c = models.cached(self.profile.name)
        return c["gpus"] if c else []

    @property
    def backend_url(self) -> str:
        if self.profile.kind == "local":
            return f"http://127.0.0.1:{self.state.get('port')}"
        return f"http://127.0.0.1:{self.local_port}"

    @property
    def served_name(self) -> str:
        return self.model.id if self.model else ""

    @property
    def compat(self) -> dict:
        return engines.compat(self.model) if self.model else {}

    @property
    def context(self) -> int:
        return int(self.state.get("context") or 0)

    @property
    def max_output(self) -> int:
        cap = self.profile["session"]["max_output_tokens"]
        return min(cap, self.context // 4) if self.context else cap

    def snapshot(self) -> dict:
        return {"profile": self.profile.name, "kind": self.profile.kind, "session": self.session,
                "model": self.model.name if self.model else None, "served_name": self.served_name,
                "state": self.state.get("state"), "detail": self.state.get("detail"), "error": self.state.get("error"),
                "host": self.state.get("host"), "port": self.state.get("port"), "context": self.context,
                "gpu_util": self.state.get("gpu_util"), "job": self.info.get("job"),
                "gpu_type": self.info.get("gpu_type"), "gpus": self.info.get("gpus", 1), "partition": self.info.get("partition"),
                "max_output": self.max_output, "stats": self.stats, "started_at": self.started_at,
                "last_activity": self.state.get("last_activity"), "start": self.state.get("start")}

    def set_state(self, **kw) -> None:
        old = self.state.get("state")
        self.state.update(kw)
        if self.state.get("state") != "ready":
            self.ready.clear()
        if old != self.state.get("state"):
            log.info("state %s -> %s %s", old, self.state.get("state"), self.state.get("error") or self.state.get("detail") or "")
        self.changed.set()
        self.changed = asyncio.Event()
        self.persist()

    def persist(self) -> None:
        f = paths.state_dir() / "backend.json"
        data = {"profile": self.profile.name, "session": self.session, "info": self.info, "api_key": self.api_key,
                "model": self.model.name if self.model else None, "local_port": self.local_port,
                "state": self.state.get("state")}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.chmod(0o600)
        tmp.replace(f)

    # ---------- lifecycle ----------
    def resolve(self, name: str) -> models.Model:
        m = models.find(self.catalog, name)
        if not m:
            raise ValueError(f"unknown model {name!r}. See: code-on models {self.profile.name}")
        return m

    def fit(self, m: models.Model) -> dict:
        return models.fit_for(self.profile, m, self.gpus)

    def watchdog_fit(self, gpus: int = 1) -> dict:
        s, lim = self.profile["session"], self.profile["limits"]
        f = {"mem_fraction": lim["max_gpu_mem_fraction"], "max_context": s["max_context"], "min_context": s["min_context"],
             "agents": s["agents"], "gpus": gpus}
        e = self.profile["engine"]
        if e.get("fixed_context"):
            f["fixed_context"] = e["fixed_context"]
        return f

    async def start(self, name: str) -> dict:
        async with self.lock:
            if self.state.get("state") in ACTIVE:
                if self.model and models.find([self.model], name):
                    return self.snapshot()
                raise RuntimeError("a model is already running; use switch")
            m = self.resolve(name)
            f = self.fit(m)
            if not f["fits"] and not self.profile["engine"].get("fixed_context"):
                raise ValueError(f"{m.name} doesn't fit: {f['reason']}")
            self.model, self.session = m, secrets.token_hex(4)
            self.api_key = secrets.token_urlsafe(24)
            self.stats = {k: 0 for k in self.stats}
            self.started_at = time.time()
            self.state = {"state": "starting", "detail": "launching"}
            n = int(f.get("gpus") or 1)
            spec = {"engine": engines.spec(self.profile, m, n), "model": m.watchdog_model(), "fit": self.watchdog_fit(n),
                    "idle_timeout_min": self.profile["session"]["idle_timeout_min"], "bind": self.target.bind}
            self.info = await asyncio.to_thread(self.target.start, self.session, spec, self.api_key, gpu=f)
            self.set_state(state="queued" if self.info.get("job") else "starting")
            models.remember(self.profile.name, m.name)
            self._spawn_monitor()
            return self.snapshot()

    async def adopt(self, saved: dict) -> bool:
        """Re-attach to a backend left by an earlier daemon."""
        try:
            m = self.resolve(saved["model"])
        except (ValueError, TypeError):
            return False
        self.model, self.session, self.info = m, saved["session"], saved.get("info") or {}
        self.api_key = saved.get("api_key", "")
        st = await asyncio.to_thread(self.target.status, self.session, self.info)
        if st.get("state") not in ACTIVE:
            return False
        self.state = st
        self.started_at = time.time()
        self._spawn_monitor()
        log.info("adopted session %s (%s)", self.session, m.name)
        return True

    async def switch(self, name: str) -> dict:
        m = self.resolve(name)
        if self.state.get("state") not in ACTIVE:
            return await self.start(name)
        if self.model and m.name == self.model.name:
            return self.snapshot()
        async with self.lock:
            f = self.fit(m)
            if not f["fits"] and not self.profile["engine"].get("fixed_context"):
                raise ValueError(f"{m.name} doesn't fit: {f['reason']}")
            same_gpu = self.profile["type"] != "slurm" or (
                f.get("gpu_type") == self.info.get("gpu_type") and f.get("gpus", 1) == self.info.get("gpus", 1)) \
                or self._fits_current_gpu(m)
            if not same_gpu:
                log.info("switch needs another GPU type (%s); resubmitting", f.get("gpu_type"))
        if not same_gpu:
            await self.stop()
            return await self.start(name)
        async with self.lock:
            prev = self.model
            self.model = m
            self.set_state(state="switching", detail=f"{prev.name if prev else '?'} → {m.name}", error=None)
            await asyncio.to_thread(self.target.send, self.session,
                                    {"action": "switch", "model": m.watchdog_model(),
                                     "engine": engines.spec(self.profile, m, int(self.info.get("gpus") or 1))})
            models.remember(self.profile.name, m.name)
            self._spawn_monitor()
            return self.snapshot()

    def _fits_current_gpu(self, m: models.Model) -> bool:
        cur = next((g for g in self.profile.gpu_types() if g["gres"] == self.info.get("gpu_type")), None)
        if not cur:
            return False
        from . import fit as fitm
        n = int(self.info.get("gpus") or 1)
        if not fitm.tp_ok(m.config, n) or models.over_size_cap(self.profile, m):
            return False
        total = int(cur["vram_gb"] * 1e9)
        s = self.profile["session"]
        return fitm.plan(m.weights_bytes, m.kv_per_token, total, total,
                         mem_fraction=self.profile["limits"]["max_gpu_mem_fraction"], max_context=s["max_context"],
                         min_context=s["min_context"], model_max=m.model_max, agents=s["agents"], gpus=n,
                         shards=fitm.kv_shards(m.config, n))["fits"]

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            self.task = None
        if self.session:
            await asyncio.to_thread(self._unforward)
            await asyncio.to_thread(self.target.stop, self.session, self.info)
        self.set_state(state="stopped", detail=None)

    async def close(self) -> None:
        """Stop the backend and close the SSH connection (end of session)."""
        await self.stop()
        await asyncio.to_thread(self.tr.close)

    def _unforward(self) -> None:
        if self.forwarded:
            try:
                self.tr.cancel(*self.forwarded)
            except Exception:
                pass
            self.forwarded = None

    async def reconnect(self) -> None:
        self.forwarded = None
        if self.state.get("state") == "needs-auth":
            self.set_state(state="loading", detail="reconnecting")
        self._spawn_monitor()

    # ---------- monitor ----------
    def _spawn_monitor(self) -> None:
        if self.task and not self.task.done():
            self.task.cancel()
        self.task = asyncio.create_task(self._monitor())

    async def _monitor(self) -> None:
        fails = 0
        while True:
            try:
                await self._tick()
                fails = 0
            except asyncio.CancelledError:
                raise
            except transport.NeedsAuth as e:
                self.set_state(state="needs-auth", error=str(e))
                return
            except Exception as e:  # keep watching through transient errors
                fails += 1
                log.warning("monitor: %s", e)
                if fails >= 5:
                    self.set_state(state="failed", error=f"lost contact with the target: {e}")
                    return
            st = self.state.get("state")
            if st in ("stopped", "failed", "idle"):
                return
            await asyncio.sleep(10 if st == "ready" else (5 if st == "queued" else 1.5))

    async def _tick(self) -> None:
        st = await asyncio.to_thread(self.target.status, self.session, self.info)
        state = st.get("state")
        if self.state.get("state") == "switching" and state == "ready" and st.get("model") != self.model.name:
            return  # the watchdog hasn't picked up the switch yet
        if state != "ready":
            keep = {k: st.get(k) for k in ("host", "port", "context", "gpu_util", "detail", "start", "error", "last_activity")}
            if self.state.get("state") == "switching" and state in ("starting", "loading") and st.get("model") != self.model.name:
                return
            self.set_state(state=state, **keep)
            return
        # Engine says ready: make sure we can reach it.
        if self.profile.kind != "local":
            addr = await asyncio.to_thread(self.target.address, st)
            want = (addr[0], addr[1])
            if not self.forwarded or self.forwarded[1:] != want:
                await asyncio.to_thread(self._unforward)
                self.local_port = self.local_port or free_local_port()
                await asyncio.to_thread(self.tr.forward, self.local_port, *want)
                self.forwarded = (self.local_port, *want)
        self.state.update({k: st.get(k) for k in ("host", "port", "context", "gpu_util", "last_activity")})
        if await self._healthy():
            if self.state.get("state") != "ready":
                self.set_state(state="ready", detail=None, error=None)
            self.ready.set()
        else:
            # Tunnel or connection trouble.
            if not await asyncio.to_thread(self.tr.alive):
                await asyncio.to_thread(self.tr.connect, False)  # raises NeedsAuth in prompt mode
            self.forwarded = None
            self.set_state(state="loading", detail="reconnecting")

    async def _healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                r = await c.get(self.backend_url + "/health", headers={"Authorization": f"Bearer {self.api_key}"})
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def wait_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not self.ready.is_set():
            if self.state.get("state") in ("failed", "stopped", "idle", "needs-auth"):
                return False
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            try:
                await asyncio.wait_for(self.changed.wait(), timeout=min(left, 5))
            except asyncio.TimeoutError:
                pass
        return True
