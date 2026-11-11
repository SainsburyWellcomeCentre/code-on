"""Local gateway at 127.0.0.1:<port>: a stable endpoint in front of a moving backend.

- passes /v1/* through to the engine (vLLM speaks OpenAI and Anthropic natively)
- maps any requested model name to the served model, or switches when a known model is asked for
- holds requests while the backend is queued, loading or switching
- small compat fixes: clamp max_tokens, drop server-side tools, strip reasoning history (Qwen3 on vLLM)
- control API under /_code-on/ for the CLI
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .manager import Manager
from .targets import TargetError
from .transport import TransportError

log = logging.getLogger("code-on")

HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "authorization", "x-api-key",
       "accept-encoding", "te", "upgrade"}
HOLD_TIMEOUT = 3600
THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


# ---------- request fixes (pure functions, unit tested) ----------
def strip_reasoning_history(body: dict) -> int:
    n = 0
    for m in body.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        for k in ("reasoning", "reasoning_content"):
            if k in m:
                del m[k]
                n += 1
        c = m.get("content")
        if isinstance(c, str) and c.lstrip().startswith("<think>") and "</think>" in c:
            m["content"] = THINK.sub("", c, count=1)
            n += 1
    return n


def fix_messages_request(body: dict, max_out: int) -> None:
    """Anthropic /v1/messages from Claude Code."""
    if isinstance(body.get("max_tokens"), int):
        body["max_tokens"] = min(body["max_tokens"], max_out)
    tools = body.get("tools")
    if isinstance(tools, list):
        # Server-side tools (web_search, code_execution, ...) have no input_schema and can't run locally.
        kept = [t for t in tools if not isinstance(t, dict) or "input_schema" in t]
        if len(kept) != len(tools):
            body["tools"] = kept
            if not kept:
                body.pop("tools")
                body.pop("tool_choice", None)
    for k in ("context_management", "container", "mcp_servers"):
        body.pop(k, None)


def fix_chat_request(body: dict, max_out: int, strip: bool) -> None:
    for k in ("max_tokens", "max_completion_tokens"):
        if isinstance(body.get(k), int):
            body[k] = min(body[k], max_out)
    if strip:
        strip_reasoning_history(body)


def dialect(path: str) -> str:
    return "anthropic" if path.startswith("/v1/messages") else "openai"


def error_body(d: str, message: str, kind: str = "api_error") -> dict:
    if d == "anthropic":
        return {"type": "error", "error": {"type": kind, "message": message}}
    return {"error": {"message": message, "type": kind, "code": None}}


def sse_error(d: str, message: str) -> bytes:
    body = json.dumps(error_body(d, message))
    return (f"event: error\ndata: {body}\n\n" if d == "anthropic" else f"data: {body}\n\n").encode()


def context_hint(text: str, m: Manager) -> str | None:
    if re.search(r"maximum context length|context length|too long|max_model_len|exceeds", text, re.I):
        return (f"code-on: the conversation is longer than {m.served_name}'s context ({m.context} tokens). "
                f"Compact it (/compact) or switch to a model with more context (code-on switch).")
    return None


def note_usage(m: Manager, obj: dict) -> None:
    u = obj.get("usage") or (obj.get("message") or {}).get("usage")
    if not isinstance(u, dict):
        return
    p = u.get("prompt_tokens") or u.get("input_tokens") or 0
    c = u.get("completion_tokens") or u.get("output_tokens") or 0
    if p:
        m.stats["last_prompt_tokens"] = p + (u.get("cache_read_input_tokens") or 0)
        m.stats["prompt_tokens"] += p
    m.stats["completion_tokens"] += c


# ---------- app ----------
def build_app(manager: Manager, token: str, control_token: str, on_shutdown=None) -> Starlette:
    client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=3600, write=60, pool=10))
    state = {"last_request": 0.0, "last_known": None}

    def authed(req: Request, want: str) -> bool:
        auth = req.headers.get("authorization", "")
        got = auth[7:] if auth.lower().startswith("bearer ") else req.headers.get("x-api-key", "")
        return bool(want) and got == want

    async def control(req: Request) -> Response:
        if not authed(req, control_token):
            return JSONResponse({"error": "unauthorized"}, 401)
        op = req.path_params["op"]
        body = await req.json() if req.method == "POST" and await req.body() else {}
        try:
            if op == "status":
                return JSONResponse({**manager.snapshot(), "last_request": state["last_request"]})
            if op == "start":
                return JSONResponse(await manager.start(body["model"]))
            if op == "switch":
                last = manager.stats.get("last_prompt_tokens", 0)
                snap = await manager.switch(body["model"])
                f = manager.fit(manager.model)
                return JSONResponse({**snap, "last_prompt_tokens": last, "new_context": f.get("context")})
            if op == "stop":
                await manager.stop()
                return JSONResponse(manager.snapshot())
            if op == "reconnect":
                await manager.reconnect()
                return JSONResponse(manager.snapshot())
            if op == "shutdown":
                warning = None
                if body.get("stop_backend", True):
                    try:
                        await manager.close()
                    except Exception as e:  # still shut down; the watchdog stops itself when idle
                        log.warning("could not stop the backend: %s", e)
                        mins = manager.profile["session"]["idle_timeout_min"]
                        warning = f"couldn't reach the target to stop the model ({e}); it stops itself after {mins} min idle"
                if on_shutdown:
                    asyncio.get_running_loop().call_later(0.2, on_shutdown)
                return JSONResponse({"ok": True, "warning": warning})
        except (ValueError, RuntimeError, KeyError, TargetError, TransportError) as e:
            return JSONResponse({"error": str(e)}, 400)
        return JSONResponse({"error": f"unknown operation {op}"}, 404)

    async def ping(req: Request) -> Response:
        return JSONResponse({"ok": True, "app": "code-on"})

    async def list_models(req: Request) -> Response:
        if not authed(req, token):
            return JSONResponse(error_body("openai", "invalid code-on token", "authentication_error"), 401)
        now = int(time.time())
        data = [{"id": m.id, "object": "model", "created": now, "owned_by": "code-on", "display_name": m.name}
                for m in manager.catalog]
        return JSONResponse({"object": "list", "data": data, "has_more": False,
                             "first_id": data[0]["id"] if data else None, "last_id": data[-1]["id"] if data else None})

    async def proxy(req: Request) -> Response:
        path = "/" + req.path_params["path"]
        d = dialect(path)
        if not authed(req, token):
            return JSONResponse(error_body(d, "invalid code-on token", "authentication_error"), 401)
        state["last_request"] = time.time()
        raw = await req.body()
        body = None
        if raw and "json" in req.headers.get("content-type", "json"):
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
        streaming = bool(isinstance(body, dict) and body.get("stream"))

        # In-harness switching: a request for another known model switches the backend.
        if isinstance(body, dict) and isinstance(body.get("model"), str):
            want = body["model"]
            known = next((m for m in manager.catalog if want in (m.id, m.name)), None)
            # Switch only when the harness changes its choice, so an out-of-band `code-on switch`
            # isn't undone by a harness that keeps sending its earlier pick.
            changed = known is not None and known.name != state["last_known"]
            if known:
                state["last_known"] = known.name
            if (changed and manager.model and known.name != manager.model.name
                    and manager.profile["session"]["switch_on_model_request"]):
                log.info("request asked for %s; switching", known.name)
                try:
                    await manager.switch(known.name)
                except (ValueError, RuntimeError) as e:
                    return JSONResponse(error_body(d, f"code-on: can't switch to {want}: {e}", "invalid_request_error"), 400)

        if not manager.ready.is_set() and manager.state.get("state") in ("stopped", "idle") and manager.model:
            # Stopped after idling: bring the last model back.
            log.info("request while stopped; restarting %s", manager.model.name)
            try:
                await manager.start(manager.model.name)
            except (ValueError, RuntimeError) as e:
                return JSONResponse(error_body(d, f"code-on: can't restart {manager.model.name}: {e}"), 503)

        if not manager.ready.is_set():
            if streaming:
                return StreamingResponse(_held_stream(req, path, body, raw, d), media_type="text/event-stream")
            if not await manager.wait_ready(HOLD_TIMEOUT):
                return JSONResponse(error_body(d, not_ready_message(manager), "overloaded_error"), 503)

        r = await _send(req, path, body, raw)
        return await _respond(r, d)

    async def _send(req: Request, path: str, body, raw: bytes) -> httpx.Response:
        if isinstance(body, dict):
            body = json.loads(json.dumps(body))  # fresh copy per attempt
            if "model" in body:
                body["model"] = manager.served_name
            if path.startswith("/v1/messages"):
                fix_messages_request(body, manager.max_output)
            elif path.startswith("/v1/chat/completions") or path.startswith("/v1/completions"):
                fix_chat_request(body, manager.max_output, manager.compat.get("strip_reasoning_history", False))
            raw = json.dumps(body).encode()
        headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        headers["authorization"] = f"Bearer {manager.api_key}"
        url = manager.backend_url + path + (("?" + req.url.query) if req.url.query else "")
        manager.stats["requests"] += 1
        rq = client.build_request(req.method, url, content=raw, headers=headers)
        return await client.send(rq, stream=True)

    async def _respond(r: httpx.Response, d: str) -> Response:
        ctype = r.headers.get("content-type", "")
        headers = {k: v for k, v in r.headers.items() if k.lower() not in HOP | {"content-encoding"}}
        if r.status_code >= 400:
            data = await r.aread()
            await r.aclose()
            hint = context_hint(data.decode(errors="replace"), manager) if r.status_code == 400 else None
            if hint:
                return JSONResponse(error_body(d, hint, "invalid_request_error"), 400)
            return Response(data, r.status_code, headers=headers)
        if "text/event-stream" in ctype:
            return StreamingResponse(_relay(r), status_code=r.status_code, headers=headers,
                                     media_type="text/event-stream")
        data = await r.aread()
        await r.aclose()
        if "json" in ctype:
            try:
                note_usage(manager, json.loads(data))
            except ValueError:
                pass
        return Response(data, r.status_code, headers=headers)

    async def _relay(r: httpx.Response):
        try:
            async for chunk in r.aiter_bytes():
                if b'"usage"' in chunk:
                    for line in chunk.split(b"\n"):
                        if line.startswith(b"data:") and b'"usage"' in line:
                            try:
                                note_usage(manager, json.loads(line[5:]))
                            except ValueError:
                                pass
                yield chunk
        finally:
            await r.aclose()

    async def _held_stream(req: Request, path: str, body, raw: bytes, d: str):
        """Streaming request while the backend isn't ready: keep the connection alive, then relay."""
        task = asyncio.create_task(manager.wait_ready(HOLD_TIMEOUT))
        while not task.done():
            yield f": code-on: {manager.state.get('state')} {manager.state.get('detail') or ''}\n\n".encode()
            await asyncio.wait({task}, timeout=10)
        if not task.result():
            yield sse_error(d, not_ready_message(manager))
            return
        r = await _send(req, path, body, raw)
        if r.status_code >= 400:
            data = (await r.aread()).decode(errors="replace")
            await r.aclose()
            yield sse_error(d, context_hint(data, manager) or f"backend error {r.status_code}: {data[:500]}")
            return
        async for chunk in _relay(r):
            yield chunk

    routes = [
        Route("/_code-on/ping", ping),
        Route("/_code-on/{op}", control, methods=["GET", "POST"]),
        Route("/v1/models", list_models),
        Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "DELETE"]),
    ]

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await client.aclose()

    return Starlette(routes=routes, lifespan=lifespan)


def not_ready_message(m: Manager) -> str:
    st = m.state.get("state")
    if st == "needs-auth":
        return f"code-on: the SSH connection is closed. Run `code-on auth {m.profile.name}` in another terminal, then retry."
    if st == "failed":
        return f"code-on: the backend failed: {(m.state.get('error') or '').splitlines()[0] if m.state.get('error') else 'unknown error'}. See `code-on logs`."
    if st in ("stopped", "idle"):
        return "code-on: no model is running. Start one with `code-on switch <model>`."
    return f"code-on: the backend is still {st}. Try again shortly."
