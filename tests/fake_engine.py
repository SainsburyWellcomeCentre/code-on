"""Fake engine for tests: speaks the parts of vLLM's API that code-on and the harnesses use.

usage: python3 fake_engine.py --port P --served-model-name NAME [--host H] [--max-model-len N]
                              [--delay S] [--log FILE]
API key from VLLM_API_KEY. Replies "Hello from <name>." and, when the last user message contains
"CALL_TOOL" and tools are given, calls the first tool. Logs each request body as a JSON line.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("model_path", nargs="?")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--served-model-name", default="fake")
ap.add_argument("--max-model-len", type=int, default=32768)
ap.add_argument("--gpu-memory-utilization", default="0")
ap.add_argument("--delay", type=float, default=0.0)
ap.add_argument("--log", default=os.environ.get("FAKE_ENGINE_LOG"))
args, _ = ap.parse_known_args()

KEY = os.environ.get("VLLM_API_KEY", "")
NAME = args.served_model_name
STATS = {"done": 0, "running": 0}
LOCK = threading.Lock()
READY_AT = time.time() + args.delay


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict))
    return ""


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def auth_ok(self):
        return not KEY or self.headers.get("authorization", "") == "Bearer " + KEY

    def do_GET(self):
        if self.path == "/health":
            if time.time() < READY_AT:
                return self.send_json(503, {"loading": True})
            return self.send_json(200, {})
        if not self.auth_ok():
            return self.send_json(401, {"error": "unauthorized"})
        if self.path == "/metrics":
            body = ("vllm:request_success_total{model_name=\"%s\"} %d\nvllm:num_requests_running{model_name=\"%s\"} %d\n"
                    % (NAME, STATS["done"], NAME, STATS["running"])).encode()
            self.send_response(200)
            self.send_header("content-type", "text/plain")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if self.path == "/v1/models":
            return self.send_json(200, {"object": "list", "data": [{"id": NAME, "object": "model"}]})
        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if args.log:
            with open(args.log, "a") as f:
                f.write(json.dumps({"path": self.path, "body": body}) + "\n")
        if not self.auth_ok():
            return self.send_json(401, {"error": {"message": "unauthorized"}})
        if body.get("model") not in (NAME, None):
            return self.send_json(404, {"error": {"message": "model %s does not exist" % body.get("model")}})
        msgs = body.get("messages") or []
        prompt_chars = len(json.dumps(msgs)) + len(json.dumps(body.get("system", ""))) + len(json.dumps(body.get("tools", [])))
        ptok = prompt_chars // 4
        if ptok > args.max_model_len:
            return self.send_json(400, {"error": {"message": "This model's maximum context length is %d tokens. "
                                                             "However, you requested %d tokens." % (args.max_model_len, ptok)}})
        path = self.path.split("?")[0]
        with LOCK:
            STATS["running"] += 1
        try:
            if path == "/v1/messages/count_tokens":
                return self.send_json(200, {"input_tokens": ptok})
            last = text_of(msgs[-1].get("content")) if msgs else ""
            tool = (body.get("tools") or [None])[0] if "CALL_TOOL" in last else None
            reply = "Hello from %s." % NAME
            if path == "/v1/messages":
                return self.anthropic(body, reply, tool, ptok)
            if path in ("/v1/chat/completions",):
                return self.openai(body, reply, tool, ptok)
            self.send_json(404, {"error": {"message": "not found"}})
        finally:
            with LOCK:
                STATS["running"] -= 1
                STATS["done"] += 1

    # ---- Anthropic ----
    def anthropic(self, body, reply, tool, ptok):
        mid = "msg_fake%d" % int(time.time() * 1000)
        usage = {"input_tokens": ptok, "output_tokens": 5}
        if tool:
            block = {"type": "tool_use", "id": "toolu_fake", "name": tool.get("name"), "input": {}}
            stop = "tool_use"
        else:
            block = {"type": "text", "text": reply}
            stop = "end_turn"
        if not body.get("stream"):
            return self.send_json(200, {"id": mid, "type": "message", "role": "assistant", "model": NAME,
                                        "content": [block], "stop_reason": stop, "usage": usage})
        self.start_sse()
        self.event("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": NAME, "content": [],
            "stop_reason": None, "usage": {"input_tokens": ptok, "output_tokens": 0}}})
        if tool:
            self.event("content_block_start", {"type": "content_block_start", "index": 0,
                                               "content_block": {**block, "input": {}}})
            self.event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                               "delta": {"type": "input_json_delta", "partial_json": "{}"}})
        else:
            self.event("content_block_start", {"type": "content_block_start", "index": 0,
                                               "content_block": {"type": "text", "text": ""}})
            for w in reply.split(" "):
                self.event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                   "delta": {"type": "text_delta", "text": w + " "}})
        self.event("content_block_stop", {"type": "content_block_stop", "index": 0})
        self.event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage})
        self.event("message_stop", {"type": "message_stop"})
        self.end_sse()

    # ---- OpenAI ----
    def openai(self, body, reply, tool, ptok):
        cid = "chatcmpl-fake"
        usage = {"prompt_tokens": ptok, "completion_tokens": 5, "total_tokens": ptok + 5}
        if not body.get("stream"):
            msg = {"role": "assistant", "content": None if tool else reply}
            if tool:
                fn = tool.get("function", tool)
                msg["tool_calls"] = [{"id": "call_fake", "type": "function",
                                      "function": {"name": fn.get("name"), "arguments": "{}"}}]
            return self.send_json(200, {"id": cid, "object": "chat.completion", "model": NAME,
                                        "choices": [{"index": 0, "message": msg,
                                                     "finish_reason": "tool_calls" if tool else "stop"}],
                                        "usage": usage})
        self.start_sse()

        def chunk(delta, finish=None, extra=None):
            d = {"id": cid, "object": "chat.completion.chunk", "model": NAME,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if extra:
                d.update(extra)
            self.data(d)

        chunk({"role": "assistant", "content": ""})
        if tool:
            fn = tool.get("function", tool)
            chunk({"tool_calls": [{"index": 0, "id": "call_fake", "type": "function",
                                   "function": {"name": fn.get("name"), "arguments": "{}"}}]})
            chunk({}, "tool_calls")
        else:
            for w in reply.split(" "):
                chunk({"content": w + " "})
            chunk({}, "stop")
        if (body.get("stream_options") or {}).get("include_usage"):
            self.data({"id": cid, "object": "chat.completion.chunk", "model": NAME, "choices": [], "usage": usage})
        self.raw(b"data: [DONE]\n\n")
        self.end_sse()

    # ---- SSE helpers ----
    def start_sse(self):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()

    def raw(self, b):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        self.wfile.flush()

    def event(self, name, obj):
        self.raw(("event: %s\ndata: %s\n\n" % (name, json.dumps(obj))).encode())

    def data(self, obj):
        self.raw(("data: %s\n\n" % json.dumps(obj)).encode())

    def end_sse(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


if args.delay:  # a line like vLLM's, so tests can see the watchdog report the loading stage
    print("Loading safetensors checkpoint shards:  50% Completed | 1/2 [00:01<00:01,  1.00it/s]", flush=True)
ThreadingHTTPServer((args.host, args.port), H).serve_forever()
