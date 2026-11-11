"""Prototype compat shim for /v1/chat/completions with Qwen3 on vLLM 0.28.

vLLM's streaming qwen3 reasoning parser stops separating <think> once the history contains
earlier reasoning, so `<think>...</think>` arrives as content.
Modes:
  strip  remove reasoning / reasoning_content from assistant messages in the request
  split  forward as is, and move a leading <think>...</think> in returned content into `reasoning`
Usage: python3 -I oc_shim.py <listen_port> <upstream_base> <strip|split> [log_file]
"""
import http.client
import json
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN = int(sys.argv[1])
UP = urllib.parse.urlparse(sys.argv[2])
MODE = sys.argv[3]
LOG = sys.argv[4] if len(sys.argv) > 4 else None
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "accept-encoding"}
OPEN, CLOSE = "<think>", "</think>"


def strip_history(body):
    n = 0
    for m in body.get("messages") or []:
        if m.get("role") == "assistant":
            for k in ("reasoning", "reasoning_content"):
                if k in m:
                    m.pop(k)
                    n += 1
            c = m.get("content")
            if isinstance(c, str) and c.lstrip().startswith(OPEN) and CLOSE in c:
                m["content"] = c.split(CLOSE, 1)[1].lstrip("\n")
                n += 1
    return n


class Splitter:
    """Per-choice state machine: start -> think -> done."""

    def __init__(self):
        self.state, self.buf = "start", ""

    def feed(self, text):
        """Return (reasoning, content) to emit for this content chunk."""
        if self.state == "done":
            return "", text
        self.buf += text
        if self.state == "start":
            s = self.buf.lstrip()
            if s.startswith(OPEN):
                self.state, self.buf = "think", s[len(OPEN):]
            elif OPEN.startswith(s):
                return "", ""  # could still become <think>; hold
            else:
                self.state, out, self.buf = "done", self.buf, ""
                return "", out
        # think
        if CLOSE in self.buf:
            r, rest = self.buf.split(CLOSE, 1)
            self.state, self.buf = "done", ""
            return r, rest
        keep = len(CLOSE) - 1  # hold back a possible partial </think>
        r, self.buf = self.buf[:-keep] if len(self.buf) > keep else "", self.buf[-keep:] if len(self.buf) > keep else self.buf
        return r, ""

    def flush(self):
        out, self.buf = self.buf, ""
        return ("", out) if self.state != "think" else (out, "")


def split_message(msg):
    c = msg.get("content")
    if isinstance(c, str) and c.lstrip().startswith(OPEN):
        s = Splitter()
        r1, c1 = s.feed(c)
        r2, c2 = s.flush()
        msg["reasoning"] = (msg.get("reasoning") or "") + r1 + r2
        msg["content"] = c1 + c2


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def log(self, s):
        if LOG:
            with open(LOG, "a") as f:
                f.write(s + "\n")

    def _proxy(self, method):
        n = int(self.headers.get("content-length") or 0)
        data = self.rfile.read(n) if n else b""
        chat = method == "POST" and self.path.split("?")[0].endswith("/chat/completions") and data
        if chat and MODE == "strip":
            body = json.loads(data)
            k = strip_history(body)
            self.log("strip: removed %d reasoning fields" % k)
            data = json.dumps(body).encode()
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        hdrs["Content-Length"] = str(len(data))
        c = http.client.HTTPConnection(UP.hostname, UP.port, timeout=600)
        c.request(method, self.path, body=data or None, headers=hdrs)
        resp = c.getresponse()
        ctype = resp.getheader("content-type", "")
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if "text/event-stream" in ctype:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._stream(resp, chat and MODE == "split")
        else:
            out = resp.read()
            if chat and MODE == "split" and "json" in ctype:
                try:
                    r = json.loads(out)
                    for ch in r.get("choices", []):
                        split_message(ch.get("message", {}))
                    out = json.dumps(r).encode()
                except Exception:
                    pass
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        c.close()

    def _chunk(self, b):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
        self.wfile.flush()

    def _stream(self, resp, split):
        splitters, fixed = {}, 0
        buf = b""
        while True:
            line = resp.readline()
            if not line:
                break
            buf += line
            if line not in (b"\n", b"\r\n"):
                continue
            ev, buf = buf, b""
            if split:
                ev, f = self._split_event(ev, splitters)
                fixed += f
            if ev:
                self._chunk(ev)
        if buf:
            self._chunk(buf)
        self._chunk(b"")
        if split:
            self.log("split: moved %d content chunks to reasoning" % fixed)

    def _split_event(self, ev, splitters):
        text = ev.decode()
        if not text.startswith("data:") or "[DONE]" in text:
            return ev, 0
        try:
            d = json.loads(text[5:].strip())
        except Exception:
            return ev, 0
        fixed = 0
        for ch in d.get("choices") or []:
            s = splitters.setdefault(ch.get("index", 0), Splitter())
            delta = ch.get("delta") or {}
            if isinstance(delta.get("content"), str) and delta["content"]:
                r, c = s.feed(delta["content"])
                if r:
                    delta["reasoning"] = (delta.get("reasoning") or "") + r
                    fixed += 1
                delta["content"] = c
            if ch.get("finish_reason") or delta.get("tool_calls"):
                r, c = s.flush()
                if r:
                    delta["reasoning"] = (delta.get("reasoning") or "") + r
                if c:
                    delta["content"] = (delta.get("content") or "") + c
            if delta.get("content") == "" and ("reasoning" in delta or "tool_calls" in delta):
                delta.pop("content")
        return ("data: " + json.dumps(d) + "\n\n").encode(), fixed

    def do_POST(self):
        self._proxy("POST")

    def do_GET(self):
        self._proxy("GET")


ThreadingHTTPServer(("127.0.0.1", LISTEN), H).serve_forever()
