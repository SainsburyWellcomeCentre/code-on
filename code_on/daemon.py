"""The background process: gateway + backend manager for one profile.

Started on demand by the CLI (`python -m code_on _daemon <profile>`), stopped by `code-on down`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import signal
import subprocess
import sys
import time

import httpx
import uvicorn

from . import config, paths, ui
from .gateway import build_app
from .manager import Manager

log = logging.getLogger("code-on")


def info_file():
    return paths.state_dir() / "daemon.json"


def log_file():
    return paths.state_dir() / "daemon.log"


class RedactingFormatter(logging.Formatter):
    def format(self, record):
        return ui.redact(super().format(record))


def run(profile_name: str, port: int) -> None:
    paths.ensure(paths.state_dir())
    h = logging.FileHandler(log_file())
    h.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    profile = config.load_profile(profile_name)
    token, control = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    manager = Manager(profile)
    server: uvicorn.Server | None = None

    def stop_server():
        if server:
            server.should_exit = True

    app = build_app(manager, token, control, on_shutdown=stop_server)
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False,
                         timeout_keep_alive=120, lifespan="on")
    server = uvicorn.Server(cfg)

    async def main():
        saved = {}
        try:
            saved = json.loads((paths.state_dir() / "backend.json").read_text())
        except (OSError, ValueError):
            pass
        if saved.get("profile") == profile_name and saved.get("session") and saved.get("state") not in ("stopped", "failed"):
            try:
                await manager.adopt(saved)
            except Exception as e:
                log.warning("could not re-attach to the previous backend: %s", e)
        f = info_file()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"pid": os.getpid(), "port": port, "profile": profile_name, "token": token,
                                   "control_token": control, "started": time.time()}))
        tmp.chmod(0o600)
        tmp.replace(f)
        log.info("gateway on 127.0.0.1:%d for profile %s", port, profile_name)
        try:
            await server.serve()
        finally:
            try:
                if json.loads(f.read_text()).get("pid") == os.getpid():
                    f.unlink()
            except (OSError, ValueError):
                pass
            log.info("daemon stopped")

    asyncio.run(main())


# ---------- CLI side ----------
class DaemonError(Exception):
    pass


def read_info() -> dict | None:
    try:
        info = json.loads(info_file().read_text())
    except (OSError, ValueError):
        return None
    try:
        os.kill(info["pid"], 0)
    except (OSError, KeyError):
        return None
    return info


def ping(info: dict) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{info['port']}/_code-on/ping", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def call(info: dict, op: str, body: dict | None = None, timeout: float = 600) -> dict:
    url = f"http://127.0.0.1:{info['port']}/_code-on/{op}"
    hdr = {"Authorization": f"Bearer {info['control_token']}"}
    try:
        if op == "status" and body is None:
            r = httpx.get(url, headers=hdr, timeout=timeout)
        else:
            r = httpx.post(url, json=body or {}, headers=hdr, timeout=timeout)
    except httpx.HTTPError as e:
        raise DaemonError(f"can't reach the code-on daemon: {e}") from None
    try:
        data = r.json()
    except ValueError:
        raise DaemonError(f"the daemon failed ({r.status_code}). See {log_file()}") from None
    if r.status_code >= 400:
        raise DaemonError(data.get("error", r.text))
    return data


def port_free(port: int) -> bool:
    import socket
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def ensure(profile_name: str) -> dict:
    """Running daemon for this profile, starting one if needed."""
    info = read_info()
    if info and ping(info):
        if info["profile"] == profile_name:
            return info
        st = call(info, "status")
        if st.get("state") in ("queued", "starting", "loading", "switching", "ready"):
            raise DaemonError(f"code-on is serving {st.get('model')} on profile {info['profile']!r}. "
                              f"Run `code-on down` first to use {profile_name!r}.")
        call(info, "shutdown", {"stop_backend": True})
        for _ in range(50):
            if not read_info():
                break
            time.sleep(0.1)
    cfg = config.load_config()
    port = int(cfg["gateway_port"])
    if not port_free(port):
        raise DaemonError(f"port {port} is in use. Set gateway_port in {paths.config_dir() / 'config.toml'}.")
    paths.ensure(paths.state_dir())
    with open(log_file(), "a") as out:
        subprocess.Popen([sys.executable, "-m", "code_on", "_daemon", profile_name, str(port)],
                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for _ in range(100):
        info = read_info()
        if info and ping(info):
            return info
        time.sleep(0.1)
    raise DaemonError(f"the daemon didn't start. See {log_file()}")


def stop_daemon(info: dict, stop_backend: bool = True) -> str | None:
    """Stop the daemon. Returns a warning if the backend couldn't be stopped."""
    warning = None
    try:
        warning = call(info, "shutdown", {"stop_backend": stop_backend}, timeout=180).get("warning")
    except DaemonError as e:
        warning = f"the daemon didn't stop cleanly ({e})"
        os.kill(info["pid"], signal.SIGTERM)
    for _ in range(100):
        if not read_info():
            break
        time.sleep(0.1)
    return warning
