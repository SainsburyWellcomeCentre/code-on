"""Whole pipeline on the local target with the fake engine: CLI -> daemon -> watchdog -> engine."""
import json
import os
import signal
import time

import httpx


def anthropic(base, token, model="claude-sonnet-4", stream=False, content="hi", max_tokens=32000):
    return httpx.post(f"{base}/v1/messages", headers={"x-api-key": token, "anthropic-version": "2023-06-01"},
                      json={"model": model, "max_tokens": max_tokens, "stream": stream,
                            "messages": [{"role": "user", "content": content}]}, timeout=60)


def chat(base, token, model="code-on", stream=False, messages=None):
    return httpx.post(f"{base}/v1/chat/completions", headers={"Authorization": f"Bearer {token}"},
                      json={"model": model, "stream": stream, "max_tokens": 100000,
                            "messages": messages or [{"role": "user", "content": "hi"}]}, timeout=60)


def requests_log(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_up_request_switch_down(code_on, local_profile):
    log = local_profile
    r = code_on("up", "fake", "-m", "qwen3-tiny")
    assert "ready: Qwen3-Tiny" in r.stdout
    base, token = code_on.gateway()

    # Claude-style request: any claude-* name maps to the served model, max_tokens is clamped
    r = anthropic(base, token)
    assert r.status_code == 200 and "Hello from qwen3-tiny" in r.text
    sent = requests_log(log)[-1]["body"]
    assert sent["model"] == "qwen3-tiny" and sent["max_tokens"] == 8192

    # Streaming, both dialects
    r = anthropic(base, token, stream=True)
    assert "event: message_stop" in r.text
    r = chat(base, token, stream=True)
    assert "data: [DONE]" in r.text

    # Reasoning history stripped for Qwen3 on chat completions
    chat(base, token, messages=[{"role": "user", "content": "a"},
                                {"role": "assistant", "content": "<think>x</think>ok", "reasoning_content": "x"},
                                {"role": "user", "content": "b"}])
    sent = requests_log(log)[-1]["body"]
    assert sent["messages"][1] == {"role": "assistant", "content": "ok"}

    # Wrong token is refused
    assert anthropic(base, "nope").status_code == 401

    # /v1/models lists what's on the target
    ids = {m["id"] for m in httpx.get(f"{base}/v1/models", headers={"Authorization": f"Bearer {token}"}).json()["data"]}
    assert ids == {"qwen3-tiny", "llama-3-mini"}

    st = code_on.status()
    assert st["stats"]["requests"] >= 4 and st["stats"]["prompt_tokens"] > 0

    # Out-of-band switch
    code_on("switch", "llama-3-mini", "--no-wait")
    code_on.wait_state("ready")
    assert code_on.status()["model"] == "Llama-3-Mini"
    r = anthropic(base, token)
    assert "Hello from llama-3-mini" in r.text

    out = code_on("status").stdout
    assert "Llama-3-Mini" in out and "ready" in out

    code_on("down")
    assert not (code_on.home / "state" / "daemon.json").exists()
    assert "Nothing running" in code_on("status").stdout


def test_requests_are_held_while_loading_and_switching(code_on, local_profile, models_dir):
    # slow engine start: requests sent during loading must wait, not fail
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace('"--delay", "0.5"', '"--delay", "3"'))
    code_on("up", "fake", "-m", "qwen3-tiny", "--no-wait")
    base, token = code_on.gateway()
    t0 = time.time()
    r = anthropic(base, token, stream=True)
    assert '"text": "Hello "' in r.text and '"text": "qwen3-tiny. "' in r.text
    assert time.time() - t0 > 1
    assert r.text.startswith(": code-on:")  # keep-alive comments while held

    # In-harness switch: the harness asks for another known model by name
    r = chat(base, token, model="llama-3-mini")
    assert r.status_code == 200 and "Hello from llama-3-mini" in r.text
    # Asking for that same model again doesn't switch back after an out-of-band switch
    code_on("switch", "qwen3-tiny", "--no-wait")
    code_on.wait_state("ready")
    r = chat(base, token, model="llama-3-mini")
    assert "Hello from qwen3-tiny" in r.text


def test_context_overflow_message(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace("fixed_context = 32768", "fixed_context = 1000")
                    .replace("[session]", "[session]\nmin_context = 512"))
    code_on("up", "fake", "-m", "qwen3-tiny")
    base, token = code_on.gateway()
    r = anthropic(base, token, content="x" * 20000)
    assert r.status_code == 400
    assert "longer than qwen3-tiny's context" in r.json()["error"]["message"]


def test_idle_stop_then_restart_on_request(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace("idle_timeout_min = 30", "idle_timeout_min = 0.05"))
    code_on.env["CODE_ON_IDLE_POLL"] = "0.5"
    code_on("up", "fake", "-m", "qwen3-tiny")
    code_on.wait_state("stopped", timeout=30)  # watchdog stopped the engine after ~3 s idle
    base, token = code_on.gateway()
    r = anthropic(base, token)  # brings the last model back
    assert r.status_code == 200 and "Hello from qwen3-tiny" in r.text


def test_daemon_restart_adopts_running_backend(code_on, local_profile):
    code_on("up", "fake", "-m", "qwen3-tiny")
    st = code_on.status()
    info = code_on.daemon_info()
    os.kill(info["pid"], signal.SIGKILL)
    time.sleep(0.5)
    code_on("up", "fake")  # new daemon finds the engine still running
    st2 = code_on.wait_state("ready")
    assert st2["session"] == st["session"]
    base, token = code_on.gateway()
    assert "Hello from qwen3-tiny" in anthropic(base, token).text


def test_engine_failure_is_reported(code_on, local_profile):
    prof = code_on.profiles / "fake.toml"
    prof.write_text(prof.read_text().replace('"--delay"', '"--no-such-flag-crash", "--port", "x", "--delay"'))
    r = code_on("up", "fake", "-m", "qwen3-tiny", check=False)
    assert r.returncode != 0 and "didn't start" in r.stderr
    logs = code_on("logs", "--engine").stdout
    assert "starting Qwen3-Tiny" in logs


def test_picker_needs_a_terminal(code_on, local_profile):
    r = code_on("up", "fake", check=False)
    assert r.returncode == 2 and "pass -m MODEL" in r.stderr
    assert "Qwen3-Tiny" in r.stdout


def test_models_and_doctor(code_on, local_profile):
    out = code_on("models", "fake").stdout
    assert "Qwen3-Tiny" in out and "Llama-3-Mini" in out
    r = code_on("doctor", "fake", check=False)
    assert "models" in r.stdout and "2 found" in r.stdout


def test_dry_run_launch_env(code_on, local_profile):
    code_on("up", "fake", "-m", "qwen3-tiny")
    r = code_on("fake", "claude", "-p", "hi", env={"CODE_ON_DRY_RUN": "1"})
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["argv"][-2:] == ["-p", "hi"]
    assert out["env"]["ANTHROPIC_MODEL"] == "code-on"
    r = code_on("fake", "opencode", "run", "x", env={"CODE_ON_DRY_RUN": "1"})
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["argv"][1:3] == ["-m", "code-on/qwen3-tiny"]
