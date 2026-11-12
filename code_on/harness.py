"""Harness adapters: build the environment and arguments, then exec the harness.

Nothing here touches the harnesses' own config or state (~/.claude, ~/.claude.json,
~/.config/opencode, ~/.opencode, ~/.local/share/opencode). Settings reach the harness only
through the environment of the process we start, pointing at code-on-owned folders.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path

from . import paths
from .models import Model

ALIAS = "code-on"   # model name that always means "whatever is running now"
HARNESSES = ("claude", "opencode")

SWITCH_COMMAND = """\
---
description: Switch the code-on model (list with no argument)
argument-hint: <model>
allowed-tools: Bash({exe}:*)
---
!`{exe} switch $ARGUMENTS`

Tell the user the result above in one short line. Do nothing else.
"""


def code_on_exe() -> str:
    found = shutil.which("code-on")
    if found:
        return found
    return f"{shlex.quote(sys.executable)} -m code_on"


def gateway_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _clean_env() -> dict:
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL",
              "OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT", "OPENCODE_CONFIG_DIR", "CLAUDE_CONFIG_DIR"):
        env.pop(k, None)
    return env


def human_tokens(n: int) -> str:
    return f"{n // 1024}k" if n >= 1024 else str(n)


def claude_picker(catalog: list[Model], fits: dict[str, dict], current: Model | None) -> dict:
    """Rows for Claude Code's /model picker: the models on this profile that fit, by name. Picking one sends
    its id, and the gateway switches to it. The built-in Claude lineup is hidden: it isn't served here."""
    rows = []
    for m in catalog:
        f = fits.get(m.name) or {}
        if not f.get("fits") and not (current and m.name == current.name):
            continue
        bits = [m.id]
        if f.get("context"):
            bits.append(f"up to {human_tokens(f['context'])} context")
        if f.get("gpu_type"):
            bits.append(f"on {f['gpu_type']}")
        if current and m.name == current.name:
            bits.append("running now")
        rows.append({"model": m.id, "label": m.name, "description": " · ".join(bits)})
    return {"modelPicker": {"replaceBuiltInOptions": True, "options": rows}}


def claude(port: int, token: str, model: Model | None, context: int, max_output: int, profile: str,
           catalog: list[Model] | None = None, fits: dict | None = None) -> tuple[list, dict]:
    home = paths.ensure(paths.harness_dir("claude"))
    seed = home / ".claude.json"
    if not seed.exists():
        seed.write_text(json.dumps({"hasCompletedOnboarding": True, "autoUpdates": False}))
    cmds = paths.ensure(home / "commands")
    (cmds / "switch.md").write_text(SWITCH_COMMAND.format(exe=code_on_exe()))
    env = _clean_env()
    env.update({
        "CLAUDE_CONFIG_DIR": str(home),
        "ANTHROPIC_BASE_URL": gateway_url(port),
        "ANTHROPIC_AUTH_TOKEN": token,
        # The main model is named, so the session shows it (/model, /status). Background requests use the
        # alias, which always means whatever is running, so they never trigger a switch.
        "ANTHROPIC_MODEL": model.id if model else ALIAS,
        "ANTHROPIC_DEFAULT_MODEL": model.id if model else ALIAS,   # the picker's "Default" row
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ALIAS,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ALIAS,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ALIAS,
        "ANTHROPIC_SMALL_FAST_MODEL": ALIAS,
        "CLAUDE_CODE_SUBAGENT_MODEL": ALIAS,
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output),
        "API_TIMEOUT_MS": "3600000",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
        "DISABLE_AUTOUPDATER": "1",
        "CODE_ON_PROFILE": profile,
    })
    if context:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(context)
    # Passed on the command line, so nothing is written to Claude Code's own settings files.
    argv = ["claude"]
    if catalog:
        argv += ["--settings", json.dumps(claude_picker(catalog, fits or {}, model))]
    return argv, env


def opencode_config(port: int, catalog: list[Model], fits: dict[str, dict], current: Model | None) -> dict:
    models = {ALIAS: {"name": "current model", "tool_call": True,
                      "limit": {"context": (fits.get(current.name, {}) if current else {}).get("context") or 32768,
                                "output": (fits.get(current.name, {}) if current else {}).get("output") or 4096}}}
    for m in catalog:
        f = fits.get(m.name) or {}
        if not f.get("fits"):
            continue
        models[m.id] = {"name": m.name, "tool_call": True,
                        "limit": {"context": f["context"], "output": f.get("output") or 4096}}
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"code-on": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "code-on",
            "options": {"baseURL": gateway_url(port) + "/v1", "apiKey": "{env:CODE_ON_TOKEN}"},
            "models": models,
        }},
        "model": f"code-on/{current.id if current else ALIAS}",
        "small_model": f"code-on/{ALIAS}",
        "autoupdate": False,
        "share": "disabled",
    }


def opencode(port: int, token: str, catalog: list[Model], fits: dict, current: Model | None,
             profile: str) -> tuple[list, dict]:
    home = paths.ensure(paths.harness_dir("opencode"))
    cfg = home / "opencode.json"
    cfg.write_text(json.dumps(opencode_config(port, catalog, fits, current), indent=1))
    env = _clean_env()
    xdg = {k: str(paths.ensure(home / d)) for k, d in
           (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_STATE_HOME", "state"),
            ("XDG_CACHE_HOME", "cache"))}
    env.update(xdg)
    env.update({
        "OPENCODE_CONFIG": str(cfg),
        "OPENCODE_TEST_HOME": str(paths.ensure(home / "home")),
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_SHARE": "1",
        "CODE_ON_TOKEN": token,
        "CODE_ON_PROFILE": profile,
    })
    model = f"code-on/{current.id}" if current else f"code-on/{ALIAS}"
    return ["opencode", "-m", model], env


def generic_env(port: int, token: str, model: Model | None) -> dict:
    return {
        "OPENAI_BASE_URL": gateway_url(port) + "/v1",
        "OPENAI_API_KEY": token,
        "ANTHROPIC_BASE_URL": gateway_url(port),
        "ANTHROPIC_AUTH_TOKEN": token,
        "CODE_ON_MODEL": model.id if model else ALIAS,
    }


def project_override_warning(cwd: Path) -> str | None:
    """opencode merges opencode.json from the work dir and its parents, and those override ours."""
    for d in [cwd, *cwd.parents]:
        for name in ("opencode.json", "opencode.jsonc"):
            f = d / name
            if f.is_file():
                try:
                    text = f.read_text()
                except OSError:
                    continue
                if '"model"' in text or '"provider"' in text:
                    return f"{f} sets a model or provider and may override code-on's settings in opencode."
    return None


def find_binary(name: str) -> str | None:
    return shutil.which(name)


def install_hint(name: str) -> str:
    return {"claude": "Install Claude Code: curl -fsSL https://claude.ai/install.sh | bash",
            "opencode": "Install opencode: curl -fsSL https://opencode.ai/install | bash"}.get(name, "")
