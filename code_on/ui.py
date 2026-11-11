"""Terminal output: one console, a small palette, username redaction."""
from __future__ import annotations

import re
import sys

from rich.console import Console
from rich.table import Table
from rich.theme import Theme

THEME = Theme({
    "accent": "bold cyan",
    "muted": "grey58",
    "ok": "green",
    "warn": "yellow",
    "err": "bold red",
    "key": "bold",
})

console = Console(theme=THEME, highlight=False, stderr=False)
errconsole = Console(theme=THEME, highlight=False, stderr=True)

_secrets: set[str] = set()


def add_redaction(value: str | None) -> None:
    """Hide a username (or similar) from everything code-on prints or logs."""
    if value and len(value) >= 2:
        _secrets.add(value)


def redact(text: str) -> str:
    for s in sorted(_secrets, key=len, reverse=True):
        text = re.sub(rf"(?<![\w.-]){re.escape(s)}(?![\w-])", "$U", text)
    return text


def info(msg: str) -> None:
    console.print(redact(msg))


def step(msg: str) -> None:
    console.print(f"[accent]›[/] {redact(msg)}")


def ok(msg: str) -> None:
    console.print(f"[ok]✓[/] {redact(msg)}")


def warn(msg: str) -> None:
    errconsole.print(f"[warn]![/] {redact(msg)}")


def error(msg: str) -> None:
    errconsole.print(f"[err]✗[/] {redact(msg)}")


def table(*columns: str, title: str | None = None) -> Table:
    t = Table(title=title, title_justify="left", title_style="bold", box=None,
              header_style="muted", pad_edge=False, padding=(0, 2, 0, 0))
    for c in columns:
        t.add_column(c)
    return t


def human_bytes(n: float | int | None) -> str:
    if not n:
        return "-"
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def human_tokens(n: int | None) -> str:
    if not n:
        return "-"
    return f"{n // 1000}k" if n >= 1000 else str(n)


def is_tty() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()
