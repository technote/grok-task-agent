"""Human-readable step log, written to stderr so stdout stays a clean report."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, TextIO

from .tools import ToolResult


class Reporter:
    """No-op base class; the agent calls these hooks as it runs."""

    def start(self, task: str, mode: str, max_steps: int) -> None: ...
    def step(self, number: int, max_steps: int) -> None: ...
    def thought(self, text: str, *, is_plan: bool) -> None: ...
    def tool_call(self, name: str, arguments: Any) -> None: ...
    def tool_result(self, result: ToolResult) -> None: ...
    def info(self, text: str) -> None: ...
    def done(self, steps: int, tool_calls: int, usage: dict[str, Any] | None) -> None: ...


def describe_call(name: str, arguments: Any, limit: int = 110) -> str:
    """Compact one-line rendering of a tool call (long payloads are summarised)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            return f"{name}(<invalid JSON arguments>)"
    if not isinstance(arguments, dict):
        return f"{name}(<invalid arguments>)"
    parts = []
    for key, value in arguments.items():
        if key in ("content", "report") and isinstance(value, str):
            parts.append(f"{key}=<{len(value):,} chars>")
        else:
            parts.append(f"{key}={json.dumps(value, ensure_ascii=False)}")
    text = f"{name}(" + ", ".join(parts) + ")"
    return text if len(text) <= limit else text[: limit - 3] + "..."


class ConsoleReporter(Reporter):
    COLORS = {"dim": "2", "bold": "1", "cyan": "36", "green": "32", "red": "31", "yellow": "33", "magenta": "35"}

    def __init__(self, stream: TextIO | None = None, *, quiet: bool = False, color: bool | None = None) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.quiet = quiet
        if color is None:
            color = hasattr(self.stream, "isatty") and self.stream.isatty() and "NO_COLOR" not in os.environ
        self.color = color

    # -- formatting helpers ----------------------------------------------------

    def _c(self, text: str, style: str) -> str:
        return f"\033[{self.COLORS[style]}m{text}\033[0m" if self.color else text

    def _write(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)

    def _block(self, label: str, style: str, text: str) -> None:
        pad = " " * 8
        for i, line in enumerate(text.splitlines() or [""]):
            prefix = self._c(f"{label:<7}", style) + " " if i == 0 else pad
            self._write(f"  {prefix}{self._c('|', 'dim')} {line}")

    # -- always shown ----------------------------------------------------------

    def notice(self, text: str) -> None:
        self._write(self._c("note:", "yellow") + " " + text)

    def error(self, text: str) -> None:
        self._write(self._c("error:", "red") + " " + text)

    # -- step log (hidden with --quiet) ----------------------------------------

    def start(self, task: str, mode: str, max_steps: int) -> None:
        if self.quiet:
            return
        self._write(self._c("grok-task-agent", "bold") + f" | {mode} | max {max_steps} steps")
        self._write(self._c("task: ", "dim") + task)

    def step(self, number: int, max_steps: int) -> None:
        if not self.quiet:
            self._write()
            self._write(self._c(f"[step {number}/{max_steps}]", "cyan"))

    def thought(self, text: str, *, is_plan: bool) -> None:
        if self.quiet:
            return
        text = text.strip()
        if not is_plan and len(text) > 600:
            text = text[:597] + "..."
        self._block("plan" if is_plan else "think", "magenta", text)

    def tool_call(self, name: str, arguments: Any) -> None:
        if not self.quiet:
            self._block("call", "yellow", describe_call(name, arguments))

    def tool_result(self, result: ToolResult) -> None:
        if not self.quiet:
            self._block("result", "red" if result.is_error else "green", result.summary)

    def info(self, text: str) -> None:
        if not self.quiet:
            self._block("info", "dim", text)

    def done(self, steps: int, tool_calls: int, usage: dict[str, Any] | None) -> None:
        if self.quiet:
            return
        tokens = ""
        if usage and usage.get("total_tokens"):
            tokens = f", {usage['total_tokens']:,} tokens"
        self._write()
        self._write(self._c("done:", "green") + f" final report after {steps} step(s), {tool_calls} tool call(s){tokens}")
