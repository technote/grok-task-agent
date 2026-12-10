"""Command-line entry point.

Exit codes: 0 success, 1 runtime/API error, 2 usage error, 3 step limit reached, 130 interrupted.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

from . import __version__
from .agent import DEFAULT_MAX_STEPS, Agent, StepLimitExceeded
from .client import DEFAULT_BASE_URL, DEFAULT_MODEL, ChatClient, GrokAPIError, GrokClient
from .console import ConsoleReporter
from .demo import DEMO_TASK, DemoFetcher, ScriptedGrokClient
from .tools import Fetcher, HttpFetcher, ToolBox

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_STEP_LIMIT = 3
EXIT_INTERRUPTED = 130
MAX_TASK_CHARS = 4000


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-task-agent",
        description="Give Grok a research task; it plans, calls sandboxed tools, and returns a Markdown report.",
        epilog=(
            "The step log goes to stderr; the final report goes to stdout (or --output). "
            "Without XAI_API_KEY the agent runs an offline, scripted demo."
        ),
    )
    parser.add_argument("task", nargs="?", help="what to research (optional in demo mode)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Grok model name (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=DEFAULT_MAX_STEPS,
        help=f"maximum model turns before giving up (default: {DEFAULT_MAX_STEPS})",
    )
    parser.add_argument("-o", "--output", type=Path, help="write the report to this file instead of stdout")
    parser.add_argument("--demo", action="store_true", help="run the offline scripted demo (no API key, no network)")
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("."),
        help="working directory; notes are stored in <workdir>/notes/ (default: current directory)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"API base URL (default: $XAI_BASE_URL or {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--timeout", type=_positive_float, default=120.0, help="seconds to wait for each API response (default: 120)"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="hide the step log (errors are still shown)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    parser = build_parser()
    args = parser.parse_args(argv)
    reporter = ConsoleReporter(sys.stderr, quiet=args.quiet)

    api_key = env.get("XAI_API_KEY", "").strip()
    demo = args.demo
    if not demo and not api_key:
        demo = True
        reporter.notice(
            "XAI_API_KEY is not set, so running in DEMO mode: scripted Grok responses, bundled sample pages, "
            "no network. Data is fictional. Set XAI_API_KEY to use the live Grok API."
        )

    task = (args.task or "").strip()
    if demo:
        if task and task != DEMO_TASK:
            reporter.notice("Demo mode replays a scripted run of the built-in task; your task text is not used.")
        task = DEMO_TASK
    elif not task:
        reporter.error('a task is required in live mode, e.g. grok-task-agent "Summarize recent news about X"')
        return EXIT_USAGE
    if len(task) > MAX_TASK_CHARS:
        reporter.error(f"the task is too long ({len(task):,} > {MAX_TASK_CHARS:,} characters)")
        return EXIT_USAGE

    if not args.workdir.is_dir():
        reporter.error(f"--workdir {args.workdir} is not an existing directory")
        return EXIT_USAGE
    if args.output is not None and not args.output.resolve().parent.is_dir():
        reporter.error(f"cannot write --output {args.output}: the parent directory does not exist")
        return EXIT_USAGE

    client: ChatClient
    fetcher: Fetcher
    if demo:
        client, fetcher = ScriptedGrokClient(), DemoFetcher()
        mode = "demo mode (scripted Grok, offline, fictional data)"
    else:
        base_url = args.base_url or env.get("XAI_BASE_URL") or DEFAULT_BASE_URL
        try:
            client = GrokClient(api_key, model=args.model, base_url=base_url, timeout=args.timeout)
        except GrokAPIError as exc:
            reporter.error(str(exc))
            return EXIT_ERROR
        fetcher = HttpFetcher()
        mode = f"live | model {args.model}"

    agent = Agent(client, ToolBox(args.workdir, fetcher), max_steps=args.max_steps, reporter=reporter)
    reporter.start(task, mode, args.max_steps)
    try:
        result = agent.run(task)
    except StepLimitExceeded as exc:
        reporter.error(str(exc))
        return EXIT_STEP_LIMIT
    except GrokAPIError as exc:
        reporter.error(str(exc))
        return EXIT_ERROR
    except KeyboardInterrupt:
        reporter.error("interrupted")
        return EXIT_INTERRUPTED

    if args.output is not None:
        try:
            args.output.write_text(result.report, encoding="utf-8")
        except OSError as exc:
            reporter.error(f"could not write {args.output}: {exc.strerror or exc}")
            return EXIT_ERROR
        reporter.notice(f"report written to {args.output}")
    else:
        sys.stdout.write(result.report)
        sys.stdout.flush()
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
