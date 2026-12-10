"""The agent's tools, deliberately limited to safe, auditable operations.

* ``fetch_url``  - HTTP(S) GET only, size cap, total timeout, public hosts only,
                   text content types only, HTML reduced to plain text.
* ``save_note`` / ``read_note`` / ``list_notes`` - flat files inside
                   ``<workdir>/notes/`` only; names are validated against a strict
                   allow-list so path traversal and symlink escapes are impossible.
* ``finish``     - hands the final Markdown report back and ends the run.

Every failure is raised as :class:`ToolError` and turned into an ``ERROR: ...``
tool message, so the model can read it and recover instead of crashing the run.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

from . import __version__

MAX_FETCH_BYTES = 1_000_000  # raw bytes read from the network
FETCH_TIMEOUT_SECONDS = 15.0  # total budget per fetch, not per socket read
MAX_TEXT_CHARS = 12_000  # extracted text handed to the model
MAX_REDIRECTS = 5
MAX_NOTE_CHARS = 50_000
MAX_NOTES = 100
MAX_REPORT_CHARS = 100_000
USER_AGENT = f"grok-task-agent/{__version__} (+https://github.com/technote/grok-task-agent)"

NOTE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}(?:\.(?:md|txt))?")
TEXT_CONTENT_TYPES = (
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/rss+xml",
    "application/atom+xml",
)


class ToolError(Exception):
    """A recoverable tool failure; the message is shown to the model."""


@dataclass
class ToolResult:
    content: str  # what the model sees as the tool message
    summary: str  # one line for the human-readable step log
    is_error: bool = False
    final_report: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_report is not None


@dataclass
class FetchedPage:
    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool = False
    charset: str | None = None


Fetcher = Callable[[str], FetchedPage]


# --------------------------------------------------------------------------- #
# HTML -> text (standard library only)
# --------------------------------------------------------------------------- #

_SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe", "object"}
_BLOCK_TAGS = {
    "p", "div", "br", "hr", "li", "ul", "ol", "dl", "dt", "dd", "table", "tr",
    "section", "article", "header", "footer", "nav", "main", "aside", "pre",
    "blockquote", "figure", "figcaption", "form", "h1", "h2", "h3", "h4", "h5", "h6",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif not self._skip_depth:
            if tag in _BLOCK_TAGS:
                self.parts.append("\n")
            if tag == "li":
                self.parts.append("- ")
            elif tag in ("td", "th"):
                self.parts.append(" | ")
            elif len(tag) == 2 and tag[0] == "h" and tag[1] in "123456":
                self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif not self._skip_depth and tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return ``(title, text)`` extracted from an HTML document."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in "".join(parser.parts).split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return title, text


def _decode(body: bytes, charset: str | None) -> str:
    try:
        return body.decode(charset or "utf-8", errors="replace")
    except LookupError:  # unknown charset label
        return body.decode("utf-8", errors="replace")


def _is_text_type(content_type: str) -> bool:
    return content_type.startswith("text/") or content_type in TEXT_CONTENT_TYPES


# --------------------------------------------------------------------------- #
# Live HTTP fetcher
# --------------------------------------------------------------------------- #


def ensure_public_host(host: str, port: int) -> None:
    """Refuse hosts that resolve to loopback, private, link-local or other
    non-global addresses (basic SSRF protection)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise ToolError(f"Could not resolve host {host!r}") from exc
    for info in infos:
        ip = ipaddress.ip_address(str(info[4][0]).split("%", 1)[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        if not ip.is_global:
            raise ToolError(f"Refusing to fetch {host!r}: it resolves to a non-public address ({ip})")


class HttpFetcher:
    """GET-only fetcher built on ``urllib``. Every redirect hop is re-validated."""

    def __init__(
        self,
        *,
        timeout: float = FETCH_TIMEOUT_SECONDS,
        max_bytes: int = MAX_FETCH_BYTES,
        allow_private_hosts: bool = False,
    ) -> None:
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.allow_private_hosts = allow_private_hosts

    def check_url(self, url: str) -> None:
        try:
            parts = urllib.parse.urlsplit(url)
            port = parts.port
        except ValueError as exc:
            raise ToolError(f"Invalid URL: {exc}") from exc
        if parts.scheme not in ("http", "https"):
            raise ToolError("Only http:// and https:// URLs can be fetched")
        if not parts.hostname:
            raise ToolError("URL has no host")
        if parts.username or parts.password:
            raise ToolError("URLs with embedded credentials are not allowed")
        if not self.allow_private_hosts:
            ensure_public_host(parts.hostname, port or (443 if parts.scheme == "https" else 80))

    def __call__(self, url: str) -> FetchedPage:
        self.check_url(url)
        opener = urllib.request.build_opener(_ValidatingRedirectHandler(self))
        request = urllib.request.Request(
            url,
            method="GET",
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.1",
            },
        )
        deadline = time.monotonic() + self.timeout
        try:
            with opener.open(request, timeout=self.timeout) as resp:
                content_type = resp.headers.get_content_type()
                if not _is_text_type(content_type):
                    raise ToolError(f"Refusing non-text content type {content_type!r}")
                chunks: list[bytes] = []
                total = 0
                while total <= self.max_bytes:
                    if time.monotonic() > deadline:
                        raise ToolError(f"Timed out after {self.timeout:g}s while reading {url}")
                    chunk = resp.read(min(64 * 1024, self.max_bytes + 1 - total))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                body = b"".join(chunks)
                return FetchedPage(
                    url=resp.geturl(),
                    status=resp.status,
                    content_type=content_type,
                    body=body[: self.max_bytes],
                    truncated=len(body) > self.max_bytes,
                    charset=resp.headers.get_content_charset(),
                )
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                # urllib refuses redirects to non-http(s) schemes itself.
                raise ToolError(
                    "Only http:// and https:// URLs can be fetched "
                    f"(redirect from {url} was refused: HTTP {exc.code})"
                ) from None
            raise ToolError(f"HTTP {exc.code} {exc.reason} for {url}") from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ToolError):
                raise exc.reason from None
            raise ToolError(f"Could not fetch {url}: {exc.reason}") from None
        except (TimeoutError, socket.timeout):
            raise ToolError(f"Timed out after {self.timeout:g}s fetching {url}") from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise ToolError(f"Could not fetch {url}: {type(exc).__name__}: {exc}") from None


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def __init__(self, fetcher: HttpFetcher) -> None:
        super().__init__()
        self._fetcher = fetcher

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._fetcher.check_url(newurl)  # a redirect must not reach a private host
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# --------------------------------------------------------------------------- #
# Tool schemas (OpenAI / xAI function-calling format)
# --------------------------------------------------------------------------- #


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_NOTE_NAME_SCHEMA = {
    "type": "string",
    "description": "Flat file name: 1-64 chars of letters, digits, '-' or '_', optionally ending in .md or .txt. No directories.",
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    _fn(
        "fetch_url",
        "HTTP GET a public web page and return its readable text (HTML is converted to plain text). "
        f"Responses are capped at {MAX_FETCH_BYTES // 1000} KB and the text at {MAX_TEXT_CHARS:,} characters.",
        {"url": {"type": "string", "description": "Absolute http:// or https:// URL."}},
        ["url"],
    ),
    _fn(
        "save_note",
        "Save research notes to the agent's notes/ folder so they can be re-read later in the run.",
        {
            "name": _NOTE_NAME_SCHEMA,
            "content": {"type": "string", "description": "Markdown text to store."},
            "mode": {
                "type": "string",
                "enum": ["overwrite", "append"],
                "description": "overwrite (default) replaces the note; append adds to the end.",
            },
        },
        ["name", "content"],
    ),
    _fn("read_note", "Read a note previously saved with save_note.", {"name": _NOTE_NAME_SCHEMA}, ["name"]),
    _fn("list_notes", "List saved notes with their sizes.", {}, []),
    _fn(
        "finish",
        "Submit the final report and end the task. Call exactly once, when the research is complete.",
        {"report": {"type": "string", "description": "The complete final report in Markdown, with sources."}},
        ["report"],
    ),
]


# --------------------------------------------------------------------------- #
# Tool box
# --------------------------------------------------------------------------- #


def parse_arguments(raw: Any) -> dict[str, Any]:
    """Tool-call arguments arrive as a JSON string; accept dicts too."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ToolError("Tool arguments must be a JSON object")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolError(f"Tool arguments are not valid JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise ToolError("Tool arguments must be a JSON object")
    return value


def _require_str(args: dict[str, Any], key: str, *, max_len: int, allow_empty: bool = False) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ToolError(f"Missing or non-string argument {key!r}")
    if not allow_empty and not value.strip():
        raise ToolError(f"Argument {key!r} must not be empty")
    if len(value) > max_len:
        raise ToolError(f"Argument {key!r} is too long ({len(value):,} > {max_len:,} characters)")
    return value


class ToolBox:
    """Dispatches tool calls by name. All file access is confined to ``workdir/notes``."""

    def __init__(self, workdir: str | Path, fetcher: Fetcher | None = None, *, max_text_chars: int = MAX_TEXT_CHARS):
        self.workdir = Path(workdir).resolve()
        self.notes_dir = self.workdir / "notes"
        self.fetcher: Fetcher = fetcher if fetcher is not None else HttpFetcher()
        self.max_text_chars = max_text_chars
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolResult]] = {
            "fetch_url": self._fetch_url,
            "save_note": self._save_note,
            "read_note": self._read_note,
            "list_notes": self._list_notes,
            "finish": self._finish,
        }

    @staticmethod
    def schemas() -> list[dict[str, Any]]:
        return json.loads(json.dumps(TOOL_SCHEMAS))  # deep copy

    @property
    def names(self) -> list[str]:
        return list(self._handlers)

    def execute(self, name: str, arguments: Any) -> ToolResult:
        handler = self._handlers.get(name)
        try:
            if handler is None:
                raise ToolError(f"Unknown tool {name!r}. Available tools: {', '.join(self._handlers)}")
            return handler(parse_arguments(arguments))
        except ToolError as exc:
            return ToolResult(content=f"ERROR: {exc}", summary=f"error: {exc}", is_error=True)
        except Exception as exc:  # defensive: a tool bug must not kill the run
            msg = f"internal tool error ({type(exc).__name__})"
            return ToolResult(content=f"ERROR: {msg}", summary=f"error: {msg}", is_error=True)

    # -- fetch_url -------------------------------------------------------------

    def _fetch_url(self, args: dict[str, Any]) -> ToolResult:
        url = _require_str(args, "url", max_len=2048).strip()
        page = self.fetcher(url)
        decoded = _decode(page.body, page.charset)
        if page.content_type in ("text/html", "application/xhtml+xml"):
            title, text = html_to_text(decoded)
        else:
            title, text = "", decoded.strip()
        clipped = len(text) > self.max_text_chars
        notes = []
        if page.truncated:
            notes.append("the response exceeded the download limit and was cut off")
        if clipped:
            notes.append(f"text clipped to the first {self.max_text_chars:,} of {len(text):,} characters")
        header = [f"URL: {page.url}", f"Status: {page.status}", f"Content-Type: {page.content_type}"]
        if title:
            header.append(f"Title: {title}")
        if notes:
            header.append("Note: " + "; ".join(notes))
        content = "\n".join(header) + "\n\n" + (text[: self.max_text_chars] or "(no readable text)")
        label = f'"{title}"' if title else page.url
        summary = f"{page.status} {label} ({len(text):,} chars{', clipped' if clipped or page.truncated else ''})"
        return ToolResult(content=content, summary=summary)

    # -- notes -----------------------------------------------------------------

    def _note_path(self, name: Any) -> Path:
        if not isinstance(name, str) or not NOTE_NAME_RE.fullmatch(name):
            raise ToolError(
                "Invalid note name. Use 1-64 letters, digits, '-' or '_' (optionally ending in .md or .txt); "
                "paths and '..' are not allowed."
            )
        if "." not in name:
            name += ".md"
        if self.notes_dir.is_symlink():
            raise ToolError("notes/ is a symlink; refusing to use it")
        path = self.notes_dir / name
        if path.is_symlink():
            raise ToolError("Refusing to follow a symlink inside notes/")
        # Defence in depth: the resolved path must sit directly inside notes/.
        if path.resolve().parent != self.notes_dir.resolve():
            raise ToolError("Note path escapes the notes/ directory")
        return path

    def _existing_notes(self) -> list[Path]:
        if not self.notes_dir.is_dir() or self.notes_dir.is_symlink():
            return []
        return sorted(p for p in self.notes_dir.iterdir() if p.is_file() and not p.is_symlink())

    def _save_note(self, args: dict[str, Any]) -> ToolResult:
        path = self._note_path(args.get("name"))
        content = _require_str(args, "content", max_len=MAX_NOTE_CHARS)
        mode = args.get("mode") or "overwrite"
        if mode not in ("overwrite", "append"):
            raise ToolError("mode must be 'overwrite' or 'append'")
        if not path.exists() and len(self._existing_notes()) >= MAX_NOTES:
            raise ToolError(f"Note limit reached ({MAX_NOTES} notes)")
        if mode == "append" and path.exists():
            existing = path.read_text(encoding="utf-8")
            sep = "" if not existing or existing.endswith("\n") else "\n"
            content = existing + sep + content
            if len(content) > MAX_NOTE_CHARS:
                raise ToolError(f"Note would exceed {MAX_NOTE_CHARS:,} characters")
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        verb = "appended to" if mode == "append" else "saved"
        return ToolResult(
            content=f"Note {path.name} {verb} ({len(content):,} characters total).",
            summary=f"{verb} notes/{path.name} ({len(content):,} chars)",
        )

    def _read_note(self, args: dict[str, Any]) -> ToolResult:
        path = self._note_path(args.get("name"))
        if not path.is_file():
            available = ", ".join(p.name for p in self._existing_notes()) or "none"
            raise ToolError(f"Note {path.name} does not exist. Existing notes: {available}")
        text = path.read_text(encoding="utf-8")
        return ToolResult(content=text, summary=f"read notes/{path.name} ({len(text):,} chars)")

    def _list_notes(self, args: dict[str, Any]) -> ToolResult:
        notes = self._existing_notes()
        if not notes:
            return ToolResult(content="(no notes yet)", summary="0 notes")
        lines = [f"- {p.name} ({p.stat().st_size:,} bytes)" for p in notes]
        return ToolResult(content="\n".join(lines), summary=f"{len(notes)} note(s): " + ", ".join(p.name for p in notes))

    # -- finish ----------------------------------------------------------------

    def _finish(self, args: dict[str, Any]) -> ToolResult:
        report = _require_str(args, "report", max_len=MAX_REPORT_CHARS).strip() + "\n"
        return ToolResult(
            content="Report accepted. The task is complete.",
            summary=f"final report submitted ({len(report):,} chars)",
            final_report=report,
        )
