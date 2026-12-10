from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from grok_task_agent.tools import (
    MAX_NOTE_CHARS,
    TOOL_SCHEMAS,
    FetchedPage,
    HttpFetcher,
    ToolBox,
    ToolError,
    html_to_text,
)

# --------------------------------------------------------------------------- #
# Local test server (127.0.0.1 only; requires allow_private_hosts=True)
# --------------------------------------------------------------------------- #

PAGE = b"""<html><head><title>Hello &amp; welcome</title><style>p{}</style></head>
<body><h1>Heading</h1><p>First   paragraph.</p><script>alert(1)</script><ul><li>one</li><li>two</li></ul></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, status, ctype, body, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        routes = {
            "/page": (200, "text/html; charset=utf-8", PAGE, None),
            "/big": (200, "text/plain", b"x" * 5000, None),
            "/binary": (200, "image/png", b"\x89PNG....", None),
            "/json": (200, "application/json", b'{"ok": true}', None),
            "/missing": (404, "text/plain", b"nope", None),
            "/to-file": (302, "text/plain", b"", {"Location": "file:///etc/passwd"}),
            "/to-page": (302, "text/plain", b"", {"Location": "/page"}),
        }
        status, ctype, body, extra = routes.get(self.path, (404, "text/plain", b"", None))
        self._send(status, ctype, body, extra)

    def do_POST(self):  # pragma: no cover - must never be called
        raise AssertionError("fetch_url must only GET")


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def box(tmp_path):
    return ToolBox(tmp_path, HttpFetcher(allow_private_hosts=True, max_bytes=1000, timeout=5))


def call(box, tool_name, **args):
    return box.execute(tool_name, json.dumps(args))


# --------------------------------------------------------------------------- #
# HTML extraction and schemas
# --------------------------------------------------------------------------- #


def test_html_to_text_strips_scripts_and_keeps_structure():
    title, text = html_to_text(PAGE.decode())
    assert title == "Hello & welcome"
    assert "# Heading" in text
    assert "First paragraph." in text
    assert "- one" in text and "- two" in text
    assert "alert" not in text and "p{}" not in text


def test_tool_schemas_are_valid_function_definitions():
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    assert names == ["fetch_url", "save_note", "read_note", "list_notes", "finish"]
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        params = schema["function"]["parameters"]
        assert params["type"] == "object"
        assert set(params["required"]) <= set(params["properties"])


# --------------------------------------------------------------------------- #
# fetch_url
# --------------------------------------------------------------------------- #


def test_fetch_url_returns_extracted_text(box, server):
    result = call(box, "fetch_url", url=f"{server}/page")
    assert not result.is_error
    assert "Title: Hello & welcome" in result.content
    assert "First paragraph." in result.content
    assert "<script>" not in result.content
    assert result.summary.startswith("200")


def test_fetch_url_enforces_size_limit(box, server):
    result = call(box, "fetch_url", url=f"{server}/big")
    assert not result.is_error
    assert "cut off" in result.content
    assert "x" * 1000 in result.content
    assert "x" * 1001 not in result.content


def test_fetch_url_clips_text_for_the_model(tmp_path, server):
    box = ToolBox(tmp_path, HttpFetcher(allow_private_hosts=True), max_text_chars=100)
    result = call(box, "fetch_url", url=f"{server}/big")
    assert "clipped to the first 100" in result.content


def test_fetch_url_accepts_json(box, server):
    result = call(box, "fetch_url", url=f"{server}/json")
    assert '{"ok": true}' in result.content


@pytest.mark.parametrize(
    "path, expected",
    [("/binary", "non-text content type"), ("/missing", "HTTP 404"), ("/to-file", "Only http")],
)
def test_fetch_url_errors_are_returned_to_the_model(box, server, path, expected):
    result = call(box, "fetch_url", url=f"{server}{path}")
    assert result.is_error
    assert result.content.startswith("ERROR:")
    assert expected in result.content


def test_fetch_url_follows_safe_redirects(box, server):
    result = call(box, "fetch_url", url=f"{server}/to-page")
    assert not result.is_error
    assert "First paragraph." in result.content


@pytest.mark.parametrize(
    "url, expected",
    [
        ("file:///etc/passwd", "Only http"),
        ("ftp://example.com/x", "Only http"),
        ("javascript:alert(1)", "Only http"),
        ("http://user:pw@example.com/", "credentials"),
        ("http://127.0.0.1:9/", "non-public"),
        ("http://localhost:9/", "non-public"),
        ("http://169.254.169.254/latest/meta-data/", "non-public"),
        ("http://10.0.0.1/", "non-public"),
        ("http://[::1]:9/", "non-public"),
    ],
)
def test_fetch_url_blocks_unsafe_targets(tmp_path, url, expected):
    box = ToolBox(tmp_path, HttpFetcher())  # default: private hosts refused
    result = call(box, "fetch_url", url=url)
    assert result.is_error
    assert expected in result.content


def test_fetch_url_uses_injected_fetcher(tmp_path):
    seen = []

    def fetcher(url):
        seen.append(url)
        return FetchedPage(url=url, status=200, content_type="text/plain", body=b"plain text")

    result = call(ToolBox(tmp_path, fetcher), "fetch_url", url="https://example.com/")
    assert seen == ["https://example.com/"]
    assert "plain text" in result.content


def test_fetch_url_requires_url(box):
    assert call(box, "fetch_url").is_error
    assert call(box, "fetch_url", url="   ").is_error


# --------------------------------------------------------------------------- #
# Notes
# --------------------------------------------------------------------------- #


def test_save_read_list_notes_roundtrip(box, tmp_path):
    assert call(box, "list_notes").content == "(no notes yet)"
    saved = call(box, "save_note", name="findings", content="line one")
    assert not saved.is_error
    assert (tmp_path / "notes" / "findings.md").read_text() == "line one"

    call(box, "save_note", name="findings", content="line two", mode="append")
    assert call(box, "read_note", name="findings").content == "line one\nline two"
    assert call(box, "read_note", name="findings.md").content == "line one\nline two"

    call(box, "save_note", name="raw.txt", content="t")
    listing = call(box, "list_notes").content
    assert "findings.md" in listing and "raw.txt" in listing


def test_save_note_overwrite_is_default(box):
    call(box, "save_note", name="a", content="old")
    call(box, "save_note", name="a", content="new")
    assert call(box, "read_note", name="a").content == "new"


def test_read_missing_note_lists_existing(box):
    call(box, "save_note", name="exists", content="x")
    result = call(box, "read_note", name="missing")
    assert result.is_error
    assert "exists.md" in result.content


def test_note_size_and_mode_validation(box):
    assert call(box, "save_note", name="big", content="x" * (MAX_NOTE_CHARS + 1)).is_error
    assert call(box, "save_note", name="a", content="x", mode="delete").is_error
    call(box, "save_note", name="grow", content="x" * MAX_NOTE_CHARS)
    assert call(box, "save_note", name="grow", content="more", mode="append").is_error


# --------------------------------------------------------------------------- #
# Path traversal and sandbox escapes
# --------------------------------------------------------------------------- #

BAD_NAMES = [
    "../escape",
    "../../etc/passwd",
    "..",
    ".",
    ".hidden",
    "sub/dir",
    "sub\\dir",
    "/etc/passwd",
    "C:\\Windows\\x",
    "notes/../../x",
    "name\x00.md",
    "name.py",
    "name.md.sh",
    "a" * 65,
    "",
    "line\nbreak",
    "~root",
]


@pytest.mark.parametrize("name", BAD_NAMES)
@pytest.mark.parametrize("tool", ["save_note", "read_note"])
def test_note_names_cannot_escape_notes_dir(box, tmp_path, tool, name):
    result = call(box, tool, name=name, content="pwned")
    assert result.is_error
    assert "Invalid note name" in result.content
    # nothing was written anywhere under the workdir or its parent
    assert not (tmp_path / "notes").exists()
    assert not (tmp_path.parent / "escape.md").exists()


def test_non_string_note_name_rejected(box):
    assert call(box, "save_note", name=["a"], content="x").is_error
    assert call(box, "read_note", name=None).is_error


def test_symlinked_note_is_not_followed(box, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "leak.md").symlink_to(secret)

    read = call(box, "read_note", name="leak")
    assert read.is_error and "TOP SECRET" not in read.content
    write = call(box, "save_note", name="leak", content="overwrite")
    assert write.is_error
    assert secret.read_text() == "TOP SECRET"
    assert "leak.md" not in call(box, "list_notes").content


def test_symlinked_notes_dir_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes").symlink_to(outside, target_is_directory=True)
    box = ToolBox(work, HttpFetcher())
    result = call(box, "save_note", name="x", content="y")
    assert result.is_error
    assert list(outside.iterdir()) == []


# --------------------------------------------------------------------------- #
# finish and dispatch errors
# --------------------------------------------------------------------------- #


def test_finish_returns_final_report(box):
    result = call(box, "finish", report="  # Report\n\nDone.  ")
    assert result.is_final
    assert result.final_report == "# Report\n\nDone.\n"


def test_finish_requires_report(box):
    result = call(box, "finish", report="")
    assert result.is_error and not result.is_final


def test_unknown_tool_and_bad_arguments(box):
    unknown = box.execute("delete_everything", "{}")
    assert unknown.is_error and "Unknown tool" in unknown.content
    bad_json = box.execute("read_note", "{not json")
    assert bad_json.is_error and "not valid JSON" in bad_json.content
    not_object = box.execute("read_note", "[1, 2]")
    assert not_object.is_error and "JSON object" in not_object.content


def test_tool_exceptions_never_escape(tmp_path):
    def broken_fetcher(url):
        raise RuntimeError("boom")

    result = call(ToolBox(tmp_path, broken_fetcher), "fetch_url", url="https://example.com")
    assert result.is_error and "internal tool error" in result.content


def test_tool_error_is_exception_type():
    assert issubclass(ToolError, Exception)
