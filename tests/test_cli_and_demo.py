from __future__ import annotations

import socket

import pytest

from fakes import FakeClient, assistant, tool_call
from grok_task_agent import cli
from grok_task_agent.demo import DEMO_PAGES, DEMO_SCRIPT, DemoFetcher, ScriptedGrokClient
from grok_task_agent.tools import ToolBox


@pytest.fixture
def no_network(monkeypatch):
    """Fail loudly if anything tries to open a socket or resolve a host."""

    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


def run(argv, env=None):
    return cli.main(argv, env={} if env is None else env)


# --------------------------------------------------------------------------- #
# Demo mode
# --------------------------------------------------------------------------- #


def test_demo_runs_to_completion_offline(tmp_path, capsys, no_network):
    code = run(["--demo", "--workdir", str(tmp_path)])
    out, err = capsys.readouterr()

    assert code == cli.EXIT_OK
    assert out.startswith("# Grok for Builders: Current Status (Demo Report)")
    assert "fictional" in out.lower()
    assert "## Sources" in out
    # step log on stderr shows plan, tool calls, results and completion
    assert "[step 1/12]" in err and "plan" in err
    assert "fetch_url" in err and "save_note" in err and "finish" in err
    assert f"[step {len(DEMO_SCRIPT)}/12]" in err
    assert "done: final report after 6 step(s)" in err
    assert "ERROR" not in err and "error:" not in err
    # notes were really written by the real tools, inside the workdir
    notes = sorted(p.name for p in (tmp_path / "notes").iterdir())
    assert notes == ["community-sentiment.md", "program-facts.md"]
    assert "API capabilities" in (tmp_path / "notes" / "program-facts.md").read_text()


def test_missing_api_key_switches_to_demo_automatically(tmp_path, capsys, no_network):
    code = run(["Some other task", "--workdir", str(tmp_path)], env={"XAI_API_KEY": "  "})
    out, err = capsys.readouterr()
    assert code == cli.EXIT_OK
    assert "XAI_API_KEY is not set" in err and "DEMO mode" in err
    assert "your task text is not used" in err
    assert "Demo Report" in out


def test_demo_flag_wins_even_with_key(tmp_path, capsys, no_network):
    assert run(["--demo", "--workdir", str(tmp_path)], env={"XAI_API_KEY": "xai-something"}) == 0
    _, err = capsys.readouterr()
    assert "XAI_API_KEY is not set" not in err
    assert "demo mode" in err


def test_demo_writes_output_file(tmp_path, capsys, no_network):
    target = tmp_path / "report.md"
    assert run(["--demo", "-q", "--workdir", str(tmp_path), "--output", str(target)]) == 0
    out, err = capsys.readouterr()
    assert out == ""
    assert "[step" not in err  # --quiet hides the step log
    assert "report written to" in err
    assert target.read_text().startswith("# Grok for Builders")


def test_demo_respects_step_limit(tmp_path, capsys, no_network):
    code = run(["--demo", "--max-steps", "2", "--workdir", str(tmp_path)])
    out, err = capsys.readouterr()
    assert code == cli.EXIT_STEP_LIMIT
    assert out == ""
    assert "Step limit reached (2 steps)" in err


def test_demo_fetcher_is_offline_only(tmp_path):
    box = ToolBox(tmp_path, DemoFetcher())
    assert box.execute("fetch_url", '{"url": "https://example.com"}').is_error
    assert box.execute("fetch_url", '{"url": "demo://nope"}').is_error
    for url in DEMO_PAGES:
        result = box.execute("fetch_url", f'{{"url": "{url}"}}')
        assert not result.is_error
        assert "FICTIONAL" in result.content


def test_scripted_client_repeats_final_turn_when_exhausted():
    client = ScriptedGrokClient()
    history = [{"role": "assistant"}] * 50
    message = client.chat(history, []).message
    assert message["tool_calls"][0]["function"]["name"] == "finish"


# --------------------------------------------------------------------------- #
# Live mode wiring and usage errors (no real API calls)
# --------------------------------------------------------------------------- #


def test_live_mode_uses_grok_client_with_options(tmp_path, capsys, monkeypatch):
    created = {}

    class StubGrokClient(FakeClient):
        def __init__(self, api_key, *, model, base_url, timeout):
            created.update(api_key=api_key, model=model, base_url=base_url, timeout=timeout)
            super().__init__([assistant("plan", tool_call("finish", {"report": "# Live report"}))])

    monkeypatch.setattr(cli, "GrokClient", StubGrokClient)
    code = run(
        ["Research X", "--model", "grok-4-fast", "--timeout", "30", "--workdir", str(tmp_path)],
        env={"XAI_API_KEY": "xai-abc", "XAI_BASE_URL": "https://alt.example/v1"},
    )
    out, err = capsys.readouterr()
    assert code == 0
    assert out == "# Live report\n"
    assert created == {"api_key": "xai-abc", "model": "grok-4-fast", "base_url": "https://alt.example/v1", "timeout": 30.0}
    assert "live | model grok-4-fast" in err


def test_live_mode_api_error_exit_code(tmp_path, capsys, monkeypatch):
    from grok_task_agent.client import GrokAPIError

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, messages, tools):
            raise GrokAPIError("xAI API error (HTTP 401): bad key")

    monkeypatch.setattr(cli, "GrokClient", FailingClient)
    code = run(["Research X", "--workdir", str(tmp_path)], env={"XAI_API_KEY": "xai-abc"})
    _, err = capsys.readouterr()
    assert code == cli.EXIT_ERROR
    assert "error: xAI API error (HTTP 401)" in err
    assert "Traceback" not in err


def test_live_mode_requires_task(capsys):
    assert run([], env={"XAI_API_KEY": "xai-abc"}) == cli.EXIT_USAGE
    assert "a task is required" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--demo", "--max-steps", "0"],
        ["--demo", "--max-steps", "abc"],
        ["--demo", "--timeout", "-1"],
        ["--unknown-flag"],
    ],
)
def test_invalid_arguments_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as info:
        run(argv)
    assert info.value.code == 2


def test_bad_workdir_and_output_paths(tmp_path, capsys):
    assert run(["--demo", "--workdir", str(tmp_path / "missing")]) == cli.EXIT_USAGE
    assert run(["--demo", "--workdir", str(tmp_path), "-o", str(tmp_path / "no" / "r.md")]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "not an existing directory" in err and "parent directory does not exist" in err


def test_task_too_long(capsys):
    assert run(["x" * 5000], env={"XAI_API_KEY": "k"}) == cli.EXIT_USAGE


def test_module_entry_point_runs_demo(tmp_path):
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "grok_task_agent", "--demo", "--workdir", str(tmp_path)],
        capture_output=True,
        text=True,
        env={"PATH": "", "PYTHONPATH": str(__import__("pathlib").Path(cli.__file__).parents[1])},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Demo Report" in proc.stdout
