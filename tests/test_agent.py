from __future__ import annotations

import pytest

from fakes import FakeClient, assistant, tool_call
from grok_task_agent.agent import CONTINUE_NUDGE, FINAL_STEP_REMINDER, Agent, StepLimitExceeded
from grok_task_agent.console import Reporter
from grok_task_agent.tools import FetchedPage, ToolBox


def page_fetcher(url):
    return FetchedPage(url=url, status=200, content_type="text/html", body=b"<title>T</title><p>Body text</p>")


@pytest.fixture
def toolbox(tmp_path):
    return ToolBox(tmp_path, page_fetcher)


class RecordingReporter(Reporter):
    def __init__(self):
        self.events = []

    def step(self, number, max_steps):
        self.events.append(("step", number))

    def thought(self, text, *, is_plan):
        self.events.append(("plan" if is_plan else "think", text))

    def tool_call(self, name, arguments):
        self.events.append(("call", name))

    def tool_result(self, result):
        self.events.append(("result", result.is_error))


def test_agent_runs_plan_tools_and_finish(toolbox, tmp_path):
    client = FakeClient(
        [
            assistant("1. fetch\n2. note\n3. finish", tool_call("fetch_url", {"url": "https://example.com"}, "c1")),
            assistant(
                "Saving a note.",
                tool_call("save_note", {"name": "n", "content": "Body text"}, "c2"),
                tool_call("list_notes", {}, "c3"),
            ),
            assistant(None, tool_call("finish", {"report": "# Done"}, "c4")),
        ]
    )
    reporter = RecordingReporter()
    result = Agent(client, toolbox, max_steps=5, reporter=reporter).run("task")

    assert result.report == "# Done\n"
    assert result.steps == 3
    assert result.tool_calls == 4
    assert result.usage == {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45}
    assert (tmp_path / "notes" / "n.md").read_text() == "Body text"

    # first request: system prompt with the step budget + user task
    first = client.requests[0]
    assert first[0]["role"] == "system" and "at most 5 steps" in first[0]["content"]
    assert first[1] == {"role": "user", "content": "task"}

    # tool results are fed back with matching ids, in order
    second = client.requests[1]
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert "Body text" in second[-1]["content"]
    third = client.requests[2]
    assert [m.get("tool_call_id") for m in third[-2:]] == ["c2", "c3"]

    kinds = [e[0] for e in reporter.events]
    assert kinds.count("plan") == 1 and kinds.count("think") == 1
    assert kinds.count("call") == 4


def test_tool_errors_are_fed_back_and_loop_continues(toolbox):
    client = FakeClient(
        [
            assistant("Trying a bad note name.", tool_call("read_note", {"name": "../secret"}, "c1")),
            assistant("Recovering.", tool_call("finish", {"report": "ok"}, "c2")),
        ]
    )
    result = Agent(client, toolbox).run("task")
    assert result.report == "ok\n"
    tool_msg = client.requests[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"].startswith("ERROR:")


def test_text_only_reply_gets_nudged(toolbox):
    client = FakeClient(
        [
            assistant("Let me think about this first."),
            assistant(None, tool_call("finish", {"report": "done"})),
        ]
    )
    result = Agent(client, toolbox).run("task")
    assert result.steps == 2
    assert client.requests[1][-1] == {"role": "user", "content": CONTINUE_NUDGE}


def test_step_limit_raises(toolbox):
    looping = [assistant("again", tool_call("list_notes", {}, f"c{i}")) for i in range(3)]
    client = FakeClient(looping)
    with pytest.raises(StepLimitExceeded, match="3 steps"):
        Agent(client, toolbox, max_steps=3).run("task")
    assert len(client.requests) == 3


def test_final_step_reminder_is_sent(toolbox):
    client = FakeClient(
        [
            assistant("step", tool_call("list_notes", {}, "a")),
            assistant(None, tool_call("finish", {"report": "r"}, "b")),
        ]
    )
    Agent(client, toolbox, max_steps=2).run("task")
    assert client.requests[0][-1]["content"] == "task"
    assert client.requests[1][-1] == {"role": "user", "content": FINAL_STEP_REMINDER}


def test_finish_with_empty_report_does_not_end_run(toolbox):
    client = FakeClient(
        [
            assistant(None, tool_call("finish", {"report": ""}, "a")),
            assistant(None, tool_call("finish", {"report": "real"}, "b")),
        ]
    )
    result = Agent(client, toolbox).run("task")
    assert result.report == "real\n" and result.steps == 2


def test_tool_calls_without_ids_and_dict_arguments_are_normalized(toolbox):
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": "plan"}],
        "tool_calls": [{"function": {"name": "finish", "arguments": {"report": "dict args"}}}],
    }
    from grok_task_agent.client import ChatResponse

    client = FakeClient([ChatResponse(message=message)])
    result = Agent(client, toolbox).run("task")
    assert result.report == "dict args\n"
    sent = result.messages[2]
    assert sent["content"] == "plan"
    assert sent["tool_calls"][0]["id"] == "call_1_0"
    assert isinstance(sent["tool_calls"][0]["function"]["arguments"], str)


def test_max_steps_must_be_positive(toolbox):
    with pytest.raises(ValueError):
        Agent(FakeClient([]), toolbox, max_steps=0)
