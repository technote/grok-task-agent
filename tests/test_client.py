from __future__ import annotations

import pytest

from fakes import FakeHTTPResponse, FakeSession
from grok_task_agent.client import DEFAULT_MODEL, GrokAPIError, GrokClient

KEY = "xai-test-key-not-real"
OK = FakeHTTPResponse(
    200,
    {
        "model": "grok-4",
        "choices": [{"message": {"role": "assistant", "content": "hi"}}],
        "usage": {"total_tokens": 7},
    },
)


def make(*responses, **kwargs):
    session = FakeSession(*responses)
    sleeps = []
    client = GrokClient(KEY, session=session, sleep=sleeps.append, **kwargs)
    return client, session, sleeps


def test_successful_call_sends_openai_compatible_payload():
    client, session, _ = make(OK)
    tools = [{"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}]
    resp = client.chat([{"role": "user", "content": "x"}], tools)

    assert resp.message["content"] == "hi"
    assert resp.usage == {"total_tokens": 7}
    post = session.posts[0]
    assert post["url"] == "https://api.x.ai/v1/chat/completions"
    assert post["headers"]["Authorization"] == f"Bearer {KEY}"
    assert post["json"]["model"] == DEFAULT_MODEL == "grok-4"
    assert post["json"]["tools"] == tools and post["json"]["tool_choice"] == "auto"


def test_model_and_base_url_are_configurable():
    client, session, _ = make(OK, model="grok-4-fast", base_url="https://proxy.example/v1/")
    client.chat([], [])
    assert session.posts[0]["url"] == "https://proxy.example/v1/chat/completions"
    assert session.posts[0]["json"]["model"] == "grok-4-fast"
    assert "tools" not in session.posts[0]["json"]


def test_retries_on_rate_limit_then_succeeds():
    client, session, sleeps = make(FakeHTTPResponse(429, {"error": "slow down"}, headers={"Retry-After": "1"}), OK)
    assert client.chat([], []).message["content"] == "hi"
    assert len(session.posts) == 2
    assert sleeps == [1.0]


def test_retries_on_network_error_then_gives_up():
    client, session, sleeps = make(ConnectionError("down"), ConnectionError("down"), ConnectionError("down"))
    with pytest.raises(GrokAPIError, match="Network error"):
        client.chat([], [])
    assert len(session.posts) == 3 and len(sleeps) == 2


@pytest.mark.parametrize(
    "status, body, hint",
    [
        (401, {"error": f"Incorrect API key provided: {KEY}"}, "XAI_API_KEY"),
        (404, {"error": {"message": "model not found"}}, "--model"),
        (400, None, "--model"),
    ],
)
def test_http_errors_are_readable_and_never_leak_the_key(status, body, hint):
    client, _, _ = make(FakeHTTPResponse(status, body, text="raw body"))
    with pytest.raises(GrokAPIError) as info:
        client.chat([], [])
    message = str(info.value)
    assert f"HTTP {status}" in message
    assert hint in message
    assert KEY not in message
    assert KEY not in repr(client)


def test_server_error_after_retries():
    client, session, _ = make(*(FakeHTTPResponse(503, None, text="unavailable") for _ in range(3)))
    with pytest.raises(GrokAPIError, match="HTTP 503"):
        client.chat([], [])
    assert len(session.posts) == 3


@pytest.mark.parametrize("body", [None, {"choices": []}, {"choices": [{"message": "text"}]}])
def test_malformed_responses(body):
    client, _, _ = make(FakeHTTPResponse(200, body))
    with pytest.raises(GrokAPIError):
        client.chat([], [])


def test_empty_key_rejected():
    with pytest.raises(ValueError):
        GrokClient("", session=FakeSession())
