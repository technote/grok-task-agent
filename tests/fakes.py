"""Test doubles shared by the test modules."""

from __future__ import annotations

import json
from typing import Any

from grok_task_agent.client import ChatResponse


def tool_call(name: str, args: dict[str, Any] | str, call_id: str | None = None) -> dict[str, Any]:
    return {
        "id": call_id or f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
    }


def assistant(content: str | None = None, *calls: dict[str, Any]) -> ChatResponse:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return ChatResponse(message=message, usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


class FakeClient:
    """Returns queued responses and records a snapshot of every request."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self.responses = list(responses)
        self.requests: list[list[dict[str, Any]]] = []

    def chat(self, messages, tools):
        self.requests.append(json.loads(json.dumps(messages)))
        if not self.responses:
            raise AssertionError("FakeClient ran out of responses")
        return self.responses.pop(0)


class FakeHTTPResponse:
    def __init__(self, status_code: int, body: Any = None, text: str = "", headers: dict | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class FakeSession:
    """Stands in for requests.Session: returns queued responses or raises queued exceptions."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.posts: list[dict[str, Any]] = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
