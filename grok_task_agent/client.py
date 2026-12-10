"""Minimal client for xAI's OpenAI-compatible Chat Completions endpoint.

Only the live mode uses this module, and ``requests`` is imported lazily so the
demo mode (and the test-suite) run on the standard library alone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4"


@dataclass
class ChatResponse:
    """One assistant turn returned by a chat client."""

    message: dict[str, Any]
    usage: dict[str, Any] | None = None
    model: str | None = None


class ChatClient(Protocol):
    """Anything that can produce the next assistant message.

    ``GrokClient`` talks to the real API; ``ScriptedGrokClient`` (demo mode) and
    the fakes in the test-suite implement the same one-method interface.
    """

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResponse: ...


class GrokAPIError(RuntimeError):
    """The xAI API could not be reached or returned an error."""


_HINTS = {
    400: "the request was rejected; check --model and the task text",
    401: "authentication failed; check that XAI_API_KEY is a valid key",
    403: "the key is not allowed to use this model or endpoint",
    404: "endpoint or model not found; check --model and --base-url",
    429: "rate limited or out of credits; wait a moment and retry",
}


class GrokClient:
    """Calls ``POST {base_url}/chat/completions`` with function-calling tools."""

    RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 120.0,
        max_retries: int = 2,
        session: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must be a non-empty string")
        if session is None:
            try:
                import requests
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise GrokAPIError(
                    "Live mode needs the 'requests' package. Install it with: pip install requests"
                ) from exc
            session = requests.Session()
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.max_retries = max_retries
        self._api_key = api_key
        self._session = session
        self._sleep = sleep

    def __repr__(self) -> str:  # never leak the key in logs or tracebacks
        return f"GrokClient(model={self.model!r}, url={self.url!r})"

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        for attempt in range(self.max_retries + 1):
            last_attempt = attempt == self.max_retries
            try:
                resp = self._session.post(self.url, headers=headers, json=payload, timeout=self.timeout)
            except OSError as exc:  # requests.RequestException subclasses OSError
                if not last_attempt:
                    self._sleep(self._backoff(attempt))
                    continue
                raise GrokAPIError(
                    f"Network error while contacting {self.url}: {type(exc).__name__}: {self._redact(str(exc))}"
                ) from None

            status = resp.status_code
            if status in self.RETRY_STATUSES and not last_attempt:
                self._sleep(self._retry_after(resp) or self._backoff(attempt))
                continue
            if status >= 400:
                raise GrokAPIError(self._describe_error(resp))

            try:
                data = resp.json()
            except ValueError:
                raise GrokAPIError("xAI API returned a response that is not valid JSON") from None
            try:
                message = data["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                raise GrokAPIError("xAI API response did not contain choices[0].message") from None
            if not isinstance(message, dict):
                raise GrokAPIError("xAI API returned a malformed assistant message")
            return ChatResponse(message=message, usage=data.get("usage"), model=data.get("model"))

        raise AssertionError("unreachable")  # pragma: no cover

    # -- helpers ---------------------------------------------------------------

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(2.0 * (2**attempt), 20.0)

    @staticmethod
    def _retry_after(resp: Any) -> float | None:
        value = (getattr(resp, "headers", None) or {}).get("Retry-After")
        try:
            return min(max(float(value), 0.0), 30.0) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***")

    def _describe_error(self, resp: Any) -> str:
        detail = ""
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            err = body.get("error", body.get("message", ""))
            if isinstance(err, dict):
                err = err.get("message", "") or str(err)
            detail = str(err)
        if not detail:
            detail = (getattr(resp, "text", "") or "").strip()
        detail = self._redact(" ".join(detail.split()))[:300] or "no details"
        hint = _HINTS.get(resp.status_code) or ("the service is having trouble; retry later" if resp.status_code >= 500 else "")
        message = f"xAI API error (HTTP {resp.status_code}): {detail}"
        return f"{message}\nHint: {hint}" if hint else message
