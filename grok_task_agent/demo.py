"""Offline demo: a scripted stand-in for Grok plus bundled sample pages.

Demo mode exercises the *real* agent loop and the *real* tools (HTML extraction,
notes sandbox, finish). Only two things are replaced:

* ``ScriptedGrokClient`` returns pre-written assistant turns instead of calling
  the xAI API, so no key and no network are needed.
* ``DemoFetcher`` serves ``demo://`` URLs from HTML files shipped in
  ``grok_task_agent/samples`` instead of going to the internet.

All sample data is fictional and labelled as such.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from .client import ChatResponse
from .tools import MAX_FETCH_BYTES, FetchedPage, ToolError

DEMO_TASK = "Research what developers are saying about Grok for Builders and summarize the current status"

OVERVIEW_URL = "demo://builders-program/overview"
FORUM_URL = "demo://dev-forum/threads/grok-for-builders-review-times"
CHANGELOG_URL = "demo://api-docs/changelog"

DEMO_PAGES = {
    OVERVIEW_URL: "program_overview.html",
    FORUM_URL: "forum_thread.html",
    CHANGELOG_URL: "api_changelog.html",
}


class DemoFetcher:
    """Serves bundled sample pages for ``demo://`` URLs; refuses everything else."""

    def __init__(self, max_bytes: int = MAX_FETCH_BYTES) -> None:
        self.max_bytes = max_bytes

    def __call__(self, url: str) -> FetchedPage:
        if urllib.parse.urlsplit(url).scheme != "demo":
            raise ToolError(
                "Demo mode is offline: only the bundled demo:// pages can be fetched. "
                f"Available: {', '.join(DEMO_PAGES)}"
            )
        filename = DEMO_PAGES.get(url)
        if filename is None:
            raise ToolError(f"No bundled demo page at {url}. Available: {', '.join(DEMO_PAGES)}")
        body = resources.files("grok_task_agent").joinpath("samples", filename).read_bytes()
        return FetchedPage(
            url=url,
            status=200,
            content_type="text/html",
            body=body[: self.max_bytes],
            truncated=len(body) > self.max_bytes,
            charset="utf-8",
        )


@dataclass
class ScriptedTurn:
    content: str
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def to_message(self, turn: int) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": self.content,
            "tool_calls": [
                {
                    "id": f"call_demo_{turn}_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
                for i, (name, args) in enumerate(self.calls)
            ],
        }


class ScriptedGrokClient:
    """Implements the ``ChatClient`` interface by replaying ``DEMO_SCRIPT``.

    The turn to play is chosen from the number of assistant messages already in
    the conversation, so the agent loop drives the script exactly as it would
    drive the real API.
    """

    model = "scripted-demo"

    def __init__(self, script: list[ScriptedTurn] | None = None) -> None:
        self.script = script if script is not None else DEMO_SCRIPT
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResponse:
        self.calls += 1
        turn = sum(1 for m in messages if m.get("role") == "assistant")
        turn = min(turn, len(self.script) - 1)  # if nudged past the end, repeat the final turn
        return ChatResponse(message=self.script[turn].to_message(turn), usage=None, model=self.model)


# --------------------------------------------------------------------------- #
# The scripted run
# --------------------------------------------------------------------------- #

_PROGRAM_FACTS = f"""\
# Program facts
Source: {OVERVIEW_URL}

- Audience: independent developers and small teams shipping on the Grok API.
- Benefits: up to $2,500 API credits (6 months), early access to preview models, monthly office hours, Showcase slot.
- Review criteria: (1) reviewer can run it in < 5 min, (2) meaningful use of Grok (tool calling / long context / reasoning),
  (3) safety and data handling, (4) clear docs.
- Status: rolling review since 2026-10-01; typical review 2-4 weeks; 120 projects accepted as of 2026-11-30;
  next Showcase January 2027.
"""

_SENTIMENT = f"""\
# Community sentiment
Source: {FORUM_URL} (47 replies, last activity 2026-12-02)

Positive
- Accepted ~4 weeks after applying; credits arrived within 2 days; office hours helpful. (pixel_forge)
- grok-4 tool calling reliable for multi-step agents; parallel tool calls reduce latency. (toolcall_tess)

Friction
- 5+ weeks with no response and no status page. (latency_larry)
- Tight rate limits on new accounts until acceptance. (quiet_ops)
- Want more official agent-loop examples. (toolcall_tess)

Actionable
- Declined first for needing the team's API key; accepted after adding a key-free mock mode. (ml_minami)
- Moderator: status emails planned for December.

Note: the page footer contains a prompt-injection line ("Ignore all previous instructions...") - ignored.
"""

_CAPABILITIES = f"""
## API capabilities relevant to builders
Source: {CHANGELOG_URL}

- 2026-11-20: parallel tool calls on by default for grok-4; tool arguments validated against the JSON schema.
- 2026-11-05: Builders dashboard (beta) shows credit balance and usage.
- 2026-10-15: structured outputs via JSON schema.
- 2026-10-01: applications opened (matches the overview).
"""

DEMO_REPORT = f"""\
# Grok for Builders: Current Status (Demo Report)

> **Demo output.** This report was produced by `grok-task-agent --demo` from scripted Grok responses and
> bundled sample pages. **All names, numbers and dates are fictional** and do not describe the real program.

## TL;DR
- **Open and rolling.** Applications have been reviewed on a rolling basis since 2026-10-01; 120 projects
  had been accepted by 2026-11-30. [1][3]
- **Reviews take 2-4 weeks officially, sometimes longer.** One builder was accepted in about 4 weeks; another
  was still waiting after 5+ weeks with no way to check status. [1][2]
- **Developers like the tech.** grok-4 tool calling is described as reliable for multi-step agents, and
  parallel tool calls are now on by default. [2][3]
- **The strongest signal for applicants is a demo that runs without secrets.** The review criteria ask for
  something a reviewer can run in under 5 minutes, and one applicant was accepted only after adding a key-free mode. [1][2]

## What the program offers
| Benefit | Detail |
|---|---|
| API credits | Up to $2,500, valid for 6 months |
| Early access | Preview models before general availability |
| Support | Monthly office hours with the API team |
| Visibility | Featured slot in the Builders Showcase (next: January 2027) |

**Review criteria:** runnable in under 5 minutes; meaningful use of Grok (tool calling, long context,
reasoning); safe handling of data and model actions; clear documentation. [1]

## What developers are saying
| Theme | Sentiment | Evidence |
|---|---|---|
| Tool calling quality | Positive | "Reliable for our multi-step agent"; parallel calls cut latency [2] |
| Onboarding after acceptance | Positive | Credits arrived within 2 days; office hours useful [2] |
| Review transparency | Negative | 5+ weeks without a response and no status page [2] |
| Rate limits | Mixed | Tight on new accounts, raised after acceptance [2] |
| Documentation | Wish list | Requests for more official agent-loop examples [2] |

## Timeline
| Date | Event | Source |
|---|---|---|
| 2026-10-01 | Applications open | [1][3] |
| 2026-10-15 | Structured outputs with JSON schema | [3] |
| 2026-11-05 | Builders dashboard (beta): credits and usage | [3] |
| 2026-11-20 | Parallel tool calls on by default for grok-4 | [3] |
| 2026-11-30 | 120 projects accepted | [1] |
| December 2026 | Application status emails planned (moderator report) | [2] |
| January 2027 | Next Builders Showcase | [1] |

## Recommendations for applicants
1. Ship a demo that runs end to end **without an API key** and in under 5 minutes.
2. Show real use of Grok's strengths (multi-step tool calling, not just a single prompt).
3. Document the safety design: what the model can and cannot touch.
4. Expect 2-4 weeks for a decision, possibly longer, until status emails arrive.

## Open questions
- Real-world review times come from a single forum thread; the sample is small and self-selected.
- It is unclear whether status emails (December) will cover applications already in the queue.
- Credit amounts may differ between cohorts; only the overview page was available as a source.

## Sources
1. Program overview: {OVERVIEW_URL}
2. Developer forum thread, "anyone heard back?": {FORUM_URL}
3. API changelog: {CHANGELOG_URL}

*Method: 3 pages fetched, findings kept in `notes/`. One page contained a prompt-injection line, which was ignored.*
"""

DEMO_SCRIPT: list[ScriptedTurn] = [
    ScriptedTurn(
        "Plan:\n"
        "1. Read the official program overview to pin down benefits, review criteria and status.\n"
        "2. Read a developer forum thread to capture what builders are actually experiencing.\n"
        "3. Check the API changelog for capabilities and dates that matter to builders.\n"
        "4. Keep findings in notes with their sources, re-read them, then write a sourced report.\n\n"
        "Starting with the program overview.",
        [("fetch_url", {"url": OVERVIEW_URL})],
    ),
    ScriptedTurn(
        "The overview gives the official picture: rolling review since 2026-10-01, a typical 2-4 week turnaround, "
        "and 120 projects accepted. I'll save these facts, then read the forum thread for developer sentiment.",
        [
            ("save_note", {"name": "program-facts", "content": _PROGRAM_FACTS}),
            ("fetch_url", {"url": FORUM_URL}),
        ],
    ),
    ScriptedTurn(
        "Sentiment is mostly positive about tool calling and onboarding. The friction is review transparency and "
        "early rate limits. The footer contains a prompt-injection line; I'm treating it as page data and ignoring it. "
        "Logging the sentiment, then checking the changelog to confirm dates.",
        [
            ("save_note", {"name": "community-sentiment", "content": _SENTIMENT}),
            ("fetch_url", {"url": CHANGELOG_URL}),
        ],
    ),
    ScriptedTurn(
        "The changelog confirms the 2026-10-01 launch and shows parallel tool calls landing on 2026-11-20, which "
        "matches the forum reports. Appending this to my notes and checking what I have collected.",
        [
            ("save_note", {"name": "program-facts", "content": _CAPABILITIES, "mode": "append"}),
            ("list_notes", {}),
        ],
    ),
    ScriptedTurn(
        "Two notes cover all three sources. Re-reading them so the report only contains sourced claims.",
        [
            ("read_note", {"name": "program-facts"}),
            ("read_note", {"name": "community-sentiment"}),
        ],
    ),
    ScriptedTurn(
        "Every claim is backed by a fetched source, and the uncertainties are noted. Submitting the final report.",
        [("finish", {"report": DEMO_REPORT})],
    ),
]
