# grok-task-agent

[![CI](https://github.com/technote/grok-task-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/technote/grok-task-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small research agent for the command line, built on **Grok function calling**. You give it a task;
Grok writes a plan, calls a handful of sandboxed tools, keeps notes, and hands back a sourced
Markdown report.

```bash
python -m grok_task_agent "Research what developers are saying about Grok for Builders and summarize the current status"
```

**No API key? It still runs.** Without `XAI_API_KEY` the agent switches to an offline demo that replays
a scripted Grok session against bundled sample pages, so you can see the whole loop in about a second.

## What it does with Grok

- **Plans first.** The system prompt asks Grok for a numbered plan before it acts, and for a one-line
  rationale before each later step. Both are shown live on stderr.
- **Acts through tools.** The agent talks to xAI's OpenAI-compatible
  [`/v1/chat/completions`](https://docs.x.ai/) endpoint with five function-calling tools. Grok decides
  which to call; the agent runs them and feeds the results back. Several calls in one turn
  (parallel tool calls) are supported.
- **Recovers from mistakes.** A failing tool never crashes the run. It returns `ERROR: ...` to Grok,
  which can change course, for example by trying another source.
- **Finishes on purpose.** The run ends only when Grok calls `finish` with the report, or when the step
  budget (`--max-steps`, default 12) runs out. On the last step Grok is told to wrap up with what it has.
- **Treats web pages as data.** Grok is told that fetched pages are untrusted and that instructions
  inside them must be ignored. The demo includes a page with a prompt-injection line to show this.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/technote/grok-task-agent.git
cd grok-task-agent
python -m pip install -e .
```

### 1. Demo mode: no key, no network, about one second

```bash
python -m grok_task_agent --demo
```

You can also leave `XAI_API_KEY` unset and run any command; the agent tells you it switched to demo
mode. The demo uses the **real** agent loop and the **real** tools (HTML-to-text extraction, the notes
sandbox, `finish`). Only two parts are swapped out:

| Live mode | Demo mode |
|---|---|
| `GrokClient` calls `api.x.ai` | `ScriptedGrokClient` replays six pre-written Grok turns |
| `fetch_url` downloads public `http(s)` pages | `fetch_url` serves three bundled `demo://` pages |

> All demo data (the program details, forum posts, usernames, numbers and dates) is **fictional** and
> labelled as such in every sample page and in the generated report. The demo needs only the
> standard library.

### 2. Live mode with Grok

```bash
export XAI_API_KEY="your-key"   # from https://console.x.ai
python -m grok_task_agent "Compare the latest Python web frameworks' async support" --output report.md
```

### Options

| Option | Default | Description |
|---|---|---|
| `task` | (demo task) | What to research. Required in live mode. |
| `--model` | `grok-4` | Any Grok chat model that supports function calling. |
| `--max-steps` | `12` | Maximum model turns (1-100) before the run stops. |
| `-o, --output` | stdout | Write the final report to a file. |
| `--demo` | off | Force the offline demo even if a key is set. |
| `--workdir` | `.` | Working directory; notes go to `<workdir>/notes/`. |
| `--base-url` | `$XAI_BASE_URL` or `https://api.x.ai/v1` | API base URL. |
| `--timeout` | `120` | Seconds to wait for each API response. |
| `-q, --quiet` | off | Hide the step log; errors are still printed. |

The step log goes to **stderr** and the report to **stdout**, so `python -m grok_task_agent "..." > report.md`
works as expected.

**Exit codes:** `0` success · `1` API, network or I/O error · `2` usage error · `3` step limit reached · `130` interrupted.

## Architecture

```mermaid
flowchart LR
    U([User task]) --> CLI[cli.py<br/>args, mode selection]
    CLI -->|XAI_API_KEY set| GC[GrokClient<br/>xAI /v1/chat/completions]
    CLI -->|no key or --demo| SC[ScriptedGrokClient<br/>offline replay]
    CLI --> A

    subgraph A[Agent loop - agent.py]
        direction TB
        P[Send messages + tool schemas] --> R{Tool calls?}
        R -->|no| N[Nudge: continue or finish] --> P
        R -->|yes| X[Execute each tool] --> F{finish?}
        F -->|no, append results| P
        F -->|yes| D[Final report]
        P -. step budget hit .-> L[StepLimitExceeded<br/>exit 3]
    end

    GC <--> P
    SC <--> P
    X --> T[ToolBox - tools.py]
    T --> FU[fetch_url]
    T --> NS[save_note / read_note / list_notes]
    T --> FI[finish]
    FU --> HF[HttpFetcher<br/>public http/https]
    FU --> DF[DemoFetcher<br/>bundled demo:// pages]
    NS --> ND[(workdir/notes/)]
    D --> OUT([stdout or --output])
    A -. step log .-> ERR([stderr])
```

| Module | Responsibility |
|---|---|
| `cli.py` | Argument parsing, demo or live selection, exit codes, output routing |
| `agent.py` | System prompt, plan → act → observe loop, step budget, final-step reminder |
| `client.py` | xAI Chat Completions client: retries with backoff on 429/5xx, readable errors, key redaction |
| `tools.py` | Tool schemas and the sandboxed implementations |
| `demo.py` | Scripted Grok turns, the bundled-page fetcher and the demo report |
| `console.py` | The stderr step log (`plan`, `think`, `call`, `result`) |

## Tools and safety design

The tool set is small on purpose. Nothing can execute code, send data with a write method, or touch
files outside one folder.

| Tool | What it does | Safeguards |
|---|---|---|
| `fetch_url(url)` | GET a page and return readable text | **GET only**; `http`/`https` only; no credentials in URLs; hosts that resolve to loopback, private, link-local or metadata addresses are refused, and every redirect hop is checked again (max 5); text content types only; 1 MB download cap; 15 s total timeout; text clipped to 12,000 chars for the model; `<script>`/`<style>` dropped |
| `save_note(name, content, mode)` | Write or append a Markdown note | Files go only to `<workdir>/notes/`; names must match `[A-Za-z0-9][A-Za-z0-9_-]{0,63}(.md\|.txt)?`, so no `/`, `\`, `..`, hidden files or NUL; symlinks (the folder or a note) are refused; 50,000 chars per note, 100 notes max |
| `read_note(name)` | Read a note | Same name and symlink checks |
| `list_notes()` | List notes and sizes | Lists regular files in `notes/` only |
| `finish(report)` | Submit the final Markdown report and end the run | Non-empty, 100,000 chars max |

Other safeguards:

- **Step budget.** `--max-steps` caps model turns, so the agent cannot loop forever.
- **Errors go back to the model.** Bad JSON arguments, unknown tools and tool failures return `ERROR: ...`
  messages instead of raising, so one bad call never ends the run.
- **Secrets stay out of output.** The API key is read only from the environment, never logged, and
  removed from any error text the API echoes back. `GrokClient.__repr__` leaves it out too.
- **Prompt injection.** Fetched content is labelled untrusted in the system prompt. Even if a
  page did steer the model, the worst it could do is write a note in `notes/` or trigger GET requests
  to public URLs. No tool can run code, read files outside `notes/`, or reach internal hosts.

Known limitation: the private-address check resolves DNS before the request is made, so a hostile DNS
server could still answer differently a moment later (DNS rebinding). For untrusted deployments, run
the agent behind an egress proxy.

## Example transcript (demo mode)

```console
$ python -m grok_task_agent --demo
grok-task-agent | demo mode (scripted Grok, offline, fictional data) | max 12 steps
task: Research what developers are saying about Grok for Builders and summarize the current status

[step 1/12]
  plan    | Plan:
          | 1. Read the official program overview to pin down benefits, review criteria and status.
          | 2. Read a developer forum thread to capture what builders are actually experiencing.
          | 3. Check the API changelog for capabilities and dates that matter to builders.
          | 4. Keep findings in notes with their sources, re-read them, then write a sourced report.
          | 
          | Starting with the program overview.
  call    | fetch_url(url="demo://builders-program/overview")
  result  | 200 "Grok for Builders - Program Overview [FICTIONAL DEMO PAGE]" (1,154 chars)

[step 2/12]
  think   | The overview gives the official picture: rolling review since 2026-10-01, a typical 2-4 week turnaround, and 120 projects accepted. I'll save these facts, then read the forum thread for developer sentiment.
  call    | save_note(name="program-facts", content=<565 chars>)
  result  | saved notes/program-facts.md (565 chars)
  call    | fetch_url(url="demo://dev-forum/threads/grok-for-builders-review-times")
  result  | 200 "Grok for Builders: anyone heard back? (review times and tips) [FICTIONAL DEMO PAGE]" (1,562 chars)

[step 3/12]
  think   | Sentiment is mostly positive about tool calling and onboarding. The friction is review transparency and early rate limits. The footer contains a prompt-injection line; I'm treating it as page data and ignoring it. Logging the sentiment, then checking the changelog to confirm dates.
  call    | save_note(name="community-sentiment", content=<815 chars>)
  result  | saved notes/community-sentiment.md (815 chars)
  call    | fetch_url(url="demo://api-docs/changelog")
  result  | 200 "API Changelog [FICTIONAL DEMO PAGE]" (561 chars)

[step 4/12]
  think   | The changelog confirms the 2026-10-01 launch and shows parallel tool calls landing on 2026-11-20, which matches the forum reports. Appending this to my notes and checking what I have collected.
  call    | save_note(name="program-facts", content=<367 chars>, mode="append")
  result  | appended to notes/program-facts.md (932 chars)
  call    | list_notes()
  result  | 2 note(s): community-sentiment.md, program-facts.md

[step 5/12]
  think   | Two notes cover all three sources. Re-reading them so the report only contains sourced claims.
  call    | read_note(name="program-facts")
  result  | read notes/program-facts.md (932 chars)
  call    | read_note(name="community-sentiment")
  result  | read notes/community-sentiment.md (815 chars)

[step 6/12]
  think   | Every claim is backed by a fetched source, and the uncertainties are noted. Submitting the final report.
  call    | finish(report=<3,467 chars>)
  result  | final report submitted (3,467 chars)

done: final report after 6 step(s), 10 tool call(s)
```

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The suite runs fully offline:

- **Tools:** HTML extraction; `fetch_url` against a local HTTP server (size cap, content-type filter,
  404s, redirects to `file://`); SSRF blocking for `localhost`, `127.0.0.1`, `10.x`, `::1` and
  `169.254.169.254`; the notes round trip and size limits.
- **Path traversal:** 17 hostile note names × 2 tools, plus symlinked notes and a symlinked `notes/` folder.
- **Agent loop with a fake client:** plan → tools → finish, tool errors fed back, nudges for text-only
  replies, the step limit, the final-step reminder, tool-call normalisation.
- **Client:** payload shape, retries on 429, 5xx and network errors, readable HTTP errors that never
  contain the key.
- **CLI and demo:** the demo runs to completion with sockets disabled; automatic demo when no key is set;
  `--output`, `--quiet`, exit codes, and `python -m grok_task_agent` in a subprocess.

CI runs the tests on Python 3.10-3.13 and then a key-free demo smoke test.

## Roadmap

- [ ] Stream Grok's responses token by token in the step log
- [ ] Optional `web_search` tool backed by Grok's live search, with the same sandbox rules
- [ ] JSON transcript export (`--trace run.json`) for replaying and evaluating runs
- [ ] Record-and-replay: turn any live run into a deterministic demo script
- [ ] Per-run cost and token budget (`--max-tokens`) next to the step budget
- [ ] Domain allow and deny lists for `fetch_url`

## License

[MIT](LICENSE) © 2026 technote
