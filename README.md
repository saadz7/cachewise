# cachewise

[![tests](https://github.com/saadz7/cachewise/actions/workflows/ci.yml/badge.svg)](https://github.com/saadz7/cachewise/actions/workflows/ci.yml)

**Find out why Claude prompt caching misses, and what each miss costs.**

Prompt caching can cut the price of repeated input by 90% or more, but it fails silently. One
timestamp in a system prompt and every call is billed as a cache *write*, which costs more than not
caching at all. The API reports that a miss happened. cachewise tells you which block caused it.

```text
$ cachewise examples/leaky.jsonl
10 calls, 0% of input tokens read from cache (simulated)

  input cost without caching   $0.0471
  input cost as sent           $0.0588
  input cost after fixes       $0.0098

VOLATILE_CONTENT (x9)  first at call 1, system[0]
    a timestamp changes between calls: 2026-03-02T09:00:00 -> 2026-03-02T09:01:00
    fix: move the timestamp out of system and into the newest user message
TOOLS_REORDERED (x6)  first at call 2, tools
    same tools in a different order
    fix: sort tools by name before every request
SETTING_CHANGED  first at call 5, tool_choice
    None -> {'type': 'any'}; this invalidates messages and everything after it
    fix: hold tool_choice constant for the whole session
```

That trace is synthetic (see [`examples/make_traces.py`](examples/make_traces.py)). With these three
mistakes, turning caching on made the conversation 25% *more* expensive than not caching at all.

## Install

```bash
pip install git+https://github.com/saadz7/cachewise
```

Python 3.11+, no runtime dependencies.

## Use

**1. Record a trace.** Wrap your client; everything else stays the same.

```python
import anthropic
from cachewise import Recorder

client = Recorder(anthropic.Anthropic(), "trace.jsonl")
client.messages.create(model="claude-sonnet-5-5", max_tokens=1024, messages=[...])
```

The trace contains your full prompts, so handle the file accordingly. If you already log requests, any
JSONL file with one Messages API request per line works. `at` (timestamp), `usage` and `session` are
optional extra keys.

**2. Analyse it.**

```bash
cachewise trace.jsonl                      # readable report
cachewise trace.jsonl --json               # for other tools
cachewise trace.jsonl --min-hit-rate 0.7   # exit 1 below 70%, for CI
```

## What it detects

| Code | Cause |
|---|---|
| `VOLATILE_CONTENT` | A timestamp, date or UUID inside the cached prefix |
| `TOOLS_REORDERED` / `KEY_ORDER` | Same content, serialised in a different order |
| `TOOLS_CHANGED` / `SYSTEM_CHANGED` / `HISTORY_EDITED` | Content before the breakpoint was modified |
| `PREFIX_REMOVED` | Old turns were trimmed from the front or middle |
| `SETTING_CHANGED` | `tool_choice`, `thinking`, `effort`, `speed`, citations or images changed |
| `MODEL_CHANGED` | Each model keeps its own cache |
| `EXPIRED` | The prefix matched, but its lifetime had passed |
| `LOOKBACK` | The cached entry sits more than 20 positions behind the breakpoint |
| `BELOW_MINIMUM` | Prefix shorter than the model's minimum, so it was skipped without an error |
| `NO_BREAKPOINT` / `TOO_MANY_BREAKPOINTS` / `TTL_ORDER` | `cache_control` missing or misplaced |

## How it works

1. **Flatten.** Each request becomes an ordered list of blocks (`tools`, `system`, `messages`), kept in
   their original key order because the cache compares bytes, not meaning.
2. **Hash.** A cumulative hash is taken at every block. Options that invalidate a level are folded in at
   the point where that level begins.
3. **Simulate.** A model of the cache replays the trace: breakpoints, the 20-position lookback, minimum
   lengths, 5 minute and 1 hour lifetimes, and the documented billing order.
4. **Explain.** When a call could not reuse the previous prefix, the two are compared level by level.
   Every cause is reported at once, so they can be fixed in one pass.
5. **Re-price.** The mechanical fixes (stable order, volatile values removed, automatic caching) are
   applied to a copy and simulated again. That is the "after fixes" figure.

## Accuracy and limits

- The rules and prices come from the
  [prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), checked on
  16 December 2026. They live in [`pricing.py`](src/cachewise/pricing.py) and need updating when the docs do.
- Token counts are estimated unless the trace has `usage`, in which case totals are scaled to the real
  numbers. The report then shows the API's measured hit rate beside the simulated one.
- Calls are treated as sequential. Requests sent in parallel cannot read each other's entries in practice.
- Only input cost is covered. Caching does not change the price of output.
- The tests run offline against the documented rules. They do not call the live API.

## Develop

```bash
pip install -e ".[dev]"
pytest && ruff check . && ruff format --check .
```

MIT licensed.
