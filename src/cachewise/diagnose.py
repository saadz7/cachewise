"""Explain a miss by comparing a request with the previous one in its session."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .blocks import LEVELS, Block, flatten, positions, settings
from .pricing import spec_for
from .simulate import LOOKBACK, MAX_BREAKPOINTS, Outcome
from .trace import Call

VOLATILE = {
    "timestamp": re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?"),
    "UUID": re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", re.I),
    "clock time": re.compile(r"\b\d\d:\d\d(?::\d\d)?\b"),
    "date": re.compile(r"\b\d{4}-\d\d-\d\d\b"),
}


@dataclass(frozen=True)
class Finding:
    code: str
    call: int
    path: str | None
    message: str
    fix: str


def _volatile_at(text: str, offset: int) -> tuple[str, str] | None:
    """The kind and value of the volatile token covering ``offset``, if there is one."""
    for name, pattern in VOLATILE.items():
        for match in pattern.finditer(text):
            if match.start() <= offset < match.end():
                return name, match.group()
    return None


def _first_difference(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return min(len(a), len(b))


def _excerpt(text: str, offset: int, width: int = 24) -> str:
    return text[max(0, offset - width // 2) : offset + width].replace("\\n", " ")


def _same_json_different_order(a: str, b: str) -> bool:
    try:
        return a != b and json.loads(a) == json.loads(b)
    except ValueError:
        return False


def check_request(index: int, call: Call, blocks: list[Block], outcome: Outcome) -> list[Finding]:
    """Problems visible from one request on its own."""
    marked = [b for b in blocks if b.ttl]
    spec = spec_for(call.request["model"])
    if not marked:
        if outcome.total < spec.min_tokens:
            return []
        return [
            Finding(
                "NO_BREAKPOINT",
                index,
                None,
                f"{outcome.total:,} input tokens and no cache_control anywhere",
                'add cache_control={"type": "ephemeral"} at the top level of the request',
            )
        ]
    found = []
    if len(marked) > MAX_BREAKPOINTS:
        found.append(
            Finding(
                "TOO_MANY_BREAKPOINTS",
                index,
                marked[MAX_BREAKPOINTS].path,
                f"{len(marked)} breakpoints; the API accepts {MAX_BREAKPOINTS}",
                "keep the ones after tools, after system, and on the latest turn",
            )
        )
    ttls = [b.ttl for b in marked]
    if "5m" in ttls and "1h" in ttls[ttls.index("5m") :]:
        late = marked[ttls.index("5m") + ttls[ttls.index("5m") :].index("1h")]
        found.append(
            Finding(
                "TTL_ORDER",
                index,
                late.path,
                "a 1h breakpoint comes after a 5m one",
                "put every 1h breakpoint before the first 5m breakpoint",
            )
        )
    cached = outcome.read + outcome.write_5m + outcome.write_1h
    if not cached:
        found.append(
            Finding(
                "BELOW_MINIMUM",
                index,
                marked[-1].path,
                f"the marked prefix is under this model's {spec.min_tokens:,} token minimum, "
                "so nothing is cached and no error is raised",
                "move the breakpoint later, or drop it for prompts this short",
            )
        )
    return found


def compare(index: int, previous: Call, call: Call, outcome: Outcome) -> list[Finding]:
    """Why this request could not reuse what the previous one cached."""
    old, new = previous.request, call.request
    before, after = flatten(old), flatten(new)
    if not any(b.ttl for b in before) or not any(b.ttl for b in after):
        return []
    last_marked = max(i for i, b in enumerate(before) if b.ttl)
    if outcome.hit_index is not None and outcome.hit_index >= last_marked:
        return []

    if old["model"] != new["model"]:
        return [
            Finding(
                "MODEL_CHANGED",
                index,
                "model",
                f"{old['model']} -> {new['model']}; each model has its own cache",
                "finish the session on one model, or hand off to a sub-agent with its own prompt",
            )
        ]

    # Report one cause per level, so every fix can be made in a single pass.
    found = [
        f
        for level in LEVELS
        if (f := _broken_block(index, _only(before[: last_marked + 1], level), _only(after, level)))
    ]
    found += _changed_settings(index, old, new)
    if found:
        return found
    if outcome.expired_index is not None:
        gap = call.at - previous.at
        return [
            Finding(
                "EXPIRED",
                index,
                after[outcome.expired_index].path,
                f"identical prefix, but {gap / 60:.0f} minutes passed and the entry had expired",
                'use {"type": "ephemeral", "ttl": "1h"} when turns are 5 to 60 minutes apart',
            )
        ]
    if outcome.out_of_reach_index is not None:
        steps = positions(after)
        distance = steps[outcome.breakpoints[-1]] - steps[outcome.out_of_reach_index]
        return [
            Finding(
                "LOOKBACK",
                index,
                after[outcome.out_of_reach_index].path,
                f"the cached prefix is {distance} positions behind the breakpoint; "
                f"only {LOOKBACK} are checked",
                "add a second breakpoint near where the previous turn ended",
            )
        ]
    return []


def _only(blocks: list[Block], level: str) -> list[Block]:
    return [b for b in blocks if b.level == level]


def _broken_block(index: int, before: list[Block], after: list[Block]) -> Finding | None:
    """First block of one level that differs from what was cached."""
    for i, old in enumerate(before):
        if i >= len(after):
            return Finding(
                "PREFIX_REMOVED",
                index,
                old.path,
                "a block that was cached is gone from the prompt",
                "append to the conversation instead of trimming it; use compaction when it gets long",
            )
        new = after[i]
        if old.text == new.text:
            continue
        if old.level == "tools" and sorted(b.text for b in before) == sorted(b.text for b in after):
            return Finding(
                "TOOLS_REORDERED",
                index,
                "tools",
                "same tools in a different order",
                "sort tools by name before every request",
            )
        start = old.text.index("{")
        if _same_json_different_order(old.text[start:], new.text[start:]):
            return Finding(
                "KEY_ORDER",
                index,
                new.path,
                "same JSON, different key order",
                "serialise with a fixed key order; watch for sets and unordered maps",
            )
        offset = _first_difference(old.text, new.text)
        volatile = _volatile_at(old.text, offset), _volatile_at(new.text, offset)
        if volatile[0] and volatile[1]:
            kind = volatile[0][0]
            return Finding(
                "VOLATILE_CONTENT",
                index,
                new.path,
                f"a {kind} changes between calls: {volatile[0][1]} -> {volatile[1][1]}",
                f"move the {kind} out of {old.level} and into the newest user message",
            )
        code = {"tools": "TOOLS_CHANGED", "system": "SYSTEM_CHANGED", "messages": "HISTORY_EDITED"}
        where = f"{_excerpt(old.text, offset)!r} -> {_excerpt(new.text, offset)!r}"
        return Finding(
            code[old.level],
            index,
            new.path,
            f"content changed at character {offset}: {where}",
            "keep everything before the breakpoint byte-for-byte identical between calls",
        )
    return None


def _changed_settings(index: int, old: dict[str, Any], new: dict[str, Any]) -> list[Finding]:
    found = []
    for level in ("system", "messages"):
        before, after = settings(old, level), settings(new, level)
        for name in (k for k in before if before[k] != after[k]):
            found.append(
                Finding(
                    "SETTING_CHANGED",
                    index,
                    name,
                    f"{before[name]!r} -> {after[name]!r}; this invalidates {level} and everything after it",
                    f"hold {name} constant for the whole session",
                )
            )
    return found
