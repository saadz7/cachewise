"""Apply the mechanical fixes to a request, so the saving can be measured.

This is a what-if tool. It shows the effect of removing the causes cachewise detects;
it is not meant to rewrite production traffic.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any

from .diagnose import VOLATILE
from .trace import Call


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        for name, pattern in VOLATILE.items():
            value = pattern.sub(f"<{name}>", value)
        return value
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(value[k]) for k in sorted(value) if k != "cache_control"}
    return value


def normalize(call: Call) -> Call:
    """Stable tool order, stable keys, no volatile values in the prefix, automatic caching."""
    request = copy.deepcopy(call.request)
    tools = [_scrub(t) for t in request.get("tools") or []]
    if tools:
        request["tools"] = sorted(tools, key=lambda t: t.get("name", ""))
    if request.get("system"):
        system = request["system"]
        blocks = [{"type": "text", "text": system}] if isinstance(system, str) else system
        blocks = [_scrub(b) for b in blocks]
        blocks[-1]["cache_control"] = {"type": "ephemeral"}
        request["system"] = blocks
    request["messages"] = [{"role": m["role"], "content": _scrub(m["content"])} for m in request["messages"]]
    request["cache_control"] = {"type": "ephemeral"}
    return replace(call, request=request)
