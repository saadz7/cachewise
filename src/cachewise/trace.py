"""Reading traces: one JSON object per line, one line per API call."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Call:
    request: dict[str, Any]
    at: float
    """Seconds. Only differences matter."""
    usage: dict[str, Any] | None = None
    session: str = "default"


def _seconds(value: Any, fallback: float) -> float:
    if value is None:
        return fallback
    if isinstance(value, int | float):
        return float(value)
    return datetime.fromisoformat(value).timestamp()


def parse_trace(lines: Iterable[str]) -> list[Call]:
    calls: list[Call] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number}: not valid JSON ({exc.msg})") from exc
        request = row.get("request", row)
        if "model" not in request or "messages" not in request:
            raise ValueError(f"line {number}: expected a Messages API request with model and messages")
        fallback = calls[-1].at + 1 if calls else 0.0
        calls.append(
            Call(request, _seconds(row.get("at"), fallback), row.get("usage"), row.get("session", "default"))
        )
    return calls


def load_trace(path: str | Path) -> list[Call]:
    with open(path, encoding="utf-8") as handle:
        return parse_trace(handle)
