"""Run the simulator and the diagnosis over a trace."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .blocks import flatten
from .diagnose import Finding, check_request, compare
from .normalize import normalize
from .simulate import CacheSimulator, Outcome
from .trace import Call


@dataclass(frozen=True)
class Report:
    calls: int
    outcomes: list[Outcome]
    findings: list[Finding]
    cost_without_cache: float
    cost_as_sent: float
    cost_after_fixes: float
    measured_hit_rate: float | None
    """From the API's own usage numbers, when the trace contains them."""

    @property
    def hit_rate(self) -> float:
        total = sum(o.total for o in self.outcomes)
        return sum(o.read for o in self.outcomes) / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "hit_rate": round(self.hit_rate, 4),
            "measured_hit_rate": self.measured_hit_rate,
            "cost_usd": {
                "without_cache": self.cost_without_cache,
                "as_sent": self.cost_as_sent,
                "after_fixes": self.cost_after_fixes,
            },
            "findings": [asdict(f) for f in self.findings],
        }

    def to_text(self) -> str:
        lines = [
            f"{self.calls} calls, {self.hit_rate:.0%} of input tokens read from cache (simulated)",
        ]
        if self.measured_hit_rate is not None:
            lines.append(f"API usage in the trace reports {self.measured_hit_rate:.0%}")
        lines += [
            "",
            f"  input cost without caching   ${self.cost_without_cache:.4f}",
            f"  input cost as sent           ${self.cost_as_sent:.4f}",
            f"  input cost after fixes       ${self.cost_after_fixes:.4f}",
            "",
        ]
        if not self.findings:
            lines.append("No cache problems found.")
        # The same mistake usually repeats on every call: print it once, with a count.
        counts = Counter((f.code, f.path) for f in self.findings)
        shown: set[tuple[str, str | None]] = set()
        for f in self.findings:
            key = (f.code, f.path)
            if key in shown:
                continue
            shown.add(key)
            times = f" (x{counts[key]})" if counts[key] > 1 else ""
            lines += [
                f"{f.code}{times}  first at call {f.call}" + (f", {f.path}" if f.path else ""),
                f"    {f.message}",
                f"    fix: {f.fix}",
            ]
        return "\n".join(lines)


def _simulate(calls: Sequence[Call]) -> list[Outcome]:
    cache = CacheSimulator()
    return [cache.send(call) for call in calls]


def _measured(calls: Sequence[Call]) -> float | None:
    if not calls or any(c.usage is None for c in calls):
        return None
    read = sum(c.usage.get("cache_read_input_tokens") or 0 for c in calls if c.usage)
    total = read + sum(
        (c.usage.get("input_tokens") or 0) + (c.usage.get("cache_creation_input_tokens") or 0)
        for c in calls
        if c.usage
    )
    return round(read / total, 4) if total else None


def analyze(calls: Sequence[Call]) -> Report:
    outcomes = _simulate(calls)
    findings: list[Finding] = []
    latest: dict[str, Call] = {}
    for index, (call, outcome) in enumerate(zip(calls, outcomes, strict=True)):
        findings += check_request(index, call, flatten(call.request), outcome)
        if call.session in latest:
            findings += compare(index, latest[call.session], call, outcome)
        latest[call.session] = call
    return Report(
        calls=len(calls),
        outcomes=outcomes,
        findings=findings,
        cost_without_cache=sum(o.cost_without_cache for o in outcomes),
        cost_as_sent=sum(o.cost for o in outcomes),
        cost_after_fixes=sum(o.cost for o in _simulate([normalize(c) for c in calls])),
        measured_hit_rate=_measured(calls),
    )
