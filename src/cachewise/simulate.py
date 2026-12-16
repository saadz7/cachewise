"""An offline model of the documented cache behaviour.

Rules implemented, all from the prompt caching docs:

* up to 4 breakpoints, each writing one entry for the whole prefix before it
* on read, each breakpoint is checked, then up to 20 positions looking backwards
* prefixes under the model's minimum length are not cached
* 5 minute and 1 hour lifetimes, refreshed on every hit
* mixed lifetimes are billed as read up to A, 1h writes up to B, 5m writes up to C
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .blocks import Block, flatten, positions, prefix_hashes
from .pricing import spec_for
from .trace import Call

LOOKBACK = 20
MAX_BREAKPOINTS = 4
LIFETIME = {"5m": 300.0, "1h": 3600.0}


@dataclass
class Entry:
    ttl: str
    expires: float


@dataclass(frozen=True)
class Outcome:
    read: int
    write_5m: int
    write_1h: int
    uncached: int
    cost: float
    cost_without_cache: float
    breakpoints: tuple[int, ...]
    hit_index: int | None
    expired_index: int | None = None
    """Deepest block whose entry would have matched, had it not expired."""
    out_of_reach_index: int | None = None
    """Deepest live entry that matched but sat outside the lookback window."""

    @property
    def total(self) -> int:
        return self.read + self.write_5m + self.write_1h + self.uncached


@dataclass
class CacheSimulator:
    entries: dict[str, Entry] = field(default_factory=dict)

    def send(self, call: Call) -> Outcome:
        blocks = flatten(call.request)
        spec = spec_for(call.request["model"])
        ends = self._cumulative(blocks, call.usage)
        hashes = prefix_hashes(call.request, blocks)
        steps = positions(blocks)
        points = [i for i, b in enumerate(blocks) if b.ttl and b.cacheable][:MAX_BREAKPOINTS]
        total = ends[-1] if ends else 0

        hits = {self._lookup(p, hashes, steps, call.at) for p in points} - {None}
        hit = max(hits, default=None)
        # A 5m hit does not count when a later 1h breakpoint still has to be written.
        if hit is not None and self.entries[hashes[hit]].ttl == "5m":
            if any(blocks[p].ttl == "1h" and p > hit for p in points):
                hit = max((h for h in hits if self.entries[hashes[h]].ttl == "1h"), default=None)

        expired = reach = None
        if points:
            deepest = hit if hit is not None else -1
            for i in range(points[-1], deepest, -1):
                entry = self.entries.get(hashes[i])
                if entry is None:
                    continue
                if entry.expires < call.at:
                    expired = i if expired is None else expired
                elif i not in hits:
                    reach = i if reach is None else reach

        writable = [p for p in points if ends[p] >= spec.min_tokens]
        a = ends[hit] if hit is not None else 0
        long_lived = [ends[p] for p in writable if blocks[p].ttl == "1h" and ends[p] > a]
        b = max(long_lived, default=a)
        c = max([ends[p] for p in writable] + [b])
        counts = {"read": a, "write_5m": c - b, "write_1h": b - a, "uncached": total - c}

        for p in writable:
            self._touch(hashes[p], blocks[p].ttl or "5m", call.at)
        for h in hits:
            self._touch(hashes[h], self.entries[hashes[h]].ttl, call.at)

        return Outcome(
            **counts,
            cost=spec.cost(**counts),
            cost_without_cache=spec.cost(read=0, write_5m=0, write_1h=0, uncached=total),
            breakpoints=tuple(points),
            hit_index=hit,
            expired_index=expired,
            out_of_reach_index=reach,
        )

    def _touch(self, key: str, ttl: str, now: float) -> None:
        current = self.entries.get(key)
        if current and current.expires >= now and current.ttl == "1h":
            ttl = "1h"
        self.entries[key] = Entry(ttl, now + LIFETIME[ttl])

    def _lookup(self, point: int, hashes: list[str], steps: list[int], now: float) -> int | None:
        for i in range(point, -1, -1):
            if steps[point] - steps[i] >= LOOKBACK:
                return None
            entry = self.entries.get(hashes[i])
            if entry and entry.expires >= now:
                return i
        return None

    @staticmethod
    def _cumulative(blocks: list[Block], usage: dict | None) -> list[int]:
        """Running token totals, scaled to the real total when the trace has usage."""
        raw, total = [], 0
        for block in blocks:
            total += block.tokens
            raw.append(total)
        if usage and total:
            actual = sum(
                usage.get(k) or 0
                for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            )
            if actual:
                return [round(v * actual / total) for v in raw]
        return raw
