"""Model prices and cache thresholds.

Source: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
Checked: 2026-12-16. Prices are USD per million tokens. Update this table when the
docs change; nothing else in the package hard-codes a price.
"""

from __future__ import annotations

from dataclasses import dataclass

WRITE_5M = 1.25
WRITE_1H = 2.0


@dataclass(frozen=True)
class ModelSpec:
    base: float
    """Base input price."""
    read_multiplier: float
    """Cache-read price as a fraction of the base price."""
    min_tokens: int
    """Prefixes shorter than this are silently not cached."""
    long_base: float | None = None
    """Base price once the prompt is longer than ``long_after`` tokens."""
    long_after: int = 100_000

    def base_for(self, prompt_tokens: int) -> float:
        if self.long_base is not None and prompt_tokens > self.long_after:
            return self.long_base
        return self.base

    def cost(self, *, read: int, write_5m: int, write_1h: int, uncached: int) -> float:
        """Input cost in USD. Output tokens are not affected by caching."""
        base = self.base_for(read + write_5m + write_1h + uncached)
        weighted = read * self.read_multiplier + write_5m * WRITE_5M + write_1h * WRITE_1H + uncached
        return weighted * base / 1_000_000


MODELS: dict[str, ModelSpec] = {
    "claude-fable-5-2": ModelSpec(8.0, 0.025, 512),
    "claude-opus-5-5": ModelSpec(4.0, 0.05, 512),
    "claude-sonnet-5-5": ModelSpec(2.0, 0.05, 512),
    "claude-haiku-5-5": ModelSpec(0.10, 0.1, 512, long_base=0.50),
    "claude-opus-5": ModelSpec(5.0, 0.1, 512),
    "claude-sonnet-5": ModelSpec(2.0, 0.1, 1024),
    "claude-opus-4-8": ModelSpec(5.0, 0.1, 1024),
    "claude-opus-4-7": ModelSpec(5.0, 0.1, 2048),
    "claude-opus-4-6": ModelSpec(5.0, 0.1, 4096),
    "claude-opus-4-5": ModelSpec(5.0, 0.1, 4096),
    "claude-sonnet-4-6": ModelSpec(3.0, 0.1, 1024),
    "claude-haiku-4-5": ModelSpec(1.0, 0.1, 4096),
}


class UnknownModel(ValueError):
    pass


def spec_for(model: str) -> ModelSpec:
    """Look a model up, accepting dated snapshots such as ``claude-haiku-4-5-20251001``."""
    if model in MODELS:
        return MODELS[model]
    head, _, tail = model.rpartition("-")
    if len(tail) == 8 and tail.isdigit() and head in MODELS:
        return MODELS[head]
    raise UnknownModel(f"no pricing for {model!r}; add it to cachewise.pricing.MODELS")
