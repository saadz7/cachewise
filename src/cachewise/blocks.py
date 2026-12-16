"""Turn a Messages API request into the ordered list of blocks the cache sees.

The cache is a prefix cache over ``tools``, then ``system``, then ``messages``. A block
is reusable only if every byte before it is unchanged, so blocks are serialised with
their original key order: ``{"a":1,"b":2}`` and ``{"b":2,"a":1}`` are different prefixes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

LEVELS = ("tools", "system", "messages")
IMAGE_TOKENS = 1_500  # rough; real cost depends on pixel dimensions


@dataclass(frozen=True)
class Block:
    path: str
    level: str  # "tools" | "system" | "messages"
    kind: str
    text: str
    """Serialised block without its ``cache_control`` marker."""
    ttl: str | None
    """``"5m"`` or ``"1h"`` when this block is a breakpoint, else ``None``."""
    tokens: int
    cacheable: bool


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate_tokens(text: str) -> int:
    """Estimate tokens offline. Non-ASCII text (Arabic, for example) is denser."""
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return max(1, round(ascii_chars / 4 + (len(text) - ascii_chars) / 2))


def _strip(value: Any) -> Any:
    """Remove ``cache_control`` (it moves between turns and is not part of the content)."""
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _ttl(block: dict[str, Any]) -> str | None:
    control = block.get("cache_control")
    return (control.get("ttl") or "5m") if control else None


def _as_blocks(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


def _tokens(block: dict[str, Any], text: str) -> int:
    if block.get("type") == "image":
        return IMAGE_TOKENS
    return estimate_tokens(text)


def _make(path: str, level: str, raw: dict[str, Any], prefix: str = "") -> Block:
    kind = raw.get("type", "tool" if level == "tools" else "text")
    body = dumps(_strip(raw))
    empty = kind == "text" and not raw.get("text")
    return Block(
        path=path,
        level=level,
        kind=kind,
        text=prefix + body,
        ttl=_ttl(raw),
        tokens=_tokens(raw, body),
        cacheable=not empty and kind not in {"thinking", "redacted_thinking"},
    )


def flatten(request: dict[str, Any]) -> list[Block]:
    """Return the request's blocks in cache order, applying automatic caching."""
    blocks = [_make(f"tools[{i}]", "tools", tool) for i, tool in enumerate(request.get("tools") or [])]
    blocks += [
        _make(f"system[{i}]", "system", raw) for i, raw in enumerate(_as_blocks(request.get("system")))
    ]
    for m, message in enumerate(request.get("messages") or []):
        for i, raw in enumerate(_as_blocks(message.get("content"))):
            role = f"{message['role']}:" if i == 0 else ""
            blocks.append(_make(f"messages[{m}].content[{i}]", "messages", raw, role))

    # Top-level cache_control puts a breakpoint on the last block that can carry one.
    automatic = _ttl(request)
    if automatic:
        for index in range(len(blocks) - 1, -1, -1):
            if blocks[index].cacheable:
                if blocks[index].ttl is None:
                    blocks[index] = Block(**{**blocks[index].__dict__, "ttl": automatic})
                break
    return blocks


def settings(request: dict[str, Any], level: str) -> dict[str, Any]:
    """Request options that, when changed, invalidate ``level`` and everything after it."""
    if level == "system":
        return {"speed": request.get("speed") or "standard", "citations": _uses_citations(request)}
    if level == "messages":
        return {
            "tool_choice": request.get("tool_choice"),
            "thinking": request.get("thinking"),
            "effort": (request.get("output_config") or {}).get("effort"),
            "has_images": any(b.kind == "image" for b in flatten({"messages": request.get("messages")})),
        }
    return {}


def _uses_citations(request: dict[str, Any]) -> bool:
    for message in request.get("messages") or []:
        for block in _as_blocks(message.get("content")):
            citations = block.get("citations")
            if isinstance(citations, dict) and citations.get("enabled"):
                return True
    return False


def prefix_hashes(request: dict[str, Any], blocks: list[Block]) -> list[str]:
    """Cumulative hash of the prefix ending at each block."""
    digest = hashlib.sha256(request["model"].encode())
    pending = ["system", "messages"]
    hashes = []
    for block in blocks:
        # Entering a level folds in the options it depends on. A request without a system
        # prompt still enters "system" on its way to "messages".
        while pending and LEVELS.index(block.level) >= LEVELS.index(pending[0]):
            digest.update(dumps(settings(request, pending.pop(0))).encode())
        digest.update(b"\x00" + block.text.encode())
        hashes.append(digest.hexdigest())
    return hashes


def positions(blocks: list[Block]) -> list[int]:
    """Lookback position of each block. A run of tool_use or tool_result blocks is one step."""
    result: list[int] = []
    for i, block in enumerate(blocks):
        if i == 0:
            result.append(0)
            continue
        same_run = block.kind in {"tool_use", "tool_result"} and blocks[i - 1].kind == block.kind
        result.append(result[-1] + (0 if same_run else 1))
    return result
