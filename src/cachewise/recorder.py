"""Record a trace from a running application.

client = Recorder(anthropic.Anthropic(), "trace.jsonl")
client.messages.create(model=..., max_tokens=..., messages=[...])
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Recorder:
    """Wraps an ``anthropic.Anthropic`` client and logs each ``messages.create`` call.

    The trace holds your full prompts. Treat the file as you would treat the prompts.
    """

    def __init__(self, client: Any, path: str | Path, session: str = "default") -> None:
        self._client = client
        self._path = Path(path)
        self._session = session
        self.messages = _Messages(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def _write(self, request: dict[str, Any], usage: Any) -> None:
        fields = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
        row = {
            "at": time.time(),
            "session": self._session,
            "request": request,
            "usage": {f: getattr(usage, f, None) for f in fields} if usage else None,
        }
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=_plain) + "\n")


class _Messages:
    def __init__(self, recorder: Recorder) -> None:
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._recorder._client.messages, name)

    def create(self, **request: Any) -> Any:
        response = self._recorder._client.messages.create(**request)
        self._recorder._write(request, getattr(response, "usage", None))
        return response


def _plain(value: Any) -> Any:
    """SDK response blocks are pydantic models; they often end up back in ``messages``."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    raise TypeError(f"cannot record {type(value).__name__}")
