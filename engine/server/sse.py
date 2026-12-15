"""Server-Sent Events helpers and stop-sequence filtering (M4B)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

SSE_DONE = "data: [DONE]\n\n"
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def encode_sse(payload: dict[str, Any]) -> str:
    """Encode one JSON payload as an SSE event."""
    return "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def chat_completion_chunk(
    *,
    chunk_id: str,
    model: str,
    created: int,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    include_choices: bool = True,
) -> dict[str, Any]:
    """Build an OpenAI-compatible ``chat.completion.chunk`` object."""
    choices: list[dict[str, Any]] = []
    if include_choices:
        choices.append(
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        )
    chunk: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": choices,
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


class StopSequenceFilter:
    """Holds back text that may begin a stop sequence and cuts output at it.

    ``feed`` receives decoded text chunks; it returns the safe prefix to emit
    and sets ``stopped`` once a stop sequence has been matched (the stop text
    itself and everything after it are never emitted). ``flush`` releases any
    held-back text at the end of a stream that did not hit a stop sequence.
    """

    def __init__(self, stop_sequences: Sequence[str] = ()) -> None:
        self._stops = [s for s in stop_sequences if s]
        self._buffer = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped or not text:
            return ""
        self._buffer += text
        if not self._stops:
            out, self._buffer = self._buffer, ""
            return out

        earliest: int | None = None
        for stop in self._stops:
            index = self._buffer.find(stop)
            if index != -1 and (earliest is None or index < earliest):
                earliest = index
        if earliest is not None:
            out = self._buffer[:earliest]
            self._buffer = ""
            self.stopped = True
            return out

        # Hold back the longest suffix that is a proper prefix of a stop.
        hold = 0
        for stop in self._stops:
            max_len = min(len(stop) - 1, len(self._buffer))
            for length in range(max_len, hold, -1):
                if self._buffer.endswith(stop[:length]):
                    hold = length
                    break
        if hold:
            out = self._buffer[:-hold]
            self._buffer = self._buffer[-hold:]
        else:
            out = self._buffer
            self._buffer = ""
        return out

    def flush(self) -> str:
        if self.stopped:
            return ""
        out, self._buffer = self._buffer, ""
        return out
