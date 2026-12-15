"""Tests for the M6 API load generator against an in-process stub transport."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark() -> ModuleType:
    path = ROOT / "benchmarks" / "api_load.py"
    spec = importlib.util.spec_from_file_location("api_load", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec: ``@dataclass`` resolves annotations via sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


api_load = _load_benchmark()


def _sse(*events: dict[str, Any]) -> bytes:
    lines = [f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


STREAM_BODY = _sse(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "t11"}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "t12"}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    },
    {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
    },
)


def test_percentile_and_summarize_helpers():
    assert api_load.percentile([], 50) is None
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert api_load.percentile(values, 50) == 30.0
    assert api_load.percentile(values, 95) == 50.0
    assert api_load.percentile(values, 0) == 10.0
    assert api_load.percentile(values, 100) == 50.0

    empty = api_load.summarize([])
    assert empty["count"] == 0
    assert empty["p50"] is None and empty["p99"] is None
    assert empty["mean"] is None

    stats = api_load.summarize([10.0, 20.0, 30.0])
    assert stats["count"] == 3
    assert stats["min"] == 10.0
    assert stats["max"] == 30.0
    assert stats["p50"] == 20.0
    assert stats["mean"] == 20.0


async def test_run_load_streams_and_collects_ttft_and_usage():
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(
            {
                "body": body,
                "auth": request.headers.get("authorization"),
                "path": request.url.path,
            }
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=STREAM_BODY,
        )

    config = api_load.LoadConfig(
        base_url="http://test",
        api_key="ls_test",
        requests=3,
        concurrency=2,
        max_tokens=8,
        prompt="hello",
    )
    report = await api_load.run_load(config, transport=httpx.MockTransport(handler))

    assert len(seen) == 3
    for call in seen:
        assert call["path"] == "/v1/chat/completions"
        assert call["auth"] == "Bearer ls_test"
        assert call["body"] == {
            "model": "base",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "stream": True,
        }
    assert report["completed"] == 3
    assert report["failed"] == 0
    assert report["errors"] == {}
    assert report["prompt_tokens"] == 18
    assert report["completion_tokens"] == 6
    assert report["ttft_ms"]["count"] == 3
    assert report["ttft_ms"]["p50"] is not None
    assert report["latency_ms"]["count"] == 3
    assert report["requests_per_second"] > 0
    assert report["successful_requests_per_second"] > 0
    assert report["output_tokens_per_second"] > 0
    # The report never echoes the API key.
    assert "api_key" not in report["config"]
    assert "ls_test" not in json.dumps(report)


async def test_run_load_non_stream_and_http_errors():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content)
        assert body["stream"] is False
        if call_count == 2:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "rate limit exceeded",
                    }
                },
            )
        if call_count == 3:
            return httpx.Response(500, text="boom")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "total_tokens": 6,
                },
            },
        )

    config = api_load.LoadConfig(
        base_url="http://test",
        api_key="ls_test",
        requests=4,
        concurrency=1,
        stream=False,
        prompt="hello",
    )
    report = await api_load.run_load(config, transport=httpx.MockTransport(handler))

    assert report["completed"] == 2
    assert report["failed"] == 2
    assert report["errors"] == {"HTTP 429": 1, "HTTP 500": 1}
    assert report["prompt_tokens"] == 8
    assert report["completion_tokens"] == 4
    # Non-streaming responses have no TTFT, but every request has a latency.
    assert report["ttft_ms"]["count"] == 0
    assert report["ttft_ms"]["p50"] is None
    assert report["latency_ms"]["count"] == 4
    assert report["requests_per_second"] > 0


async def test_run_load_reports_sse_error_and_empty_stream():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            body = _sse(
                {
                    "error": {
                        "code": "quota_exceeded",
                        "message": "monthly token quota exceeded",
                    }
                }
            )
        else:
            body = b"data: [DONE]\n\n"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body
        )

    config = api_load.LoadConfig(
        base_url="http://test",
        api_key="ls_test",
        requests=2,
        concurrency=1,
        prompt="hello",
    )
    report = await api_load.run_load(config, transport=httpx.MockTransport(handler))

    assert report["completed"] == 0
    assert report["failed"] == 2
    assert report["errors"] == {
        "stream error quota_exceeded: monthly token quota exceeded": 1,
        "empty response: stream ended without content": 1,
    }
    assert report["ttft_ms"]["count"] == 0
    assert report["latency_ms"]["count"] == 2
