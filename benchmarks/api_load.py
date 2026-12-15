"""M6 API load test against `/v1/chat/completions`.

Drives concurrent streaming (default) or non-streaming chat requests against a
running LoraServe API server and reports latency/TTFT percentiles, throughput
and error breakdown as JSON.

Usage:
    set LORASERVE_API_KEY=ls_...
    python benchmarks/api_load.py --base-url http://127.0.0.1:8000 \
        --model base --requests 64 --concurrency 8 --stream --max-tokens 32

or non-streaming:

    python benchmarks/api_load.py --no-stream --requests 64 --concurrency 8

Exit code is 1 when every request failed (useful in CI/smoke scripts).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_PROMPT = "请用三句话解释什么是 KV Cache，以及它为什么能节省显存。"


@dataclass
class LoadConfig:
    base_url: str
    api_key: str
    model: str = "base"
    requests: int = 32
    concurrency: int = 4
    stream: bool = True
    max_tokens: int = 32
    prompt: str = DEFAULT_PROMPT
    timeout: float = 120.0


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile (p in [0, 100]); ``None`` for an empty sample."""
    if not values:
        return None
    ordered = sorted(values)
    if p <= 0:
        return float(ordered[0])
    if p >= 100:
        return float(ordered[-1])
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return float(ordered[rank - 1])


def summarize(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "p50": round(percentile(values, 50) or 0.0, 3),
        "p95": round(percentile(values, 95) or 0.0, 3),
        "p99": round(percentile(values, 99) or 0.0, 3),
        "max": round(max(values), 3),
        "mean": round(sum(values) / len(values), 3),
    }


def _error_summary(status: int | None, error: str | None) -> str:
    if status is not None and status != 200:
        return f"HTTP {status}"
    text = (error or "unknown error").strip()
    return text[:120]


async def _request_once(
    client: httpx.AsyncClient, config: LoadConfig
) -> dict[str, Any]:
    payload = {
        "model": config.model,
        "messages": [{"role": "user", "content": config.prompt}],
        "max_tokens": config.max_tokens,
        "stream": config.stream,
    }
    headers = {"Authorization": f"Bearer {config.api_key}"}
    started = time.perf_counter()
    status: int | None = None
    ttft_ms: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    content_chunks = 0
    had_content = False
    error: str | None = None
    try:
        if config.stream:
            async with client.stream(
                "POST", "/v1/chat/completions", json=payload, headers=headers
            ) as resp:
                status = resp.status_code
                if status != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    error = body[:200]
                else:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data = line[len("data: ") :].strip()
                        if data == "[DONE]":
                            break
                        try:
                            event = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        stream_error = event.get("error")
                        if isinstance(stream_error, dict):
                            code = stream_error.get("code") or stream_error.get("type") or ""
                            message = stream_error.get("message") or "stream error"
                            error = f"stream error {code}: {message}".strip()
                            continue
                        choices = event.get("choices") or []
                        text = "".join(
                            ((choice.get("delta") or {}).get("content") or "")
                            for choice in choices
                        )
                        if text:
                            had_content = True
                            content_chunks += 1
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - started) * 1000.0
                        usage = event.get("usage")
                        if isinstance(usage, dict):
                            prompt_tokens = int(usage.get("prompt_tokens") or 0)
                            completion_tokens = int(usage.get("completion_tokens") or 0)
                    if error is None and not had_content:
                        error = "empty response: stream ended without content"
                    if error is None and completion_tokens == 0:
                        # Fallback when the server omits the final usage chunk.
                        completion_tokens = content_chunks
        else:
            resp = await client.post(
                "/v1/chat/completions", json=payload, headers=headers
            )
            status = resp.status_code
            if status != 200:
                error = resp.text[:200]
            else:
                body = resp.json()
                usage = body.get("usage") or {}
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                choices = body.get("choices") or []
                message = (choices[0].get("message") or {}) if choices else {}
                if message.get("content"):
                    had_content = True
                else:
                    error = "empty response: no content"
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000.0
    ok = status == 200 and error is None and had_content
    return {
        "ok": ok,
        "status": status,
        "ttft_ms": ttft_ms,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "error": error,
    }


def summarize_results(
    config: LoadConfig,
    results: Sequence[dict[str, Any]],
    wall_seconds: float,
) -> dict[str, Any]:
    ok = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    latencies = [r["latency_ms"] for r in results]
    prompt_tokens = sum(int(r["prompt_tokens"]) for r in ok)
    completion_tokens = sum(int(r["completion_tokens"]) for r in ok)
    errors = Counter(
        _error_summary(r.get("status"), r.get("error")) for r in results if not r["ok"]
    )
    rps = len(results) / wall_seconds if wall_seconds > 0 else 0.0
    ok_rps = len(ok) / wall_seconds if wall_seconds > 0 else 0.0
    return {
        "config": {
            "base_url": config.base_url,
            "model": config.model,
            "requests": config.requests,
            "concurrency": config.concurrency,
            "stream": config.stream,
            "max_tokens": config.max_tokens,
        },
        "wall_seconds": round(wall_seconds, 3),
        "completed": len(ok),
        "failed": len(results) - len(ok),
        "requests_per_second": round(rps, 3),
        "successful_requests_per_second": round(ok_rps, 3),
        "output_tokens_per_second": (
            round(completion_tokens / wall_seconds, 3) if wall_seconds > 0 else 0.0
        ),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": summarize(ttfts),
        "latency_ms": summarize(latencies),
        "errors": dict(errors),
    }


async def run_load(
    config: LoadConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Execute the load plan and return the report dict.

    ``transport`` is injectable so tests can run the generator against an
    in-process stub without opening sockets.
    """
    total = max(0, int(config.requests))
    concurrency = max(1, min(int(config.concurrency), total or 1))
    limits = httpx.Limits(
        max_connections=concurrency, max_keepalive_connections=concurrency
    )
    timeout = httpx.Timeout(config.timeout)
    results: list[dict[str, Any]] = [{} for _ in range(total)]
    next_index = 0
    async with httpx.AsyncClient(
        base_url=config.base_url,
        transport=transport,
        limits=limits,
        timeout=timeout,
    ) as client:

        async def worker() -> None:
            nonlocal next_index
            while True:
                index = next_index
                next_index += 1
                if index >= total:
                    return
                results[index] = await _request_once(client, config)

        started = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall_seconds = time.perf_counter() - started

    return summarize_results(config, results, wall_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python benchmarks/api_load.py",
        description="Concurrent load test for LoraServe /v1/chat/completions.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("LORASERVE_API_KEY"),
        help="API key (defaults to $LORASERVE_API_KEY)",
    )
    parser.add_argument("--model", default="base")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--no-stream", dest="stream", action="store_false", default=True,
        help="send non-streaming requests instead of SSE",
    )
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--output", default=None, help="also write the JSON report to this file"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv if argv is not None else None)
    if not args.api_key:
        parser.error("--api-key or LORASERVE_API_KEY is required")
    if args.requests < 1:
        parser.error("--requests must be >= 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")
    config = LoadConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        requests=args.requests,
        concurrency=args.concurrency,
        stream=args.stream,
        max_tokens=args.max_tokens,
        prompt=args.prompt,
        timeout=args.timeout,
    )
    report = asyncio.run(run_load(config))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["completed"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
