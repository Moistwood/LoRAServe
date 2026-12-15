"""Minimal Prometheus metrics registry (no third-party dependency)."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    items = [f'{key}="{_escape(str(value))}"' for key, value in sorted(labels.items())]
    return "{" + ",".join(items) + "}"


class MetricsRegistry:
    """Thread-safe counters and durations rendered in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._http_duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._inference_requests: dict[tuple[str, str], int] = defaultdict(int)
        self._inference_tokens: dict[str, int] = defaultdict(int)

    # ---------------------------------------------------------------- updates
    def observe_http(self, method: str, path: str, status: int, duration_s: float) -> None:
        path = path or "unmatched"
        with self._lock:
            self._http_requests[(method, path, str(status))] += 1
            self._http_duration_sum[(method, path)] += duration_s
            self._http_duration_count[(method, path)] += 1

    def observe_inference(
        self,
        *,
        status: str,
        stream: bool,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self._lock:
            self._inference_requests[(status, "true" if stream else "false")] += 1
            self._inference_tokens["prompt"] += max(0, prompt_tokens)
            self._inference_tokens["completion"] += max(0, completion_tokens)

    # ----------------------------------------------------------------- render
    def render(
        self,
        *,
        snapshot: Any = None,
        redis_up: bool = True,
        db_up: bool = True,
        engine_running: bool = False,
        training_counts: dict[str, int] | None = None,
        training_heartbeat_lag: float | None = None,
    ) -> str:
        lines: list[str] = []

        def counter(name: str, help_text: str, samples: list[tuple[dict[str, str], float]]) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} counter")
            for labels, value in samples:
                lines.append(f"{name}{_labels(labels)} {value}")

        def gauge(name: str, help_text: str, samples: list[tuple[dict[str, str], float]]) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            for labels, value in samples:
                lines.append(f"{name}{_labels(labels)} {value}")

        with self._lock:
            http_requests = sorted(self._http_requests.items())
            duration_sum = dict(self._http_duration_sum)
            duration_count = dict(self._http_duration_count)
            inference_requests = sorted(self._inference_requests.items())
            inference_tokens = sorted(self._inference_tokens.items())

        counter(
            "loraserve_http_requests_total",
            "Total HTTP requests handled.",
            [
                ({"method": method, "path": path, "status": status}, count)
                for (method, path, status), count in http_requests
            ],
        )
        lines.append("# HELP loraserve_http_request_duration_seconds HTTP request duration.")
        lines.append("# TYPE loraserve_http_request_duration_seconds summary")
        for (method, path), total in sorted(duration_sum.items()):
            labels = _labels({"method": method, "path": path})
            lines.append(f"loraserve_http_request_duration_seconds_sum{labels} {total:.6f}")
            lines.append(
                "loraserve_http_request_duration_seconds_count"
                f"{labels} {duration_count.get((method, path), 0)}"
            )

        counter(
            "loraserve_inference_requests_total",
            "Chat completion requests by terminal status.",
            [
                ({"status": status, "stream": stream}, count)
                for (status, stream), count in inference_requests
            ],
        )
        counter(
            "loraserve_inference_tokens_total",
            "Billable inference tokens by kind.",
            [({"kind": kind}, count) for kind, count in inference_tokens],
        )

        gauge("loraserve_redis_up", "1 when Redis answered the last probe.", [({}, 1 if redis_up else 0)])
        gauge("loraserve_db_up", "1 when Postgres answered the last probe.", [({}, 1 if db_up else 0)])
        gauge(
            "loraserve_engine_running",
            "1 when the engine worker thread is running.",
            [({}, 1 if engine_running else 0)],
        )
        if training_counts is not None:
            gauge(
                "loraserve_training_jobs",
                "Fine-tuning jobs by status.",
                [
                    ({"status": status}, float(count))
                    for status, count in sorted(training_counts.items())
                ],
            )
            lag_samples: list[tuple[dict[str, str], float]] = []
            if training_heartbeat_lag is not None:
                lag_samples.append(({}, float(training_heartbeat_lag)))
            gauge(
                "loraserve_training_worker_heartbeat_lag_seconds",
                "Seconds since the latest heartbeat of any RUNNING training job.",
                lag_samples,
            )

        if snapshot is not None:
            gauge(
                "loraserve_engine_kv_blocks_used",
                "Allocated KV cache blocks.",
                [({}, float(getattr(snapshot, "kv_blocks_used", 0)))],
            )
            gauge(
                "loraserve_engine_kv_blocks_total",
                "Total KV cache blocks.",
                [({}, float(getattr(snapshot, "kv_blocks_total", 0)))],
            )
            gauge(
                "loraserve_engine_running_sequences",
                "Sequences currently running on the engine.",
                [({}, float(getattr(snapshot, "num_running_sequences", 0)))],
            )
            gauge(
                "loraserve_engine_waiting_sequences",
                "Sequences waiting for scheduling.",
                [({}, float(getattr(snapshot, "num_waiting_sequences", 0)))],
            )
            counter(
                "loraserve_worker_requests_total",
                "Engine worker requests by outcome.",
                [
                    ({"state": "completed"}, float(getattr(snapshot, "requests_completed", 0))),
                    ({"state": "cancelled"}, float(getattr(snapshot, "requests_cancelled", 0))),
                    ({"state": "failed"}, float(getattr(snapshot, "requests_failed", 0))),
                ],
            )
            counter(
                "loraserve_worker_tokens_total",
                "Engine worker processed tokens by kind.",
                [
                    ({"kind": "prompt"}, float(getattr(snapshot, "prompt_tokens", 0))),
                    ({"kind": "completion"}, float(getattr(snapshot, "completion_tokens", 0))),
                ],
            )

        return "\n".join(lines) + "\n"
