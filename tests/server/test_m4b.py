"""Tests for M4B: SSE streaming, cancellation, quotas, idempotency, usage/ops.

Like the M4A tests these run against a real Postgres test database and a real
Redis test database (db 15), with a scripted FakeWorker standing in for the
GPU engine.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx

from engine.cache.block_manager import OutOfMemoryError
from engine.server.quota import RedisQuota, month_key, usage_key
from engine.server.worker import GenerationResult


# --------------------------------------------------------------------- helpers
async def create_tenant(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    *,
    name: str | None = None,
    quotas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp = await client.post(
        "/admin/tenants",
        json={"name": name or f"t-{uuid.uuid4().hex[:8]}"},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    tenant = resp.json()
    if quotas:
        resp = await client.patch(
            f"/admin/tenants/{tenant['id']}/quotas",
            json=quotas,
            headers=admin_headers,
        )
        assert resp.status_code == 200, resp.text
    return tenant


async def create_key(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    tenant_id: str,
    scopes: list[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    resp = await client.post(
        f"/admin/tenants/{tenant_id}/keys",
        json={"scopes": scopes},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return {"Authorization": f"Bearer {body['key']}"}, body


def chat_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "base",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello world"},
        ],
    }
    body.update(overrides)
    return body


def parse_sse(text: str) -> tuple[list[dict[str, Any]], bool]:
    chunks: list[dict[str, Any]] = []
    done = False
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        assert block.startswith("data: "), block
        payload = block[len("data: ") :]
        if payload == "[DONE]":
            done = True
            continue
        chunks.append(json.loads(payload))
    return chunks, done


def content_of(chunks: list[dict[str, Any]]) -> str:
    return "".join(
        choice.get("delta", {}).get("content", "")
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )


async def usage_rows(db, tenant_id: str) -> list[dict[str, Any]]:
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT * FROM usage_records WHERE tenant_id = %s ORDER BY created_at",
            (tenant_id,),
        )
        return list(await cur.fetchall())


async def usage_row(db, request_id: str) -> dict[str, Any] | None:
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT * FROM usage_records WHERE request_id = %s", (request_id,)
        )
        return await cur.fetchone()


async def wait_for_usage(
    db, *, request_id: str | None = None, tenant_id: str | None = None,
    count: int = 1, timeout: float = 3.0,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if request_id is not None:
            row = await usage_row(db, request_id)
            if row is not None:
                return [row]
        elif tenant_id is not None:
            rows = await usage_rows(db, tenant_id)
            if len(rows) >= count:
                return rows
        await asyncio.sleep(0.02)
    raise AssertionError("usage record did not appear in time")


async def assert_quota_settled(
    redis, tenant_id: str, expected_usage: int
) -> None:
    month = month_key(datetime.now(timezone.utc))
    value = await redis.get(usage_key(tenant_id, month))
    assert int(value or 0) == expected_usage, f"usage counter is {value!r}"
    assert await redis.keys("ls:resv:*") == []
    settled = [key async for key in redis.scan_iter(match="ls:settled:*")]
    assert len(settled) >= 1


class FailingRedis:
    """Minimal Redis stand-in whose every operation raises ConnectionError."""

    async def ping(self) -> bool:
        raise ConnectionError("redis down")

    async def get(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def delete(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def eval(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def exists(self, *args, **kwargs):
        raise ConnectionError("redis down")


# ------------------------------------------------------- streaming lifecycle
async def test_stream_chat_basic_with_usage(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    db,
    redis,
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(stream=True, stream_options={"include_usage": True}),
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"
    request_id = resp.headers["x-request-id"]

    chunks, done = parse_sse(resp.text)
    assert done is True
    # role + 3 content + finish + usage
    assert len(chunks) == 6, chunks

    role = chunks[0]
    assert role["object"] == "chat.completion.chunk"
    assert role["model"] == "base"
    assert role["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert all(chunk["id"] == role["id"] for chunk in chunks)
    assert content_of(chunks) == "t11 t12 t13"

    finish = chunks[-2]
    assert finish["choices"][0]["finish_reason"] == "stop"
    assert finish["choices"][0]["delta"] == {}

    usage_chunk = chunks[-1]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {
        "prompt_tokens": 6,
        "completion_tokens": 3,
        "total_tokens": 9,
    }

    row = await wait_for_usage(db, request_id=request_id)
    record = row[0]
    assert record["status"] == "completed"
    assert record["stream"] is True
    assert record["prompt_tokens"] == 6
    assert record["completion_tokens"] == 3
    assert record["total_tokens"] == 9
    assert record["model"] == "base"
    assert record["adapter_id"] is None
    assert record["queue_ms"] == 1.0
    assert record["total_ms"] == 2.5

    await assert_quota_settled(redis, tenant["id"], 9)


async def test_stream_without_usage_chunk_by_default(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True), headers=headers
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert len(chunks) == 5  # role + 3 content + finish
    assert all("usage" not in chunk for chunk in chunks)
    assert content_of(chunks) == "t11 t12 t13"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    assert rows[0]["status"] == "completed"
    assert rows[0]["stream"] is True


async def test_stream_stop_sequence_truncates_and_cancels(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_chunks = [[11], [12], [13]]

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(stream=True, stop=["t12"]),
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert content_of(chunks) == "t11 "
    finish = chunks[-1]
    assert finish["choices"][0]["finish_reason"] == "stop"
    handle = client.worker.stream_handles[0]
    assert handle.cancel_reasons == ["stop"]

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    record = rows[0]
    assert record["status"] == "completed"
    assert record["completion_tokens"] == 2
    assert record["total_tokens"] == 8


async def test_stream_stop_sequence_holds_back_and_flushes_prefix(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_chunks = [[13]]

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(stream=True, stop=["t13x"]),
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert content_of(chunks) == "t13"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


async def test_stream_stop_sequence_absent_emits_everything(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(stream=True, stop=["zzz"]),
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert content_of(chunks) == "t11 t12 t13"


async def test_stream_length_finish_reason(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_finish_reason = "length"

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True), headers=headers
    )
    assert resp.status_code == 200, resp.text
    chunks, _ = parse_sse(resp.text)
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    assert rows[0]["status"] == "completed"


async def test_stream_mid_error_emits_error_event_and_failed_usage(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db, redis
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_mid_error = OutOfMemoryError("kv full")
    client.worker.stream_mid_error_after = 1

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True), headers=headers
    )
    assert resp.status_code == 200, resp.text
    request_id = resp.headers["x-request-id"]
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert content_of(chunks) == "t11"
    error_chunk = chunks[-1]
    assert "choices" not in error_chunk
    error = error_chunk["error"]
    assert error["code"] == "out_of_memory"
    assert error["type"] == "server_error"
    assert error["message"] == "kv full"
    assert error["request_id"] == request_id

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    record = rows[0]
    assert record["status"] == "failed"
    assert record["prompt_tokens"] == 0
    assert record["completion_tokens"] == 0
    assert record["total_tokens"] == 0
    # Reservation refunded: usage key was INCRBY'd by the reservation and then
    # decremented back to zero by settlement.
    month = month_key(datetime.now(timezone.utc))
    assert int(await redis.get(usage_key(tenant["id"], month)) or 0) == 0
    assert await redis.keys("ls:resv:*") == []


async def test_stream_slow_client_cancels_and_bills(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_slow_client = True

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True), headers=headers
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is False
    assert content_of(chunks) == ""
    assert len(chunks) == 1  # the initial role chunk only

    handle = client.worker.stream_handles[0]
    assert handle.cancel_reasons == ["slow_client"]

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    record = rows[0]
    assert record["status"] == "cancelled"
    assert record["stream"] is True
    assert record["prompt_tokens"] == 6
    assert record["completion_tokens"] == 0
    assert record["total_tokens"] == 6


async def _asgi_post_chat(
    app,
    headers: dict[str, str],
    body: dict[str, Any],
    *,
    disconnect_after_chunks: int = 1,
) -> bytes:
    """Drive the ASGI app directly so the client can hang up mid-stream."""
    payload = json.dumps(body).encode("utf-8")
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in headers.items()
    ]
    raw_headers += [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode()),
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent_body = False
    received_chunks: list[bytes] = []
    disconnect = asyncio.Event()

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200, message
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                received_chunks.append(chunk)
            if (
                message.get("more_body", False)
                and len(received_chunks) >= disconnect_after_chunks
            ):
                disconnect.set()

    await asyncio.wait_for(app(scope, receive, send), timeout=5.0)
    return b"".join(received_chunks)


async def test_stream_client_disconnect_cancels_and_bills(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db, redis
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    # Keep the fake engine from producing anything until it is cancelled, so
    # the hang-up happens while the call is genuinely in flight.
    client.worker.stream_gate = asyncio.Event()

    raw = await _asgi_post_chat(client.app, headers, chat_body(stream=True))
    chunks, done = parse_sse(raw.decode())
    assert done is False
    assert len(chunks) == 1  # role chunk
    assert content_of(chunks) == ""

    handle = client.worker.stream_handles[0]
    assert handle.cancel_reasons == ["client_disconnect"]
    client.worker.stream_gate.set()

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    record = rows[0]
    assert record["status"] == "cancelled"
    assert record["stream"] is True
    assert record["prompt_tokens"] == 6
    assert record["completion_tokens"] == 0
    assert record["total_tokens"] == 6

    month = month_key(datetime.now(timezone.utc))
    assert int(await redis.get(usage_key(tenant["id"], month)) or 0) == 6
    assert await redis.keys("ls:resv:*") == []


async def test_stream_routes_to_active_adapter(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["control", "inference"]
    )
    resp = await client.post(
        "/v1/adapters",
        json={"name": "lora-s", "artifact_path": "paths/lora-s"},
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    adapter = resp.json()
    await client.db.add_eval_run(
        tenant_id=tenant["id"],
        adapter_id=adapter["id"],
        dataset_path="test-dataset",
        metrics={"score": 0.9},
        passed=True,
    )
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=headers)
    assert resp.status_code == 200, resp.text

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(model="lora-s", stream=True),
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    chunks, done = parse_sse(resp.text)
    assert done is True
    assert all(chunk["model"] == "lora-s" for chunk in chunks)
    assert client.worker.stream_calls[-1]["adapter_id"] == adapter["id"]
    # the inference server lazily loads adapters activated after startup
    assert client.worker.ensured_adapters == [
        {"adapter_id": adapter["id"], "path": adapter["artifact_path"]}
    ]

    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    assert str(rows[0]["adapter_id"]) == adapter["id"]


async def test_chat_adapter_load_failure_returns_503(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["control", "inference"]
    )
    resp = await client.post(
        "/v1/adapters",
        json={"name": "lora-broken", "artifact_path": "paths/lora-broken"},
        headers=headers,
    )
    assert resp.status_code == 201, resp.text
    adapter = resp.json()
    await client.db.add_eval_run(
        tenant_id=tenant["id"],
        adapter_id=adapter["id"],
        dataset_path="test-dataset",
        metrics={"score": 0.9},
        passed=True,
    )
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=headers)
    assert resp.status_code == 200, resp.text

    client.worker.ensure_adapter_error = RuntimeError("adapter file is corrupt")
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="lora-broken"), headers=headers
    )
    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["code"] == "adapter_unavailable"
    assert client.worker.calls == []


# ------------------------------------------------------- quotas / idempotency
async def test_monthly_quota_exceeded_returns_429(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(
        client, admin_headers, quotas={"monthly_token_limit": 10}
    )
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )

    # reserve = prompt (6) + max_tokens (8) = 14 > 10
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )
    assert resp.status_code == 429, resp.text
    error = resp.json()["error"]
    assert error["code"] == "quota_exceeded"
    assert error["type"] == "insufficient_quota"
    assert "Retry-After" not in resp.headers
    assert client.worker.calls == []
    assert await usage_rows(db, tenant["id"]) == []


async def test_rpm_limit_returns_429_with_retry_after(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers, quotas={"rpm_limit": 1})
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    first = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )
    assert first.status_code == 200, first.text

    second = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )
    assert second.status_code == 429, second.text
    error = second.json()["error"]
    assert error["code"] == "rate_limit_exceeded"
    assert error["type"] == "rate_limit_error"
    assert second.headers["retry-after"] == "1"
    assert len(client.worker.calls) == 1


async def test_quota_backend_down_returns_503_and_skips_engine(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    original_quota = client.app.state.quota
    original_redis = client.app.state.redis
    broken = FailingRedis()
    client.app.state.redis = broken
    client.app.state.quota = RedisQuota(broken)
    try:
        resp = await client.post(
            "/v1/chat/completions", json=chat_body(), headers=headers
        )
    finally:
        client.app.state.quota = original_quota
        client.app.state.redis = original_redis

    assert resp.status_code == 503, resp.text
    error = resp.json()["error"]
    assert error["code"] == "service_unavailable"
    assert error["type"] == "server_error"
    assert client.worker.calls == []
    assert await usage_rows(db, tenant["id"]) == []


async def test_idempotent_non_stream_request_replays_cached_response(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    body = chat_body(client_request_id="cid-non-stream")

    first = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert "x-idempotent-replay" not in first.headers

    second = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert second.status_code == 200, second.text
    assert second.headers["x-idempotent-replay"] == "true"
    assert second.json() == first.json()
    assert len(client.worker.calls) == 1
    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    assert len(rows) == 1
    assert rows[0]["status"] == "completed"


async def test_idempotent_stream_request_replays_cached_sse(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    body = chat_body(
        stream=True,
        stream_options={"include_usage": True},
        client_request_id="cid-stream",
    )

    first = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert first.status_code == 200, first.text
    assert first.headers["content-type"].startswith("text/event-stream")

    second = await client.post("/v1/chat/completions", json=body, headers=headers)
    assert second.status_code == 200, second.text
    assert second.headers["x-idempotent-replay"] == "true"
    assert second.text == first.text
    assert second.headers["content-type"].startswith("text/event-stream")
    assert len(client.worker.stream_calls) == 1
    rows = await wait_for_usage(db, tenant_id=tenant["id"])
    assert len(rows) == 1
    assert rows[0]["stream"] is True


async def test_in_flight_client_request_id_returns_409_invalid_state(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    redis,
    db,
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    await redis.set(
        f"ls:idem:{tenant['id']}:cid-busy",
        json.dumps({"state": "in_progress"}),
        ex=60,
    )

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(client_request_id="cid-busy"),
        headers=headers,
    )
    assert resp.status_code == 409, resp.text
    assert resp.json()["error"]["code"] == "request_in_progress"
    assert client.worker.calls == []
    assert await usage_rows(db, tenant["id"]) == []


async def test_failed_request_clears_inflight_idempotency_record(
    client: httpx.AsyncClient, admin_headers: dict[str, str], redis
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.error = OutOfMemoryError("kv full")

    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(client_request_id="cid-fail"),
        headers=headers,
    )
    assert resp.status_code == 503, resp.text
    assert (
        await redis.get(f"ls:idem:{tenant['id']}:cid-fail") is None
    ), "failed request must release the client_request_id"


# ------------------------------------------------------------------ usage/ops
async def test_usage_endpoints_aggregate_and_isolate(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant_a = await create_tenant(client, admin_headers, name="usage-a")
    headers_a, _key_a = await create_key(
        client, admin_headers, tenant_a["id"], ["inference", "control"]
    )
    tenant_b = await create_tenant(client, admin_headers, name="usage-b")
    headers_b, _ = await create_key(
        client, admin_headers, tenant_b["id"], ["inference"]
    )
    resp = await client.post(
        "/v1/adapters",
        json={"name": "lora-u", "artifact_path": "paths/lora-u"},
        headers=headers_a,
    )
    assert resp.status_code == 201, resp.text
    adapter = resp.json()
    await client.db.add_eval_run(
        tenant_id=tenant_a["id"],
        adapter_id=adapter["id"],
        dataset_path="test-dataset",
        metrics={"score": 0.9},
        passed=True,
    )
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/activate", headers=headers_a
    )
    assert resp.status_code == 200, resp.text

    for model in ("base", "lora-u"):
        resp = await client.post(
            "/v1/chat/completions", json=chat_body(model=model), headers=headers_a
        )
        assert resp.status_code == 200, resp.text
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers_b
    )
    assert resp.status_code == 200, resp.text

    resp = await client.get(
        "/v1/usage", params={"group_by": "adapter"}, headers=headers_a
    )
    assert resp.status_code == 200, resp.text
    summary = resp.json()
    assert summary["object"] == "usage.summary"
    assert summary["group_by"] == "adapter"
    assert summary["requests"] == 2
    assert summary["prompt_tokens"] == 12
    assert summary["completion_tokens"] == 6
    assert summary["total_tokens"] == 18
    groups = {group["key"]: group for group in summary["groups"]}
    assert set(groups) == {"base", adapter["id"]}
    assert groups["base"]["requests"] == 1
    assert groups[adapter["id"]]["requests"] == 1

    # tenant isolation: tenant B only sees its own request
    resp = await client.get("/v1/usage", headers=headers_b)
    assert resp.status_code == 200
    assert resp.json()["requests"] == 1

    # admin view can see all tenants and filter by tenant
    resp = await client.get(
        "/admin/usage",
        params={"group_by": "tenant", "from": "2020-01-01T00:00:00Z"},
        headers=admin_headers,
    )
    assert resp.status_code == 200, resp.text
    admin_summary = resp.json()
    assert admin_summary["requests"] == 3
    assert admin_summary["tenant_id"] is None
    assert {group["key"] for group in admin_summary["groups"]} == {
        tenant_a["id"],
        tenant_b["id"],
    }

    resp = await client.get(
        "/admin/usage",
        params={"tenant_id": tenant_a["id"], "group_by": "day"},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["requests"] == 2

    # inference key cannot read the admin view
    resp = await client.get("/admin/usage", headers=headers_a)
    assert resp.status_code == 403

    # validation
    resp = await client.get(
        "/v1/usage", params={"group_by": "tenant"}, headers=headers_a
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"
    resp = await client.get(
        "/v1/usage",
        params={"from": "not-a-date"},
        headers=headers_a,
    )
    assert resp.status_code == 400
    resp = await client.get(
        "/v1/usage",
        params={"from": "2030-01-01T00:00:00Z", "to": "2020-01-01T00:00:00Z"},
        headers=headers_a,
    )
    assert resp.status_code == 400


async def test_usage_summary_reflects_stream_statuses(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.stream_chunks = [[11], [12], [13]]

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stream=True), headers=headers
    )
    assert resp.status_code == 200, resp.text
    # The SSE stream settles in the background; wait until the row is visible
    # before asserting token totals.
    deadline = time.monotonic() + 3.0
    summary: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = await client.get("/v1/usage", headers=headers)
        assert resp.status_code == 200
        summary = resp.json()
        if summary["requests"] == 1:
            break
        await asyncio.sleep(0.02)
    assert summary["requests"] == 1
    assert summary["total_tokens"] == 9


async def test_readyz_reports_redis_down(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    broken = FailingRedis()
    original = client.app.state.redis
    client.app.state.redis = broken
    try:
        resp = await client.get("/readyz")
        metrics = await client.get("/metrics")
    finally:
        client.app.state.redis = original

    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["code"] == "not_ready"
    assert "redis=down" in resp.json()["error"]["message"]
    assert "loraserve_redis_up 0" in metrics.text


async def test_metrics_endpoint_exposes_http_inference_and_engine_metrics(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )
    assert resp.status_code == 200, resp.text

    metrics = await client.get("/metrics")
    assert metrics.status_code == 200
    assert metrics.headers["content-type"].startswith("text/plain")
    text = metrics.text
    assert '# TYPE loraserve_http_requests_total counter' in text
    assert (
        'loraserve_http_requests_total{method="POST",'
        'path="/v1/chat/completions",status="200"} 1'
    ) in text
    assert 'loraserve_inference_requests_total{status="completed",stream="false"} 1' in text
    assert 'loraserve_inference_tokens_total{kind="prompt"} 6' in text
    assert 'loraserve_inference_tokens_total{kind="completion"} 3' in text
    assert "loraserve_redis_up 1" in text
    assert "loraserve_db_up 1" in text
    assert "loraserve_engine_running 1" in text
    assert "loraserve_engine_kv_blocks_used 5" in text
    assert "loraserve_engine_kv_blocks_total 16" in text
    assert "loraserve_engine_running_sequences 1" in text
    assert "loraserve_engine_waiting_sequences 2" in text
    assert 'loraserve_worker_requests_total{state="completed"} 7' in text
    assert 'loraserve_worker_requests_total{state="cancelled"} 0' in text
    assert 'loraserve_worker_requests_total{state="failed"} 0' in text
    assert 'loraserve_worker_tokens_total{kind="prompt"} 70' in text
    assert 'loraserve_worker_tokens_total{kind="completion"} 30' in text


async def test_non_stream_stop_sequence_truncates_content(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    client.worker.result = GenerationResult(
        generated_ids=[11, 12, 13],
        finish_reason="length",
        prompt_tokens=0,
        completion_tokens=3,
    )

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stop=["t12"]), headers=headers
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    choice = payload["choices"][0]
    assert choice["message"]["content"] == "t11 "
    assert choice["finish_reason"] == "stop"
    assert payload["usage"]["completion_tokens"] == 3
