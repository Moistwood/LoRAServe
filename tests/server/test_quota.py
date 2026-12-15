"""Unit tests for M4B building blocks: StopSequenceFilter, RedisQuota, idempotency.

Redis tests use the dedicated test database (db 15) from conftest.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from engine.server.quota import (
    RESV_PREFIX,
    IdempotencyStore,
    QuotaBackendUnavailable,
    QuotaRejection,
    RedisQuota,
    month_key,
    usage_key,
)
from engine.server.sse import (
    SSE_DONE,
    StopSequenceFilter,
    chat_completion_chunk,
    encode_sse,
)

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)


class FailingRedis:
    async def eval(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def get(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def set(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def delete(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def exists(self, *args, **kwargs):
        raise ConnectionError("redis down")

    async def ping(self, *args, **kwargs):
        raise ConnectionError("redis down")

    def scan_iter(self, *args, **kwargs):
        raise ConnectionError("redis down")


async def reserve(
    quota: RedisQuota,
    *,
    tenant_id: str = "t1",
    request_id: str | None = None,
    monthly_limit: int | None = 1000,
    rpm_limit: int | None = 100,
    tpm_limit: int | None = 10000,
    tokens: int = 10,
    now: datetime = NOW,
    loader=None,
) -> int:
    return await quota.reserve(
        tenant_id=tenant_id,
        request_id=request_id or f"req-{tokens}",
        monthly_limit=monthly_limit,
        rpm_limit=rpm_limit,
        tpm_limit=tpm_limit,
        reserve_tokens=tokens,
        db_usage_loader=loader,
        now=now,
    )


# ------------------------------------------------------------ StopSequence
def test_stop_filter_without_stops_passes_through():
    filt = StopSequenceFilter([])
    assert filt.feed("hello ") == "hello "
    assert filt.feed("world") == "world"
    assert filt.stopped is False
    assert filt.flush() == ""


def test_stop_filter_cuts_at_earliest_sequence_across_any_stop():
    filt = StopSequenceFilter(["BBB", "aa"])
    assert filt.feed("xaaabbb") == "x"
    assert filt.stopped is True
    assert filt.feed("more") == ""
    assert filt.flush() == ""


def test_stop_filter_holds_back_partial_prefix_and_flushes_when_not_matched():
    filt = StopSequenceFilter(["world"])
    assert filt.feed("hello wor") == "hello "
    assert filt.stopped is False
    assert filt.feed("x") == "worx"
    assert filt.flush() == ""


def test_stop_filter_matches_across_chunks_and_drops_stop_text():
    filt = StopSequenceFilter(["WORLD"])
    assert filt.feed("hello WOR") == "hello "
    assert filt.feed("LD!") == ""
    assert filt.stopped is True
    assert filt.flush() == ""


def test_stop_filter_handles_overlapping_prefixes():
    filt = StopSequenceFilter(["ab", "abc"])
    # "ab" matches immediately even though "abc" shares the prefix.
    assert filt.feed("abc") == ""
    assert filt.stopped is True


def test_stop_filter_flush_releases_held_suffix():
    filt = StopSequenceFilter(["END"])
    assert filt.feed("result EN") == "result "
    assert filt.stopped is False
    assert filt.flush() == "EN"


def test_sse_encoding_and_chunk_shape():
    chunk = chat_completion_chunk(
        chunk_id="chatcmpl-1",
        model="base",
        created=123,
        delta={"content": "你好"},
        finish_reason=None,
    )
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"] == [
        {"index": 0, "delta": {"content": "你好"}, "finish_reason": None}
    ]
    encoded = encode_sse(chunk)
    assert encoded.startswith("data: {")
    assert encoded.endswith("\n\n")
    assert "你好" in encoded  # ensure_ascii=False
    assert SSE_DONE == "data: [DONE]\n\n"

    usage_chunk = chat_completion_chunk(
        chunk_id="chatcmpl-1",
        model="base",
        created=123,
        delta={},
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        include_choices=False,
    )
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["total_tokens"] == 3


# ---------------------------------------------------------------- RedisQuota
async def test_reserve_and_settle_refund_difference(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-refund"
    assert await reserve(quota, tenant_id=tenant, request_id="r1", tokens=10) == 10
    key = usage_key(tenant, month_key(NOW))
    assert int(await redis.get(key) or 0) == 10
    assert await redis.exists(f"{RESV_PREFIX}r1") == 1

    assert await quota.settle("r1", 4) == -6  # refund 6
    assert int(await redis.get(key) or 0) == 4
    assert await redis.exists(f"{RESV_PREFIX}r1") == 0
    assert await redis.exists("ls:settled:r1") == 1

    # Settlement is idempotent.
    assert await quota.settle("r1", 99) == 0
    assert int(await redis.get(key) or 0) == 4
    assert await quota.get_monthly_usage(tenant, NOW) == 4


async def test_reserve_and_settle_charges_extra_tokens(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-charge"
    await reserve(quota, tenant_id=tenant, request_id="r2", tokens=10)
    assert await quota.settle("r2", 15) == 5
    key = usage_key(tenant, month_key(NOW))
    assert int(await redis.get(key) or 0) == 15


async def test_settle_without_reservation_marks_settled_and_keeps_usage(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-missing"
    key = usage_key(tenant, month_key(NOW))
    await redis.set(key, 7)
    assert await quota.settle("never-reserved", 50) == 0
    assert int(await redis.get(key) or 0) == 7
    assert await redis.exists("ls:settled:never-reserved") == 1


async def test_monthly_quota_rejection_leaves_state_untouched(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-monthly"
    with pytest.raises(QuotaRejection) as info:
        await reserve(
            quota, tenant_id=tenant, request_id="r3", tokens=11, monthly_limit=10
        )
    assert info.value.status_code == 429
    assert info.value.code == "quota_exceeded"
    key = usage_key(tenant, month_key(NOW))
    assert int(await redis.get(key) or 0) == 0
    assert await redis.exists(f"{RESV_PREFIX}r3") == 0
    # No RPM slot was consumed by the rejected request.
    assert await reserve(
        quota, tenant_id=tenant, request_id="r4", tokens=10, monthly_limit=10
    ) == 10
    assert int(await redis.get(key) or 0) == 10


async def test_monthly_counter_is_rebuilt_from_database_once(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-rebuild"
    calls: list[tuple[str, str, str]] = []

    async def loader(tid: str, start: str, end: str) -> int:
        calls.append((tid, start, end))
        return 40

    assert await reserve(
        quota,
        tenant_id=tenant,
        request_id="r5",
        tokens=10,
        monthly_limit=100,
        loader=loader,
    ) == 10
    key = usage_key(tenant, month_key(NOW))
    assert int(await redis.get(key) or 0) == 50
    assert len(calls) == 1
    assert calls[0][0] == tenant

    # Counter now exists in Redis; the loader must not be called again.
    assert await reserve(
        quota,
        tenant_id=tenant,
        request_id="r6",
        tokens=10,
        monthly_limit=100,
        loader=loader,
    ) == 10
    assert len(calls) == 1
    assert int(await redis.get(key) or 0) == 60


async def test_rpm_limit_rejects_request_over_window(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-rpm"
    for i in range(2):
        await reserve(
            quota, tenant_id=tenant, request_id=f"rpm-{i}", rpm_limit=2, tokens=1
        )
    with pytest.raises(QuotaRejection) as info:
        await reserve(
            quota, tenant_id=tenant, request_id="rpm-2", rpm_limit=2, tokens=1
        )
    assert info.value.code == "rate_limit_exceeded"
    assert "requests per minute" in info.value.message
    # One second later the slot is still taken...
    with pytest.raises(QuotaRejection):
        await reserve(
            quota,
            tenant_id=tenant,
            request_id="rpm-3",
            rpm_limit=2,
            tokens=1,
            now=NOW + timedelta(seconds=1),
        )
    # ...but after the 60s sliding window it is free again.
    assert await reserve(
        quota,
        tenant_id=tenant,
        request_id="rpm-4",
        rpm_limit=2,
        tokens=1,
        now=NOW + timedelta(seconds=61),
    ) == 1


async def test_tpm_token_bucket_rejects_and_refills(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-tpm"
    await reserve(
        quota, tenant_id=tenant, request_id="tpm-0", tpm_limit=10, tokens=8
    )
    with pytest.raises(QuotaRejection) as info:
        await reserve(
            quota, tenant_id=tenant, request_id="tpm-1", tpm_limit=10, tokens=5
        )
    assert info.value.code == "rate_limit_exceeded"
    assert "token rate limit" in info.value.message
    # Bucket refills at tpm_limit/60 tokens per second; after 60s it is full.
    assert await reserve(
        quota,
        tenant_id=tenant,
        request_id="tpm-2",
        tpm_limit=10,
        tokens=10,
        now=NOW + timedelta(seconds=60),
    ) == 10


async def test_release_orphan_reservations_refunds_and_removes(redis):
    quota = RedisQuota(redis)
    tenant = "tenant-orphan"
    await reserve(quota, tenant_id=tenant, request_id="orphan-1", tokens=10)
    await reserve(quota, tenant_id=tenant, request_id="orphan-2", tokens=20)
    await quota.settle("orphan-1", 3)
    key = usage_key(tenant, month_key(NOW))
    assert int(await redis.get(key) or 0) == 23

    released = await quota.release_orphan_reservations()
    assert released == 1
    assert await redis.exists(f"{RESV_PREFIX}orphan-2") == 0
    assert int(await redis.get(key) or 0) == 3


async def test_failing_redis_raises_quota_backend_unavailable(redis):
    quota = RedisQuota(FailingRedis())
    with pytest.raises(QuotaBackendUnavailable):
        await reserve(quota, tenant_id="t", request_id="r", tokens=1)
    with pytest.raises(QuotaBackendUnavailable):
        await quota.settle("r", 1)
    with pytest.raises(QuotaBackendUnavailable):
        await quota.release_orphan_reservations()
    with pytest.raises(QuotaBackendUnavailable):
        await quota.get_monthly_usage("t", NOW)
    with pytest.raises(QuotaBackendUnavailable):
        await quota.ping()


# ------------------------------------------------------------- idempotency
async def test_idempotency_store_lifecycle(redis):
    store = IdempotencyStore(redis)
    first = await store.begin("tenant-1", "cid-1")
    assert first.state == "started"
    assert first.response is None

    duplicate = await store.begin("tenant-1", "cid-1")
    assert duplicate.state == "in_progress"
    assert await store.begin("tenant-2", "cid-1") == type(first)("started")

    await store.finish(
        "tenant-1",
        "cid-1",
        status_code=200,
        media_type="application/json",
        body='{"ok":true}',
    )
    replayed = await store.begin("tenant-1", "cid-1")
    assert replayed.state == "done"
    assert replayed.response == {
        "state": "done",
        "status_code": 200,
        "media_type": "application/json",
        "body": '{"ok":true}',
    }

    await store.abort("tenant-1", "cid-1")
    assert (await store.begin("tenant-1", "cid-1")).state == "started"
    stored: Any = json.loads(await redis.get("ls:idem:tenant-1:cid-1"))
    assert stored == {"state": "in_progress"}


async def test_idempotency_store_fails_closed_when_redis_is_down():
    store = IdempotencyStore(FailingRedis())
    with pytest.raises(QuotaBackendUnavailable):
        await store.begin("t", "c")
    with pytest.raises(QuotaBackendUnavailable):
        await store.finish(
            "t", "c", status_code=200, media_type="application/json", body="{}"
        )
    with pytest.raises(QuotaBackendUnavailable):
        await store.abort("t", "c")
