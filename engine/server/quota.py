"""Redis-backed rate limiting, monthly token quota and request idempotency.

Design (docs/design.md 4.4):

* Redis is the atomic real-time point.  A single Lua script checks the sliding
  RPM window, the TPM token bucket and the monthly token budget, then reserves
  ``prompt_tokens + max_tokens`` and registers a reservation with a TTL.
* When the request finishes, a second Lua script settles the reservation
  against the actual ``prompt_tokens + completion_tokens`` (refund or charge
  the difference) and marks the request as settled so duplicate settlements are
  no-ops.
* Postgres ``usage_records`` remains the reconciliation source of truth: if a
  monthly counter is missing from Redis (first request after a restart, or a
  flushed Redis) it is rebuilt from the database before the reservation.
* Reservations left behind by a crashed process are released at startup.
* If Redis is unavailable the whole quota path fails closed with
  :class:`QuotaBackendUnavailable` so callers answer 503.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from redis.exceptions import RedisError

logger = logging.getLogger("loraserve.quota")

USAGE_PREFIX = "ls:usage:"
RESV_PREFIX = "ls:resv:"
SETTLED_PREFIX = "ls:settled:"
IDEM_PREFIX = "ls:idem:"
RPM_PREFIX = "ls:rpm:"
TPM_PREFIX = "ls:tpm:"

MONTH_COUNTER_TTL_SEC = 35 * 24 * 3600
DEFAULT_RESERVATION_TTL_MS = 3600 * 1000
DEFAULT_SETTLED_TTL_SEC = 24 * 3600
DEFAULT_IDEM_TTL_SEC = 24 * 3600


class QuotaBackendUnavailable(RuntimeError):
    """Redis could not be reached; callers should fail closed with 503."""


@dataclass
class QuotaRejection(Exception):
    """A request was refused by a limit (mapped to HTTP 429)."""

    status_code: int
    code: str
    message: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


# ------------------------------------------------------------------ Lua scripts
_RESERVE_SCRIPT = """
-- KEYS: [1]=usage key, [2]=rpm zset, [3]=tpm hash, [4]=reservation key
-- ARGV: [1]=request_id [2]=tenant_id [3]=month_key [4]=now_ms
--       [5]=rpm_limit [6]=tpm_limit [7]=reserve_tokens [8]=resv_ttl_ms
--       [9]=monthly_limit
local now = tonumber(ARGV[4])
local rpm_limit = tonumber(ARGV[5])
local tpm_limit = tonumber(ARGV[6])
local reserve = tonumber(ARGV[7])
local monthly_limit = tonumber(ARGV[9])
local window_start = now - 60000

if rpm_limit > 0 then
  redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', window_start)
  if redis.call('ZCARD', KEYS[2]) >= rpm_limit then
    return {1, 'rate_limit_exceeded', 0}
  end
end

local tokens = tpm_limit
if tpm_limit > 0 then
  local data = redis.call('HMGET', KEYS[3], 'tokens', 'ts')
  local stored = tonumber(data[1])
  local ts = tonumber(data[2])
  if stored ~= nil and ts ~= nil then
    local elapsed = math.max(0, now - ts)
    tokens = math.min(tpm_limit, stored + elapsed * tpm_limit / 60000.0)
  end
  if tokens < reserve then
    return {2, 'rate_limit_exceeded', math.floor(tokens)}
  end
end

local used = 0
if monthly_limit > 0 then
  used = tonumber(redis.call('GET', KEYS[1]) or '0')
  if used + reserve > monthly_limit then
    return {3, 'quota_exceeded', used}
  end
end

if rpm_limit > 0 then
  redis.call('ZADD', KEYS[2], now, ARGV[1])
  redis.call('PEXPIRE', KEYS[2], 120000)
end
if tpm_limit > 0 then
  redis.call('HSET', KEYS[3], 'tokens', tokens - reserve, 'ts', now)
  redis.call('PEXPIRE', KEYS[3], 120000)
end
redis.call('INCRBY', KEYS[1], reserve)
redis.call('EXPIRE', KEYS[1], 3456000)
redis.call('HSET', KEYS[4], 'tenant_id', ARGV[2], 'month_key', ARGV[3], 'amount', reserve)
redis.call('PEXPIRE', KEYS[4], tonumber(ARGV[8]))
return {0, 'ok', used + reserve}
"""

_SETTLE_SCRIPT = """
-- KEYS: [1]=reservation key, [2]=settled marker key
-- ARGV: [1]=usage prefix ("ls:usage:") [2]=actual_tokens [3]=settled_ttl_sec
if redis.call('EXISTS', KEYS[2]) == 1 then
  return {0, 'already_settled', 0}
end
local data = redis.call('HMGET', KEYS[1], 'tenant_id', 'month_key', 'amount')
local tenant_id = data[1]
local month_key = data[2]
local amount = tonumber(data[3])
local delta = 0
if amount ~= nil and tenant_id and month_key then
  local usage_key = ARGV[1] .. tenant_id .. ':' .. month_key
  delta = tonumber(ARGV[2]) - amount
  local used = tonumber(redis.call('INCRBY', usage_key, delta) or '0')
  if used < 0 then
    redis.call('SET', usage_key, 0)
    used = 0
  end
  redis.call('EXPIRE', usage_key, 3456000)
  redis.call('DEL', KEYS[1])
end
redis.call('SET', KEYS[2], '1', 'EX', tonumber(ARGV[3]))
return {1, 'settled', delta}
"""

_RELEASE_SCRIPT = """
-- KEYS: [1]=reservation key
-- ARGV: [1]=usage prefix ("ls:usage:")
local data = redis.call('HMGET', KEYS[1], 'tenant_id', 'month_key', 'amount')
local tenant_id = data[1]
local month_key = data[2]
local amount = tonumber(data[3])
if amount ~= nil and tenant_id and month_key then
  local usage_key = ARGV[1] .. tenant_id .. ':' .. month_key
  local used = tonumber(redis.call('INCRBY', usage_key, -amount) or '0')
  if used < 0 then
    redis.call('SET', usage_key, 0)
  end
  redis.call('EXPIRE', usage_key, 3456000)
end
redis.call('DEL', KEYS[1])
return 1
"""

_CAS_USAGE_SCRIPT = """
-- KEYS: [1]=usage key
-- ARGV: [1]=expected current value [2]=new value [3]=ttl_sec
-- Compare-and-set so a reconciliation repair never clobbers a concurrent
-- reserve/settle update.
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
if current ~= tonumber(ARGV[1]) then
  return 0
end
redis.call('SET', KEYS[1], ARGV[2], 'EX', tonumber(ARGV[3]))
return 1
"""



def month_key(dt: datetime) -> str:
    """UTC ``YYYYMM`` key for the monthly token counter."""
    return dt.astimezone(timezone.utc).strftime("%Y%m")


def month_bounds(dt: datetime) -> tuple[datetime, datetime]:
    """UTC [start, end) of the month containing ``dt``."""
    dt = dt.astimezone(timezone.utc)
    start = dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return start, end


def usage_key(tenant_id: str, month: str) -> str:
    return f"{USAGE_PREFIX}{tenant_id}:{month}"


# ------------------------------------------------------------------ backend
class RedisQuota:
    """Atomic quota/rate-limit/reservation store on top of Redis."""

    def __init__(
        self,
        client: object,
        *,
        reservation_ttl_ms: int = DEFAULT_RESERVATION_TTL_MS,
        settled_ttl_sec: int = DEFAULT_SETTLED_TTL_SEC,
    ) -> None:
        self._redis = client
        self._reservation_ttl_ms = reservation_ttl_ms
        self._settled_ttl_sec = settled_ttl_sec

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())  # type: ignore[attr-defined]
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc

    # ----------------------------------------------------------------- reserve
    async def reserve(
        self,
        *,
        tenant_id: str,
        request_id: str,
        monthly_limit: int | None,
        rpm_limit: int | None,
        tpm_limit: int | None,
        reserve_tokens: int,
        db_usage_loader: Callable[[str, str, str], Awaitable[int]] | None = None,
        now: datetime | None = None,
    ) -> int:
        """Atomically check limits and reserve ``reserve_tokens``.

        Raises :class:`QuotaRejection` when a limit would be exceeded and
        :class:`QuotaBackendUnavailable` when Redis is unreachable.
        """
        now = now or datetime.now(timezone.utc)
        now_ms = int(now.timestamp() * 1000)
        month = month_key(now)
        u_key = usage_key(tenant_id, month)
        r_key = f"{RPM_PREFIX}{tenant_id}"
        t_key = f"{TPM_PREFIX}{tenant_id}"
        resv_key = f"{RESV_PREFIX}{request_id}"
        monthly = int(monthly_limit or 0)

        try:
            if monthly > 0:
                exists = await self._redis.exists(u_key)  # type: ignore[attr-defined]
                if not exists:
                    start, end = month_bounds(now)
                    stored = (
                        await db_usage_loader(
                            tenant_id, start.isoformat(), end.isoformat()
                        )
                        if db_usage_loader is not None
                        else 0
                    )
                    # Reservations that are still in flight were not yet written
                    # to usage_records; carry them over when rebuilding so they
                    # are not lost by the rebuild.
                    outstanding = await self._outstanding_amount(tenant_id, month)
                    await self._redis.set(  # type: ignore[attr-defined]
                        u_key,
                        int(stored) + outstanding,
                        nx=True,
                        ex=MONTH_COUNTER_TTL_SEC,
                    )

            result = await self._redis.eval(  # type: ignore[attr-defined]
                _RESERVE_SCRIPT,
                4,
                u_key,
                r_key,
                t_key,
                resv_key,
                request_id,
                tenant_id,
                month,
                now_ms,
                int(rpm_limit or 0),
                int(tpm_limit or 0),
                int(reserve_tokens),
                int(self._reservation_ttl_ms),
                monthly,
            )
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc

        status = int(result[0])
        if status == 1:
            raise QuotaRejection(
                429,
                "rate_limit_exceeded",
                "rate limit exceeded: too many requests per minute",
            )
        if status == 2:
            raise QuotaRejection(
                429,
                "rate_limit_exceeded",
                "rate limit exceeded: token rate limit exceeded",
            )
        if status == 3:
            raise QuotaRejection(
                429,
                "quota_exceeded",
                "monthly token quota exceeded",
            )
        return int(reserve_tokens)

    # ------------------------------------------------------------------ settle
    async def settle(self, request_id: str, actual_tokens: int) -> int:
        """Settle a reservation against actual usage; returns the delta.

        Idempotent: settling the same ``request_id`` twice is a no-op and
        returns 0.  A missing reservation (TTL expired) is marked settled
        without adjusting the monthly counter.
        """
        try:
            result = await self._redis.eval(  # type: ignore[attr-defined]
                _SETTLE_SCRIPT,
                2,
                f"{RESV_PREFIX}{request_id}",
                f"{SETTLED_PREFIX}{request_id}",
                USAGE_PREFIX,
                int(actual_tokens),
                int(self._settled_ttl_sec),
            )
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return int(result[2])

    async def release_orphan_reservations(self) -> int:
        """Refund every outstanding reservation (call once at startup)."""
        released = 0
        try:
            async for key in self._redis.scan_iter(  # type: ignore[attr-defined]
                match=f"{RESV_PREFIX}*", count=100
            ):
                await self._redis.eval(_RELEASE_SCRIPT, 1, key, USAGE_PREFIX)  # type: ignore[attr-defined]
                released += 1
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return released

    async def get_monthly_usage(self, tenant_id: str, now: datetime | None = None) -> int:
        now = now or datetime.now(timezone.utc)
        try:
            value = await self._redis.get(usage_key(tenant_id, month_key(now)))  # type: ignore[attr-defined]
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return int(value or 0)

    async def _outstanding_amount(self, tenant_id: str, month: str) -> int:
        """Sum of in-flight reservation amounts for one tenant/month."""
        total = 0
        try:
            async for key in self._redis.scan_iter(  # type: ignore[attr-defined]
                match=f"{RESV_PREFIX}*", count=100
            ):
                data = await self._redis.hmget(  # type: ignore[attr-defined]
                    key, "tenant_id", "month_key", "amount"
                )
                if data[0] == tenant_id and data[1] == month and data[2] is not None:
                    total += int(data[2])
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return total

    async def outstanding_reservations(self) -> dict[tuple[str, str], int]:
        """Aggregate in-flight reservations: ``{(tenant_id, month): tokens}``."""
        totals: dict[tuple[str, str], int] = {}
        try:
            async for key in self._redis.scan_iter(  # type: ignore[attr-defined]
                match=f"{RESV_PREFIX}*", count=100
            ):
                data = await self._redis.hmget(  # type: ignore[attr-defined]
                    key, "tenant_id", "month_key", "amount"
                )
                if data[0] and data[1] and data[2] is not None:
                    pair = (str(data[0]), str(data[1]))
                    totals[pair] = totals.get(pair, 0) + int(data[2])
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return totals

    async def snapshot_monthly_usage(self, month: str) -> dict[str, int]:
        """Return every Redis monthly counter for ``month``: ``{tenant_id: tokens}``."""
        values: dict[str, int] = {}
        suffix = f":{month}"
        try:
            async for key in self._redis.scan_iter(  # type: ignore[attr-defined]
                match=f"{USAGE_PREFIX}*{suffix}", count=100
            ):
                key = str(key)
                if not key.endswith(suffix):
                    continue
                raw = await self._redis.get(key)  # type: ignore[attr-defined]
                tenant = key[len(USAGE_PREFIX): -len(suffix)]
                values[tenant] = int(raw or 0)
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return values

    async def cas_monthly_usage(
        self,
        tenant_id: str,
        *,
        expected: int,
        value: int,
        now: datetime | None = None,
    ) -> bool:
        """Set the monthly counter only if it still equals ``expected``.

        Returns ``True`` when repaired, ``False`` when a concurrent update
        changed the counter first (caller should re-read and retry).
        """
        now = now or datetime.now(timezone.utc)
        try:
            result = await self._redis.eval(  # type: ignore[attr-defined]
                _CAS_USAGE_SCRIPT,
                1,
                usage_key(tenant_id, month_key(now)),
                int(expected),
                int(value),
                MONTH_COUNTER_TTL_SEC,
            )
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return bool(int(result))


# ------------------------------------------------------------- idempotency
@dataclass
class IdempotencyOutcome:
    """Result of ``IdempotencyStore.begin``."""

    state: str  # "started" | "in_progress" | "done"
    response: dict | None = None


class IdempotencyStore:
    """``client_request_id`` idempotency records in Redis.

    A record transitions ``in_progress`` -> ``done`` (with the cached response)
    or is deleted on failure.  Concurrent duplicates observe ``in_progress`` and
    answer 409.
    """

    def __init__(self, client: object, *, ttl_sec: int = DEFAULT_IDEM_TTL_SEC) -> None:
        self._redis = client
        self._ttl_sec = ttl_sec

    @staticmethod
    def _key(tenant_id: str, client_request_id: str) -> str:
        return f"{IDEM_PREFIX}{tenant_id}:{client_request_id}"

    async def begin(self, tenant_id: str, client_request_id: str) -> IdempotencyOutcome:
        key = self._key(tenant_id, client_request_id)
        try:
            for _ in range(3):
                raw = await self._redis.get(key)  # type: ignore[attr-defined]
                if raw is not None:
                    data = json.loads(raw)
                    if data.get("state") == "done":
                        return IdempotencyOutcome("done", data)
                    return IdempotencyOutcome("in_progress")
                created = await self._redis.set(  # type: ignore[attr-defined]
                    key,
                    json.dumps({"state": "in_progress"}),
                    nx=True,
                    ex=self._ttl_sec,
                )
                if created:
                    return IdempotencyOutcome("started")
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
        return IdempotencyOutcome("in_progress")

    async def finish(
        self,
        tenant_id: str,
        client_request_id: str,
        *,
        status_code: int,
        media_type: str,
        body: str,
    ) -> None:
        key = self._key(tenant_id, client_request_id)
        record = {
            "state": "done",
            "status_code": status_code,
            "media_type": media_type,
            "body": body,
        }
        try:
            await self._redis.set(  # type: ignore[attr-defined]
                key, json.dumps(record), ex=self._ttl_sec
            )
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc

    async def abort(self, tenant_id: str, client_request_id: str) -> None:
        try:
            await self._redis.delete(self._key(tenant_id, client_request_id))  # type: ignore[attr-defined]
        except (RedisError, OSError) as exc:
            raise QuotaBackendUnavailable(str(exc)) from exc
