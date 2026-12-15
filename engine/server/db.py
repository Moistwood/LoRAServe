"""Postgres access layer for the LoraServe platform API.

All tenant-scoped queries take a ``tenant_id`` predicate so that one tenant can
never read or mutate another tenant's rows.  Timestamps are returned as
``datetime`` / UUIDs as ``uuid.UUID``; FastAPI serialises them in responses.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from engine.server.errors import ConflictError

TENANT_COLUMNS = "id, name, status, created_at"
QUOTA_COLUMNS = "tenant_id, monthly_token_limit, rpm_limit, tpm_limit, created_at, updated_at"
API_KEY_COLUMNS = "id, tenant_id, key_prefix, scopes, status, created_at"
ADAPTER_COLUMNS = (
    "id, tenant_id, name, base_model, version, rank, artifact_path, status, "
    "created_at, updated_at"
)
AUDIT_COLUMNS = (
    "id, tenant_id, actor_key_id, action, target_type, target_id, metadata, created_at"
)


class Database:
    """Async Postgres helper; owns a psycopg connection pool."""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: AsyncConnectionPool | None = None

    async def connect(self, timeout: float = 15.0) -> None:
        if self._pool is not None:
            return
        pool = AsyncConnectionPool(
            self._dsn,
            open=False,
            min_size=self._min_size,
            max_size=self._max_size,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        await pool.open(wait=True, timeout=timeout)
        self._pool = pool

    async def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            await pool.close()

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[psycopg.AsyncConnection]:
        if self._pool is None:
            await self.connect()
        assert self._pool is not None
        async with self._pool.connection() as conn:
            yield conn

    async def ping(self) -> bool:
        async with self.connection() as conn:
            cur = await conn.execute("SELECT 1 AS ok")
            row = await cur.fetchone()
            return bool(row and row.get("ok") == 1)

    # ----------------------------------------------------------------- tenants
    async def create_tenant(
        self,
        *,
        name: str,
        monthly_token_limit: int,
        rpm_limit: int,
        tpm_limit: int,
    ) -> dict[str, Any]:
        tenant_id = uuid.uuid4()
        async with self.connection() as conn:
            try:
                async with conn.transaction():
                    await conn.execute(
                        "INSERT INTO tenants (id, name) VALUES (%s, %s)",
                        (tenant_id, name),
                    )
                    await conn.execute(
                        "INSERT INTO tenant_quotas "
                        "(tenant_id, monthly_token_limit, rpm_limit, tpm_limit) "
                        "VALUES (%s, %s, %s, %s)",
                        (tenant_id, monthly_token_limit, rpm_limit, tpm_limit),
                    )
            except psycopg.errors.UniqueViolation as exc:
                raise ConflictError(f"tenant name already exists: {name}") from exc
        created = await self.get_tenant(tenant_id)
        assert created is not None
        return created

    async def list_tenants(self, *, limit: int = 100) -> list[dict[str, Any]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {TENANT_COLUMNS} FROM tenants "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                (limit,),
            )
            tenants = list(await cur.fetchall())
            result: list[dict[str, Any]] = []
            for tenant in tenants:
                cur = await conn.execute(
                    f"SELECT {QUOTA_COLUMNS} FROM tenant_quotas WHERE tenant_id = %s",
                    (tenant["id"],),
                )
                result.append({**tenant, "quota": await cur.fetchone()})
            return result

    async def get_tenant(self, tenant_id: uuid.UUID) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {TENANT_COLUMNS} FROM tenants WHERE id = %s", (tenant_id,)
            )
            row = await cur.fetchone()
            if row is None:
                return None
            cur = await conn.execute(
                f"SELECT {QUOTA_COLUMNS} FROM tenant_quotas WHERE tenant_id = %s",
                (tenant_id,),
            )
            quota = await cur.fetchone()
            return {**row, "quota": quota}

    async def set_tenant_status(
        self, tenant_id: uuid.UUID, status: str
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "UPDATE tenants SET status = %s WHERE id = %s RETURNING id",
                (status, tenant_id),
            )
            if await cur.fetchone() is None:
                return None
        return await self.get_tenant(tenant_id)

    # ------------------------------------------------------------------ quotas
    async def set_quotas(
        self,
        tenant_id: uuid.UUID,
        *,
        monthly_token_limit: int | None = None,
        rpm_limit: int | None = None,
        tpm_limit: int | None = None,
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "UPDATE tenant_quotas SET "
                "monthly_token_limit = COALESCE(%s, monthly_token_limit), "
                "rpm_limit = COALESCE(%s, rpm_limit), "
                "tpm_limit = COALESCE(%s, tpm_limit), "
                "updated_at = now() "
                f"WHERE tenant_id = %s RETURNING {QUOTA_COLUMNS}",
                (monthly_token_limit, rpm_limit, tpm_limit, tenant_id),
            )
            return await cur.fetchone()

    # ----------------------------------------------------------------- api keys
    async def create_api_key(
        self,
        tenant_id: uuid.UUID,
        *,
        key_hash: str,
        key_prefix: str,
        scopes: list[str],
    ) -> dict[str, Any] | None:
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT 1 AS ok FROM tenants WHERE id = %s", (tenant_id,)
            )
            if await cur.fetchone() is None:
                return None
            cur = await conn.execute(
                "INSERT INTO api_keys (id, tenant_id, key_hash, key_prefix, scopes) "
                f"VALUES (%s, %s, %s, %s, %s) RETURNING {API_KEY_COLUMNS}",
                (uuid.uuid4(), tenant_id, key_hash, key_prefix, list(scopes)),
            )
            return await cur.fetchone()

    async def find_api_key_for_auth(self, key_hash: str) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT k.id AS key_id, k.tenant_id, k.key_prefix, k.scopes, "
                "k.status AS key_status, t.status AS tenant_status "
                "FROM api_keys k JOIN tenants t ON t.id = k.tenant_id "
                "WHERE k.key_hash = %s",
                (key_hash,),
            )
            return await cur.fetchone()

    async def touch_api_key(self, key_id: uuid.UUID) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "UPDATE api_keys SET last_used_at = now() "
                "WHERE id = %s AND (last_used_at IS NULL "
                "OR last_used_at < now() - interval '5 seconds')",
                (key_id,),
            )

    async def revoke_api_key(self, key_id: uuid.UUID) -> dict[str, Any] | None:
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "UPDATE api_keys SET status = 'revoked' WHERE id = %s "
                f"RETURNING {API_KEY_COLUMNS}",
                (key_id,),
            )
            row = await cur.fetchone()
            if row is not None:
                return row
            cur = await conn.execute(
                f"SELECT {API_KEY_COLUMNS} FROM api_keys WHERE id = %s", (key_id,)
            )
            return await cur.fetchone()

    # ----------------------------------------------------------------- adapters
    async def create_adapter(
        self,
        *,
        tenant_id: uuid.UUID,
        name: str,
        base_model: str,
        artifact_path: str,
        rank: int,
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 AS ok FROM tenants WHERE id = %s", (tenant_id,)
            )
            if await cur.fetchone() is None:
                return None
            for _ in range(3):
                try:
                    async with conn.transaction():
                        cur = await conn.execute(
                            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version "
                            "FROM adapters WHERE tenant_id = %s AND name = %s",
                            (tenant_id, name),
                        )
                        next_version = (await cur.fetchone())["next_version"]
                        cur = await conn.execute(
                            "INSERT INTO adapters "
                            "(id, tenant_id, name, base_model, version, rank, artifact_path) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
                            f"RETURNING {ADAPTER_COLUMNS}",
                            (
                                uuid.uuid4(),
                                tenant_id,
                                name,
                                base_model,
                                next_version,
                                rank,
                                artifact_path,
                            ),
                        )
                        return await cur.fetchone()
                except psycopg.errors.UniqueViolation:
                    continue
        raise ConflictError(
            f"could not allocate a version for adapter {name!r}; retry"
        )

    async def list_adapters(self, tenant_id: uuid.UUID) -> list[dict[str, Any]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {ADAPTER_COLUMNS} FROM adapters WHERE tenant_id = %s "
                "ORDER BY created_at DESC, version DESC",
                (tenant_id,),
            )
            return list(await cur.fetchall())

    async def list_active_adapters(self) -> list[dict[str, Any]]:
        """All ACTIVE adapters across tenants (used to preload the engine)."""
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {ADAPTER_COLUMNS} FROM adapters WHERE status = 'ACTIVE' "
                "ORDER BY created_at ASC"
            )
            return list(await cur.fetchall())

    async def get_adapter(
        self, tenant_id: uuid.UUID, adapter_id: uuid.UUID
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {ADAPTER_COLUMNS} FROM adapters "
                "WHERE tenant_id = %s AND id = %s",
                (tenant_id, adapter_id),
            )
            return await cur.fetchone()

    async def get_active_adapter(
        self, tenant_id: uuid.UUID, name: str
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {ADAPTER_COLUMNS} FROM adapters "
                "WHERE tenant_id = %s AND name = %s AND status = 'ACTIVE'",
                (tenant_id, name),
            )
            return await cur.fetchone()

    async def set_adapter_status(
        self, tenant_id: uuid.UUID, adapter_id: uuid.UUID, status: str
    ) -> dict[str, Any] | None:
        """Move an adapter to ``status``; activating deactivates siblings in one tx."""
        if status not in {"PENDING_EVAL", "ACTIVE", "INACTIVE", "REJECTED"}:
            raise ValueError(f"invalid adapter status: {status!r}")
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT id, name FROM adapters "
                "WHERE tenant_id = %s AND id = %s FOR UPDATE",
                (tenant_id, adapter_id),
            )
            current = await cur.fetchone()
            if current is None:
                return None
            if status == "ACTIVE":
                await conn.execute(
                    "UPDATE adapters SET status = 'INACTIVE', updated_at = now() "
                    "WHERE tenant_id = %s AND name = %s AND status = 'ACTIVE' "
                    "AND id <> %s",
                    (tenant_id, current["name"], adapter_id),
                )
            cur = await conn.execute(
                f"UPDATE adapters SET status = %s, updated_at = now() "
                f"WHERE id = %s RETURNING {ADAPTER_COLUMNS}",
                (status, adapter_id),
            )
            return await cur.fetchone()

    async def list_eval_runs(
        self, tenant_id: uuid.UUID, adapter_id: uuid.UUID
    ) -> list[dict[str, Any]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT id, tenant_id, adapter_id, dataset_path, metrics, passed, "
                "created_at FROM eval_runs WHERE tenant_id = %s AND adapter_id = %s "
                "ORDER BY created_at DESC LIMIT 100",
                (tenant_id, adapter_id),
            )
            return list(await cur.fetchall())

    # -------------------------------------------------------------------- audit
    async def add_audit_event(
        self,
        *,
        tenant_id: uuid.UUID | None,
        actor_key_id: str | None,
        action: str,
        target_type: str,
        target_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "INSERT INTO audit_events "
                "(id, tenant_id, actor_key_id, action, target_type, target_id, metadata) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    uuid.uuid4(),
                    tenant_id,
                    actor_key_id,
                    action,
                    target_type,
                    target_id,
                    Jsonb(metadata or {}),
                ),
            )

    async def list_audit_events(
        self, tenant_id: uuid.UUID | None = None, *, limit: int = 100
    ) -> list[dict[str, Any]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {AUDIT_COLUMNS} FROM audit_events "
                "WHERE (%s::uuid IS NULL OR tenant_id = %s::uuid) "
                "ORDER BY created_at DESC, id DESC LIMIT %s",
                (tenant_id, tenant_id, limit),
            )
            return list(await cur.fetchall())

    # -------------------------------------------------------------------- usage
    async def add_usage_record(
        self,
        *,
        request_id: str,
        tenant_id: str,
        adapter_id: str | None,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        stream: bool,
        status: str,
        queue_ms: float | None = None,
        prefill_ms: float | None = None,
        decode_ms: float | None = None,
        total_ms: float | None = None,
    ) -> dict[str, Any]:
        """Insert one usage record; duplicate ``request_id`` is a no-op.

        Returns the stored row (the existing one on conflict).
        """
        async with self.connection() as conn:
            cur = await conn.execute(
                "INSERT INTO usage_records "
                "(id, request_id, tenant_id, adapter_id, model, prompt_tokens, "
                "completion_tokens, total_tokens, stream, status, queue_ms, "
                "prefill_ms, decode_ms, total_ms) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (request_id) DO NOTHING RETURNING *",
                (
                    uuid.uuid4(),
                    request_id,
                    tenant_id,
                    adapter_id,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(total_tokens),
                    bool(stream),
                    status,
                    queue_ms,
                    prefill_ms,
                    decode_ms,
                    total_ms,
                ),
            )
            row = await cur.fetchone()
            if row is not None:
                return row
            cur = await conn.execute(
                "SELECT * FROM usage_records WHERE request_id = %s", (request_id,)
            )
            existing = await cur.fetchone()
            assert existing is not None
            return existing

    async def sum_usage_for_month(
        self, tenant_id: str, start: str, end: str
    ) -> int:
        """Sum ``total_tokens`` for one tenant in [start, end)."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT COALESCE(SUM(total_tokens), 0)::bigint AS total "
                "FROM usage_records WHERE tenant_id = %s::uuid "
                "AND created_at >= %s::timestamptz AND created_at < %s::timestamptz",
                (tenant_id, start, end),
            )
            row = await cur.fetchone()
            return int(row["total"]) if row else 0

    async def query_usage(
        self,
        *,
        start: str,
        end: str,
        tenant_id: str | None = None,
        group_by: str = "day",
    ) -> dict[str, Any]:
        """Aggregate usage records in [start, end) with optional grouping."""
        group_columns = {
            "day": "to_char(date_trunc('day', created_at AT TIME ZONE 'UTC'), 'YYYY-MM-DD')",
            "adapter": "COALESCE(adapter_id::text, 'base')",
            "tenant": "tenant_id::text",
        }
        if group_by not in group_columns:
            raise ValueError(f"unsupported group_by: {group_by}")
        group_expr = group_columns[group_by]
        where = (
            "WHERE created_at >= %s::timestamptz AND created_at <= %s::timestamptz "
            "AND (%s::uuid IS NULL OR tenant_id = %s::uuid)"
        )
        params = (start, end, tenant_id, tenant_id)
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT COUNT(*)::bigint AS requests, "
                "COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens, "
                "COALESCE(SUM(total_tokens), 0)::bigint AS total_tokens "
                f"FROM usage_records {where}",
                params,
            )
            totals = await cur.fetchone()
            cur = await conn.execute(
                f"SELECT {group_expr} AS key, COUNT(*)::bigint AS requests, "
                "COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens, "
                "COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens, "
                "COALESCE(SUM(total_tokens), 0)::bigint AS total_tokens "
                f"FROM usage_records {where} GROUP BY 1 ORDER BY 1",
                params,
            )
            groups = list(await cur.fetchall())
        return {
            "requests": int(totals["requests"]),
            "prompt_tokens": int(totals["prompt_tokens"]),
            "completion_tokens": int(totals["completion_tokens"]),
            "total_tokens": int(totals["total_tokens"]),
            "groups": [
                {
                    "key": group["key"],
                    "requests": int(group["requests"]),
                    "prompt_tokens": int(group["prompt_tokens"]),
                    "completion_tokens": int(group["completion_tokens"]),
                    "total_tokens": int(group["total_tokens"]),
                }
                for group in groups
            ],
        }
