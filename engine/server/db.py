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
DATASET_COLUMNS = (
    "id, tenant_id, name, format, sample_count, sha256, size_bytes, storage_path, "
    "created_at"
)
TRAINING_JOB_COLUMNS = (
    "id, tenant_id, base_model, adapter_name, dataset_id, adapter_id, status, "
    "hyperparams, config, metrics, progress, error, attempts, cancel_requested, "
    "heartbeat_at, result_adapter_id, client_token, created_at, started_at, "
    "finished_at, updated_at"
)
EVAL_RUN_COLUMNS = "id, tenant_id, adapter_id, dataset_path, metrics, passed, created_at"


def _qualified(columns: str, alias: str) -> str:
    return ", ".join(f"{alias}.{name.strip()}" for name in columns.split(","))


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

    async def list_api_keys(
        self, tenant_id: uuid.UUID | None = None
    ) -> list[dict[str, Any]]:
        """List key metadata (never hashes or plaintext), newest first."""
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {API_KEY_COLUMNS} FROM api_keys "
                "WHERE (%s::uuid IS NULL OR tenant_id = %s::uuid) "
                "ORDER BY created_at DESC, id DESC",
                (tenant_id, tenant_id),
            )
            return list(await cur.fetchall())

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

    async def usage_totals_by_tenant(self, start: str, end: str) -> dict[str, int]:
        """Sum ``total_tokens`` per tenant in [start, end) for quota reconciliation."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT tenant_id::text AS tenant_id, "
                "COALESCE(SUM(total_tokens), 0)::bigint AS total "
                "FROM usage_records "
                "WHERE created_at >= %s::timestamptz AND created_at < %s::timestamptz "
                "GROUP BY tenant_id",
                (start, end),
            )
            rows = list(await cur.fetchall())
        return {str(row["tenant_id"]): int(row["total"]) for row in rows}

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

    # ----------------------------------------------------------------- datasets
    async def create_dataset(
        self,
        *,
        tenant_id: uuid.UUID,
        name: str,
        fmt: str,
        sample_count: int,
        sha256: str,
        size_bytes: int,
        storage_path: str,
    ) -> dict[str, Any] | None:
        """Insert a dataset; returns None when the tenant does not exist."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 AS ok FROM tenants WHERE id = %s", (tenant_id,)
            )
            if await cur.fetchone() is None:
                return None
            try:
                cur = await conn.execute(
                    "INSERT INTO datasets (id, tenant_id, name, format, sample_count, "
                    "sha256, size_bytes, storage_path) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    f"RETURNING {DATASET_COLUMNS}",
                    (
                        uuid.uuid4(),
                        tenant_id,
                        name,
                        fmt,
                        int(sample_count),
                        sha256,
                        int(size_bytes),
                        storage_path,
                    ),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise ConflictError(f"dataset name already exists: {name}") from exc
            return await cur.fetchone()

    async def list_datasets(self, tenant_id: uuid.UUID) -> list[dict[str, Any]]:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {DATASET_COLUMNS} FROM datasets WHERE tenant_id = %s "
                "ORDER BY created_at DESC, name ASC",
                (tenant_id,),
            )
            return list(await cur.fetchall())

    async def get_dataset(
        self, tenant_id: uuid.UUID, dataset_id: uuid.UUID
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {DATASET_COLUMNS} FROM datasets "
                "WHERE tenant_id = %s AND id = %s",
                (tenant_id, dataset_id),
            )
            return await cur.fetchone()

    # ------------------------------------------------------------ training jobs
    async def _find_job_by_token(
        self,
        conn: psycopg.AsyncConnection,
        tenant_id: uuid.UUID,
        client_token: str,
    ) -> dict[str, Any] | None:
        cur = await conn.execute(
            f"SELECT {TRAINING_JOB_COLUMNS} FROM training_jobs "
            "WHERE tenant_id = %s AND client_token = %s",
            (tenant_id, client_token),
        )
        return await cur.fetchone()

    async def create_training_job(
        self,
        *,
        tenant_id: uuid.UUID,
        dataset_id: uuid.UUID,
        base_model: str,
        adapter_name: str,
        hyperparams: dict[str, Any],
        client_token: str | None = None,
    ) -> tuple[dict[str, Any], bool] | None:
        """Create a QUEUED job; returns ``(row, created)``.

        ``client_token`` makes the submission idempotent per tenant: an existing
        job with the same token is returned with ``created=False``. Returns None
        when the tenant does not exist.
        """
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 AS ok FROM tenants WHERE id = %s", (tenant_id,)
            )
            if await cur.fetchone() is None:
                return None
            if client_token is not None:
                existing = await self._find_job_by_token(
                    conn, tenant_id, client_token
                )
                if existing is not None:
                    return existing, False
            try:
                cur = await conn.execute(
                    "INSERT INTO training_jobs (id, tenant_id, dataset_id, "
                    "base_model, adapter_name, hyperparams, config, client_token) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
                    f"RETURNING {TRAINING_JOB_COLUMNS}",
                    (
                        uuid.uuid4(),
                        tenant_id,
                        dataset_id,
                        base_model,
                        adapter_name,
                        Jsonb(hyperparams),
                        Jsonb(hyperparams),
                        client_token,
                    ),
                )
                row = await cur.fetchone()
                assert row is not None
                return row, True
            except psycopg.errors.UniqueViolation as exc:
                if client_token is None:
                    raise ConflictError("could not create training job") from exc
                existing = await self._find_job_by_token(
                    conn, tenant_id, client_token
                )
                if existing is None:
                    raise
                return existing, False

    async def get_training_job(
        self,
        tenant_id: uuid.UUID | None,
        job_id: uuid.UUID,
    ) -> dict[str, Any] | None:
        """Fetch one job (tenant-scoped unless ``tenant_id`` is None for admin)."""
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {TRAINING_JOB_COLUMNS} FROM training_jobs "
                "WHERE id = %s AND (%s::uuid IS NULL OR tenant_id = %s::uuid)",
                (job_id, tenant_id, tenant_id),
            )
            return await cur.fetchone()

    async def list_training_jobs(
        self,
        tenant_id: uuid.UUID | None,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """List jobs newest first, with ``tenant_name`` for the admin view."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT j.*, t.name AS tenant_name FROM training_jobs j "
                "JOIN tenants t ON t.id = j.tenant_id "
                "WHERE (%s::uuid IS NULL OR j.tenant_id = %s::uuid) "
                "AND (%s::text IS NULL OR j.status = %s::text) "
                "ORDER BY j.created_at DESC, j.id DESC LIMIT %s",
                (tenant_id, tenant_id, status, status, limit),
            )
            return list(await cur.fetchall())

    async def request_cancel_training_job(
        self,
        tenant_id: uuid.UUID,
        job_id: uuid.UUID,
    ) -> tuple[dict[str, Any] | None, str]:
        """Request cancellation.

        Returns ``(job_row, outcome)`` where outcome is one of ``not_found``,
        ``terminal``, ``cancelled`` (QUEUED jobs are cancelled immediately) or
        ``cancel_requested`` (RUNNING jobs are stopped by their worker).
        """
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT id, status FROM training_jobs "
                "WHERE tenant_id = %s AND id = %s FOR UPDATE",
                (tenant_id, job_id),
            )
            current = await cur.fetchone()
            if current is None:
                return None, "not_found"
            if current["status"] in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                cur = await conn.execute(
                    f"SELECT {TRAINING_JOB_COLUMNS} FROM training_jobs WHERE id = %s",
                    (job_id,),
                )
                return await cur.fetchone(), "terminal"
            if current["status"] == "QUEUED":
                cur = await conn.execute(
                    "UPDATE training_jobs SET status = 'CANCELLED', "
                    "cancel_requested = true, error = 'cancelled', "
                    "finished_at = now(), updated_at = now() "
                    f"WHERE id = %s RETURNING {TRAINING_JOB_COLUMNS}",
                    (job_id,),
                )
                return await cur.fetchone(), "cancelled"
            cur = await conn.execute(
                "UPDATE training_jobs SET cancel_requested = true, "
                "updated_at = now() "
                f"WHERE id = %s RETURNING {TRAINING_JOB_COLUMNS}",
                (job_id,),
            )
            return await cur.fetchone(), "cancel_requested"

    # -------------------------------------------------------------- evaluation
    async def add_eval_run(
        self,
        *,
        tenant_id: uuid.UUID,
        adapter_id: uuid.UUID,
        dataset_path: str,
        metrics: dict[str, Any],
        passed: bool,
    ) -> dict[str, Any]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "INSERT INTO eval_runs (id, tenant_id, adapter_id, dataset_path, "
                "metrics, passed) VALUES (%s, %s, %s, %s, %s, %s) "
                f"RETURNING {EVAL_RUN_COLUMNS}",
                (
                    uuid.uuid4(),
                    tenant_id,
                    adapter_id,
                    dataset_path,
                    Jsonb(metrics or {}),
                    bool(passed),
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return row

    async def get_latest_eval_run(
        self, tenant_id: uuid.UUID, adapter_id: uuid.UUID
    ) -> dict[str, Any] | None:
        async with self.connection() as conn:
            cur = await conn.execute(
                f"SELECT {EVAL_RUN_COLUMNS} FROM eval_runs "
                "WHERE tenant_id = %s AND adapter_id = %s "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (tenant_id, adapter_id),
            )
            return await cur.fetchone()

    # --------------------------------------------------------------- training worker
    async def recover_stale_training_jobs(
        self, *, lease_seconds: float, max_attempts: int
    ) -> list[dict[str, Any]]:
        """Requeue or fail RUNNING jobs whose worker heartbeat is stale.

        Returns the affected rows (new statuses). Jobs that already requested
        cancellation become CANCELLED; jobs at ``max_attempts`` become FAILED;
        the rest go back to QUEUED for another attempt.
        """
        async with self.connection() as conn:
            cur = await conn.execute(
                "UPDATE training_jobs SET "
                "status = CASE WHEN cancel_requested THEN 'CANCELLED' "
                "WHEN attempts >= %s THEN 'FAILED' ELSE 'QUEUED' END, "
                "error = CASE WHEN cancel_requested THEN 'cancelled' "
                "WHEN attempts >= %s THEN 'lease expired after max attempts' "
                "ELSE error END, "
                "finished_at = CASE WHEN cancel_requested OR attempts >= %s "
                "THEN now() ELSE NULL END, "
                "heartbeat_at = NULL, updated_at = now() "
                "WHERE status = 'RUNNING' AND heartbeat_at IS NOT NULL "
                "AND heartbeat_at < now() - make_interval(secs => %s) "
                f"RETURNING {TRAINING_JOB_COLUMNS}",
                (max_attempts, max_attempts, max_attempts, lease_seconds),
            )
            return list(await cur.fetchall())

    async def claim_training_job(
        self, *, lease_seconds: float, max_attempts: int
    ) -> dict[str, Any] | None:
        """Recover stale jobs and atomically claim the oldest QUEUED one."""
        await self.recover_stale_training_jobs(
            lease_seconds=lease_seconds, max_attempts=max_attempts
        )
        returning = _qualified(TRAINING_JOB_COLUMNS, "j")
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "WITH next AS ("
                " SELECT id FROM training_jobs WHERE status = 'QUEUED' "
                " ORDER BY created_at ASC, id ASC LIMIT 1 FOR UPDATE SKIP LOCKED"
                ") "
                "UPDATE training_jobs j SET status = 'RUNNING', "
                "started_at = COALESCE(j.started_at, now()), heartbeat_at = now(), "
                "attempts = j.attempts + 1, error = NULL, updated_at = now() "
                "FROM next WHERE j.id = next.id "
                f"RETURNING {returning}",
            )
            return await cur.fetchone()

    async def heartbeat_training_job(
        self, job_id: uuid.UUID, expected_attempts: int
    ) -> bool:
        async with self.connection() as conn:
            cur = await conn.execute(
                "UPDATE training_jobs SET heartbeat_at = now(), updated_at = now() "
                "WHERE id = %s AND status = 'RUNNING' AND attempts = %s "
                "RETURNING id",
                (job_id, expected_attempts),
            )
            return await cur.fetchone() is not None

    async def is_training_cancel_requested(
        self, job_id: uuid.UUID, expected_attempts: int
    ) -> bool:
        """True when the job asked for cancellation or is no longer ours."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT cancel_requested FROM training_jobs "
                "WHERE id = %s AND status = 'RUNNING' AND attempts = %s",
                (job_id, expected_attempts),
            )
            row = await cur.fetchone()
            if row is None:
                return True
            return bool(row["cancel_requested"])

    async def update_training_progress(
        self, job_id: uuid.UUID, progress: float, expected_attempts: int
    ) -> None:
        clamped = min(1.0, max(0.0, float(progress)))
        async with self.connection() as conn:
            await conn.execute(
                "UPDATE training_jobs SET progress = %s, heartbeat_at = now(), "
                "updated_at = now() "
                "WHERE id = %s AND status = 'RUNNING' AND attempts = %s",
                (clamped, job_id, expected_attempts),
            )

    async def finish_training_job(
        self,
        job_id: uuid.UUID,
        *,
        status: str,
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
        result_adapter_id: uuid.UUID | None = None,
        expected_attempts: int | None = None,
    ) -> dict[str, Any] | None:
        """Finalize a RUNNING job (attempt-guarded CAS).

        Returns None when the job is no longer RUNNING for this attempt (for
        example it was reclaimed by another worker).
        """
        if status not in {"SUCCEEDED", "FAILED", "CANCELLED"}:
            raise ValueError(f"invalid final job status: {status!r}")
        async with self.connection() as conn:
            cur = await conn.execute(
                "UPDATE training_jobs SET status = %s, error = %s, "
                "metrics = COALESCE(%s, metrics), "
                "adapter_id = COALESCE(%s, adapter_id), result_adapter_id = %s, "
                "progress = CASE WHEN %s = 'SUCCEEDED' THEN 1.0 ELSE progress END, "
                "finished_at = now(), updated_at = now() "
                "WHERE id = %s AND status = 'RUNNING' "
                "AND (%s::int IS NULL OR attempts = %s::int) "
                f"RETURNING {TRAINING_JOB_COLUMNS}",
                (
                    status,
                    error,
                    Jsonb(metrics) if metrics is not None else None,
                    result_adapter_id,
                    result_adapter_id,
                    status,
                    job_id,
                    expected_attempts,
                    expected_attempts,
                ),
            )
            return await cur.fetchone()

    async def fail_training_attempt(
        self,
        job_id: uuid.UUID,
        *,
        error: str,
        max_attempts: int,
        expected_attempts: int,
    ) -> dict[str, Any] | None:
        """Record a failed attempt: requeue while attempts remain, else FAILED."""
        async with self.connection() as conn, conn.transaction():
            cur = await conn.execute(
                "SELECT id, attempts, cancel_requested, tenant_id FROM training_jobs "
                "WHERE id = %s AND status = 'RUNNING' FOR UPDATE",
                (job_id,),
            )
            current = await cur.fetchone()
            if current is None or current["attempts"] != expected_attempts:
                return None
            if current["cancel_requested"]:
                new_status, finished, new_error = "CANCELLED", True, "cancelled"
            elif expected_attempts >= max_attempts:
                new_status, finished, new_error = "FAILED", True, error
            else:
                new_status, finished, new_error = "QUEUED", False, error
            cur = await conn.execute(
                "UPDATE training_jobs SET status = %s, error = %s, "
                "finished_at = CASE WHEN %s::boolean THEN now() ELSE NULL END, "
                "heartbeat_at = NULL, "
                "progress = CASE WHEN %s = 'QUEUED' THEN 0.0 ELSE progress END, "
                "updated_at = now() WHERE id = %s "
                f"RETURNING {TRAINING_JOB_COLUMNS}",
                (new_status, new_error, finished, new_status, job_id),
            )
            return await cur.fetchone()

    async def count_training_jobs_by_status(self) -> dict[str, int]:
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT status, COUNT(*)::bigint AS count FROM training_jobs "
                "GROUP BY status"
            )
            return {row["status"]: int(row["count"]) for row in await cur.fetchall()}

    async def training_heartbeat_lag_seconds(self) -> float | None:
        """Seconds since the most recent heartbeat of any RUNNING job."""
        async with self.connection() as conn:
            cur = await conn.execute(
                "SELECT EXTRACT(EPOCH FROM (now() - MAX(heartbeat_at)))"
                "::double precision AS lag FROM training_jobs "
                "WHERE status = 'RUNNING'"
            )
            row = await cur.fetchone()
            if row is None or row["lag"] is None:
                return None
            return float(row["lag"])
