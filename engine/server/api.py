"""FastAPI platform API (M4A + M4B).

M4A: auth, tenants/keys/quotas, adapters, non-streaming inference.
M4B: SSE streaming with stop sequences and cancellation, Redis Lua rate
limiting / monthly quota reservation & settlement, usage records and queries,
``client_request_id`` idempotency, Prometheus metrics and Redis-aware readiness.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from starlette.datastructures import MutableHeaders

from engine.cache.adapter_pool import AdapterNotFoundError, AdapterPoolFullError
from engine.cache.block_manager import OutOfMemoryError
from engine.server.auth import AuthContext, require_scope
from engine.server.chat import decode_tokens, encode_prompt
from engine.server.config import ServerSettings
from engine.server.datasets import (
    DATASET_FORMATS,
    DATASET_NAME_RE,
    DatasetValidationError,
    validate_dataset,
    write_dataset_file,
)
from engine.server.db import Database
from engine.server.errors import APIError, install_error_handlers
from engine.server.metrics import MetricsRegistry
from engine.server.quota import (
    IdempotencyStore,
    QuotaBackendUnavailable,
    QuotaRejection,
    RedisQuota,
    month_bounds,
)
from engine.server.schemas import (
    AdapterEvaluateRequest,
    AdapterRegisterRequest,
    ApiKeyCreateRequest,
    ChatCompletionRequest,
    FineTuningJobCreateRequest,
    QuotaUpdateRequest,
    TenantCreateRequest,
    TenantUpdateRequest,
)
from engine.server.security import generate_api_key, hash_api_key
from engine.server.sse import (
    SSE_DONE,
    SSE_HEADERS,
    StopSequenceFilter,
    chat_completion_chunk,
    encode_sse,
)
from engine.server.training_worker import TrainingError, TrainingWorker
from engine.server.worker import (
    EngineWorker,
    GenerationResult,
    SlowClientError,
    build_engine,
)
from engine.types import SamplingParams

_ADMIN_UI_PATH = Path(__file__).with_name("static") / "admin.html"
_CLIENT_UI_PATH = Path(__file__).with_name("static") / "client.html"


logger = logging.getLogger("loraserve.api")

# FastAPI dependencies are resolved once at import time so that route signatures
# contain only ``Depends(<name>)`` instead of nested calls.
_require_admin = require_scope("admin")
_require_control = require_scope("control")
_require_inference = require_scope("inference")

_TRAINING_JOB_STATUSES = ("QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED")


# --------------------------------------------------------------------- helpers
def _create_redis_client(url: str) -> Any:
    from redis.asyncio import Redis

    return Redis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=2.0,
        socket_timeout=5.0,
    )


def _resolve_artifact_path(raw: str, adapters_dir: Path) -> Path:
    """Resolve an adapter artifact path, confining it to ``adapters_dir``."""
    base = adapters_dir.resolve()
    candidate = Path(raw)
    resolved = (
        candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    )
    if resolved == base or base not in resolved.parents:
        raise APIError(
            400,
            f"artifact_path must point inside the adapters directory: {base}",
            code="invalid_artifact_path",
        )
    return resolved


def _earliest_stop_index(text: str, stop_sequences: list[str]) -> int | None:
    earliest: int | None = None
    for stop in stop_sequences:
        index = text.find(stop)
        if index != -1 and (earliest is None or index < earliest):
            earliest = index
    return earliest


def _engine_error_details(
    exc: BaseException,
    *,
    adapter_id: str | None,
    model: str,
    request_id: str,
) -> tuple[int, dict[str, Any]]:
    """Map an engine-side exception to (HTTP status, OpenAI error envelope)."""
    if isinstance(exc, OutOfMemoryError):
        message = str(exc) or "engine is out of KV cache memory; retry later"
        error_type, code, status = "server_error", "out_of_memory", 503
    elif isinstance(exc, AdapterPoolFullError):
        message = str(exc) or "no adapter slot is available right now; retry later"
        error_type, code, status = "server_error", "adapter_pool_busy", 503
    elif isinstance(exc, AdapterNotFoundError):
        message = f"adapter {model!r} is not loaded in the engine"
        error_type, code, status = "server_error", "adapter_not_loaded", 503
    elif isinstance(exc, ValueError):
        if adapter_id is not None:
            message = f"adapter {model!r} is not loaded in the engine"
            error_type, code, status = "server_error", "adapter_not_loaded", 503
        else:
            message = str(exc) or "invalid request"
            error_type, code, status = "invalid_request_error", "invalid_request", 400
    else:
        message = "generation failed"
        error_type, code, status = "server_error", "engine_error", 503
    payload = {
        "message": message,
        "type": error_type,
        "code": code,
        "request_id": request_id,
    }
    return status, payload


def _raise_engine_error(
    exc: BaseException, *, adapter_id: str | None, model: str, request_id: str
) -> None:
    status, payload = _engine_error_details(
        exc, adapter_id=adapter_id, model=model, request_id=request_id
    )
    if status >= 500:
        logger.exception(
            "generation failed request_id=%s model=%s", request_id, model
        )
    raise APIError(
        status,
        payload["message"],
        error_type=payload["type"],
        code=payload["code"],
    ) from exc


def _parse_usage_ts(raw: str | None, *, name: str, default: datetime) -> datetime:
    if raw is None or raw == "":
        return default
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise APIError(
            400,
            f"invalid '{name}' timestamp {raw!r}; expected ISO 8601",
            code="invalid_request",
        ) from exc
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def _safe_idem_abort(
    idem: IdempotencyStore | None, tenant_id: str, client_request_id: str | None
) -> None:
    if idem is None or client_request_id is None:
        return
    try:
        await idem.abort(tenant_id, client_request_id)
    except Exception:
        logger.warning(
            "failed to abort idempotency record client_request_id=%s",
            client_request_id,
            exc_info=True,
        )


class _RequestContextMiddleware:
    """Pure ASGI middleware: request ids, structured access log and metrics.

    Pure ASGI (not ``BaseHTTPMiddleware``) so streaming responses pass chunks
    through untouched and SSE is never buffered.
    """

    def __init__(self, app: Any, metrics: MetricsRegistry) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = ""
        for raw_key, raw_value in scope.get("headers", []):
            if raw_key.decode("latin-1").lower() == "x-request-id":
                incoming = raw_value.decode("latin-1")
                break
        incoming = incoming.strip()
        if (
            incoming
            and len(incoming) <= 64
            and all(33 <= ord(ch) < 127 for ch in incoming)
        ):
            request_id = incoming
        else:
            request_id = uuid.uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        state["tenant_id"] = None
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                MutableHeaders(scope=message)["x-request-id"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration_s = time.perf_counter() - started
            duration_ms = round(duration_s * 1000.0, 2)
            route = scope.get("route")
            route_path = getattr(route, "path", None) or "unmatched"
            self.metrics.observe_http(
                str(scope.get("method", "GET")), route_path, status_code, duration_s
            )
            logger.info(
                json.dumps(
                    {
                        "event": "request",
                        "request_id": request_id,
                        "method": scope.get("method"),
                        "path": scope.get("path"),
                        "status": status_code,
                        "duration_ms": duration_ms,
                        "tenant_id": state.get("tenant_id"),
                    }
                )
            )


# -------------------------------------------------------------------- metrics
def create_app(
    settings: ServerSettings | None = None,
    *,
    database: Database | None = None,
    worker: EngineWorker | None = None,
    redis: Any = None,
    metrics: MetricsRegistry | None = None,
) -> FastAPI:
    """Build the API app. Dependency objects may be injected for tests."""
    settings = settings or ServerSettings()
    registry = metrics or MetricsRegistry()

    async def _preload_active_adapters(app: FastAPI) -> None:
        db: Database | None = app.state.db
        eng_worker: EngineWorker | None = app.state.worker
        list_active = getattr(db, "list_active_adapters", None)
        if list_active is None or eng_worker is None:
            return
        try:
            rows = await list_active()
        except Exception:
            logger.exception("adapter preload skipped: could not list ACTIVE adapters")
            return
        for row in rows:
            adapter_id = str(row["id"])
            path = row["artifact_path"]
            try:
                await eng_worker.call(
                    lambda engine, p=path, aid=adapter_id: engine.load_adapter(
                        p, adapter_id=aid
                    )
                )
            except Exception as exc:  # noqa: BLE001 - one bad adapter must not stop startup
                logger.warning(
                    "adapter preload failed adapter_id=%s path=%s error=%s",
                    adapter_id,
                    path,
                    exc,
                )
            else:
                logger.info("adapter preloaded adapter_id=%s", adapter_id)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db: Database | None = app.state.db
        eng_worker: EngineWorker | None = app.state.worker
        redis_client: Any = app.state.redis
        owns_db = db is None
        owns_worker = eng_worker is None
        owns_redis = redis_client is None
        if owns_db:
            db = Database(settings.database_url)
            await db.connect()
            app.state.db = db
        if owns_redis:
            redis_client = _create_redis_client(settings.redis_url)
            app.state.redis = redis_client
            app.state.quota = RedisQuota(redis_client)
            app.state.idempotency = IdempotencyStore(redis_client)
        if owns_worker:
            eng_worker = EngineWorker(build_engine(settings))
            eng_worker.start()
            app.state.worker = eng_worker
        try:
            # Release reservations left behind by a crashed previous process.
            quota: RedisQuota | None = app.state.quota
            if quota is not None:
                try:
                    released = await quota.release_orphan_reservations()
                    if released:
                        logger.info(
                            "released %d orphan quota reservations", released
                        )
                except Exception:
                    logger.exception(
                        "could not release orphan quota reservations at startup"
                    )
            await _preload_active_adapters(app)
            yield
        finally:
            # Let detached billing/finalization tasks finish before closing pools.
            tasks: set[asyncio.Task] = app.state.background_tasks
            if tasks:
                try:
                    await asyncio.wait(list(tasks), timeout=5.0)
                except Exception:  # pragma: no cover - defensive
                    logger.exception("failed waiting for background tasks")
            if owns_worker and eng_worker is not None:
                eng_worker.stop()
            if owns_redis and redis_client is not None:
                close = getattr(redis_client, "aclose", None) or getattr(
                    redis_client, "close", None
                )
                if close is not None:
                    result = close()
                    if asyncio.iscoroutine(result):
                        await result
            if owns_db and db is not None:
                await db.close()

    app = FastAPI(
        title="LoraServe Platform API",
        version="0.4.0",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.db = database
    app.state.worker = worker
    app.state.metrics = registry
    app.state.started_at = time.time()
    app.state.background_tasks = set()
    app.state.redis = redis
    if redis is not None:
        app.state.quota = RedisQuota(redis)
        app.state.idempotency = IdempotencyStore(redis)
    else:
        app.state.quota = None
        app.state.idempotency = None
    install_error_handlers(app)

    app.add_middleware(_RequestContextMiddleware, metrics=registry)

    # ----------------------------------------------------------------- helpers
    def _db(request: Request) -> Database:
        db: Database | None = request.app.state.db
        if db is None:
            raise APIError(
                503,
                "database is not available",
                error_type="server_error",
                code="service_unavailable",
            )
        return db

    def _worker(request: Request) -> EngineWorker:
        eng_worker: EngineWorker | None = request.app.state.worker
        if eng_worker is None:
            raise APIError(
                503,
                "engine is not available",
                error_type="server_error",
                code="service_unavailable",
            )
        return eng_worker

    def _quota(request: Request) -> RedisQuota:
        quota: RedisQuota | None = getattr(request.app.state, "quota", None)
        if quota is None:
            raise APIError(
                503,
                "quota service is not available",
                error_type="server_error",
                code="service_unavailable",
            )
        return quota

    async def _redis_up(request: Request) -> bool:
        client = getattr(request.app.state, "redis", None)
        if client is None:
            return False
        try:
            return bool(await asyncio.wait_for(client.ping(), timeout=1.0))
        except Exception:  # noqa: BLE001 - probe must not raise
            return False

    async def _audit(
        request: Request,
        *,
        tenant_id: uuid.UUID | None,
        actor: AuthContext | None,
        action: str,
        target_type: str,
        target_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await _db(request).add_audit_event(
            tenant_id=tenant_id,
            actor_key_id=str(actor.key_id) if actor is not None else None,
            action=action,
            target_type=target_type,
            target_id=target_id,
            metadata=metadata,
        )

    async def _adapter_check(
        db: Database, ctx: AuthContext, adapter_id: uuid.UUID
    ) -> dict[str, Any]:
        row = await db.get_adapter(ctx.tenant_id, adapter_id)
        if row is None:
            raise APIError(
                404,
                f"adapter not found: {adapter_id}",
                code="adapter_not_found",
            )
        return row

    async def _record_usage(
        *,
        request: Request,
        quota: RedisQuota | None,
        db: Database | None,
        exec_id: str,
        request_id: str,
        tenant_id: str,
        adapter_id: str | None,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        stream: bool,
        status: str,
        queue_ms: float | None = None,
        prefill_ms: float | None = None,
        decode_ms: float | None = None,
        total_ms: float | None = None,
    ) -> None:
        """Settle the Redis reservation and persist the usage record.

        Billing failures are logged and never break an already-produced
        response: Postgres stays the reconciliation source of truth.
        """
        registry_: MetricsRegistry = request.app.state.metrics
        total_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        if quota is not None:
            try:
                await quota.settle(exec_id, total_tokens)
            except Exception:
                logger.warning(
                    "quota settlement failed request_id=%s exec_id=%s",
                    request_id,
                    exec_id,
                    exc_info=True,
                )
        if db is not None:
            try:
                await db.add_usage_record(
                    request_id=request_id,
                    tenant_id=tenant_id,
                    adapter_id=adapter_id,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    stream=stream,
                    status=status,
                    queue_ms=queue_ms,
                    prefill_ms=prefill_ms,
                    decode_ms=decode_ms,
                    total_ms=total_ms,
                )
            except Exception:
                logger.exception(
                    "failed to persist usage record request_id=%s", request_id
                )
        registry_.observe_inference(
            status=status,
            stream=stream,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    # ------------------------------------------------------- operations health
    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request):
        db: Database | None = request.app.state.db
        eng_worker: EngineWorker | None = request.app.state.worker
        db_ok = False
        try:
            if db is not None:
                db_ok = await asyncio.wait_for(db.ping(), timeout=1.0)
        except Exception:  # noqa: BLE001 - readiness probe must not raise
            db_ok = False
        redis_ok = await _redis_up(request)
        engine_ok = eng_worker is not None and eng_worker.is_running()
        if db_ok and redis_ok and engine_ok:
            return {
                "status": "ready",
                "database": "ok",
                "redis": "ok",
                "engine": "ok",
            }
        detail = (
            f"database={'ok' if db_ok else 'down'}, "
            f"redis={'ok' if redis_ok else 'down'}, "
            f"engine={'ok' if engine_ok else 'down'}"
        )
        raise APIError(
            503,
            f"service is not ready: {detail}",
            error_type="server_error",
            code="not_ready",
        )

    @app.get("/metrics")
    async def metrics_endpoint(request: Request):
        eng_worker: EngineWorker | None = request.app.state.worker
        snapshot = None
        engine_running = False
        if eng_worker is not None:
            engine_running = bool(eng_worker.is_running())
            snapshot_fn = getattr(eng_worker, "snapshot", None)
            if callable(snapshot_fn):
                try:
                    snapshot = await asyncio.wait_for(snapshot_fn(), timeout=1.0)
                except Exception:  # noqa: BLE001 - metrics must stay available
                    snapshot = None
        db: Database | None = request.app.state.db
        db_ok = False
        if db is not None:
            try:
                db_ok = bool(await asyncio.wait_for(db.ping(), timeout=1.0))
            except Exception:  # noqa: BLE001
                db_ok = False
        redis_ok = await _redis_up(request)
        training_counts = None
        training_lag = None
        if db is not None:
            try:
                training_counts = await asyncio.wait_for(
                    db.count_training_jobs_by_status(), timeout=1.0
                )
                training_lag = await asyncio.wait_for(
                    db.training_heartbeat_lag_seconds(), timeout=1.0
                )
            except Exception:  # noqa: BLE001 - metrics must stay available
                training_counts = None
                training_lag = None
        body = registry.render(
            snapshot=snapshot,
            redis_up=redis_ok,
            db_up=db_ok,
            engine_running=engine_running,
            training_counts=training_counts,
            training_heartbeat_lag=training_lag,
        )
        return Response(
            content=body,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    # ---------------------------------------------------- admin: read-only page
    @app.get("/admin/ui", include_in_schema=False)
    async def admin_ui():
        return HTMLResponse(
            _ADMIN_UI_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    # ------------------------------------------------------ demo client page
    @app.get("/client", include_in_schema=False)
    async def client_ui():
        return HTMLResponse(
            _CLIENT_UI_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    # ------------------------------------------------------------ admin: tenants
    @app.post("/admin/tenants", status_code=201)
    async def create_tenant(
        body: TenantCreateRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        tenant = await db.create_tenant(
            name=body.name,
            monthly_token_limit=settings_.default_monthly_token_limit,
            rpm_limit=settings_.default_rpm_limit,
            tpm_limit=settings_.default_tpm_limit,
        )
        await _audit(
            request,
            tenant_id=tenant["id"],
            actor=ctx,
            action="tenant.create",
            target_type="tenant",
            target_id=str(tenant["id"]),
            metadata={"name": body.name},
        )
        return tenant

    @app.get("/admin/tenants")
    async def list_tenants(
        request: Request,
        limit: int = 100,
        ctx: AuthContext = Depends(_require_admin),
    ):
        db = _db(request)
        rows = await db.list_tenants(limit=max(1, min(limit, 500)))
        return {"tenants": rows}

    @app.get("/admin/tenants/{tenant_id}")
    async def get_tenant(
        tenant_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        tenant = await _db(request).get_tenant(tenant_id)
        if tenant is None:
            raise APIError(
                404, f"tenant not found: {tenant_id}", code="tenant_not_found"
            )
        return tenant

    @app.patch("/admin/tenants/{tenant_id}")
    async def update_tenant(
        tenant_id: uuid.UUID,
        body: TenantUpdateRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        db = _db(request)
        tenant = await db.set_tenant_status(tenant_id, body.status)
        if tenant is None:
            raise APIError(
                404, f"tenant not found: {tenant_id}", code="tenant_not_found"
            )
        await _audit(
            request,
            tenant_id=tenant_id,
            actor=ctx,
            action="tenant.status",
            target_type="tenant",
            target_id=str(tenant_id),
            metadata={"status": body.status},
        )
        return tenant

    @app.patch("/admin/tenants/{tenant_id}/quotas")
    async def update_quotas(
        tenant_id: uuid.UUID,
        body: QuotaUpdateRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        db = _db(request)
        quota = await db.set_quotas(
            tenant_id,
            monthly_token_limit=body.monthly_token_limit,
            rpm_limit=body.rpm_limit,
            tpm_limit=body.tpm_limit,
        )
        if quota is None:
            raise APIError(
                404, f"tenant not found: {tenant_id}", code="tenant_not_found"
            )
        await _audit(
            request,
            tenant_id=tenant_id,
            actor=ctx,
            action="tenant.quotas",
            target_type="tenant",
            target_id=str(tenant_id),
            metadata=body.model_dump(exclude_none=True),
        )
        return quota

    # ------------------------------------------------------------- admin: keys
    @app.post("/admin/tenants/{tenant_id}/keys", status_code=201)
    async def create_api_key(
        tenant_id: uuid.UUID,
        body: ApiKeyCreateRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        raw_key, prefix = generate_api_key()
        key_row = await db.create_api_key(
            tenant_id,
            key_hash=hash_api_key(raw_key, settings_.api_key_pepper),
            key_prefix=prefix,
            scopes=body.scopes,
        )
        if key_row is None:
            raise APIError(
                404, f"tenant not found: {tenant_id}", code="tenant_not_found"
            )
        await _audit(
            request,
            tenant_id=tenant_id,
            actor=ctx,
            action="api_key.create",
            target_type="api_key",
            target_id=str(key_row["id"]),
            metadata={"key_prefix": prefix, "scopes": body.scopes},
        )
        # The plaintext key is returned exactly once.
        return {**key_row, "key": raw_key}

    @app.delete("/admin/keys/{key_id}")
    async def revoke_api_key(
        key_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_admin),
    ):
        db = _db(request)
        row = await db.revoke_api_key(key_id)
        if row is None:
            raise APIError(404, f"API key not found: {key_id}", code="key_not_found")
        await _audit(
            request,
            tenant_id=row["tenant_id"],
            actor=ctx,
            action="api_key.revoke",
            target_type="api_key",
            target_id=str(key_id),
            metadata={"key_prefix": row["key_prefix"]},
        )
        return row

    @app.get("/admin/audit")
    async def list_audit(
        request: Request,
        tenant_id: uuid.UUID | None = None,
        limit: int = 100,
        ctx: AuthContext = Depends(_require_admin),
    ):
        events = await _db(request).list_audit_events(
            tenant_id, limit=max(1, min(limit, 500))
        )
        return {"events": events}

    # ----------------------------------------------------------- usage queries
    @app.get("/v1/usage")
    async def get_usage(
        request: Request,
        from_: str | None = Query(default=None, alias="from"),
        to: str | None = None,
        group_by: str = "day",
        ctx: AuthContext = Depends(_require_inference),
    ):
        if group_by not in {"day", "adapter"}:
            raise APIError(
                400,
                "group_by must be one of 'day', 'adapter'",
                code="invalid_request",
            )
        now = datetime.now(timezone.utc)
        start, _ = month_bounds(now)
        start_dt = _parse_usage_ts(from_, name="from", default=start)
        end_dt = _parse_usage_ts(to, name="to", default=now)
        if start_dt > end_dt:
            raise APIError(
                400, "'from' must not be after 'to'", code="invalid_request"
            )
        summary = await _db(request).query_usage(
            start=start_dt.isoformat(),
            end=end_dt.isoformat(),
            tenant_id=str(ctx.tenant_id),
            group_by=group_by,
        )
        return {
            "object": "usage.summary",
            "from": start_dt.isoformat(),
            "to": end_dt.isoformat(),
            "group_by": group_by,
            **summary,
        }

    @app.get("/admin/usage")
    async def admin_usage(
        request: Request,
        from_: str | None = Query(default=None, alias="from"),
        to: str | None = None,
        group_by: str = "day",
        tenant_id: uuid.UUID | None = None,
        ctx: AuthContext = Depends(_require_admin),
    ):
        if group_by not in {"day", "adapter", "tenant"}:
            raise APIError(
                400,
                "group_by must be one of 'day', 'adapter', 'tenant'",
                code="invalid_request",
            )
        now = datetime.now(timezone.utc)
        start, _ = month_bounds(now)
        start_dt = _parse_usage_ts(from_, name="from", default=start)
        end_dt = _parse_usage_ts(to, name="to", default=now)
        if start_dt > end_dt:
            raise APIError(
                400, "'from' must not be after 'to'", code="invalid_request"
            )
        summary = await _db(request).query_usage(
            start=start_dt.isoformat(),
            end=end_dt.isoformat(),
            tenant_id=str(tenant_id) if tenant_id is not None else None,
            group_by=group_by,
        )
        return {
            "object": "usage.summary",
            "from": start_dt.isoformat(),
            "to": end_dt.isoformat(),
            "group_by": group_by,
            "tenant_id": str(tenant_id) if tenant_id is not None else None,
            **summary,
        }

    # -------------------------------------------------------------- adapters
    @app.post("/v1/adapters", status_code=201)
    async def register_adapter(
        body: AdapterRegisterRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        path = _resolve_artifact_path(body.artifact_path, settings_.adapters_dir)
        row = await db.create_adapter(
            tenant_id=ctx.tenant_id,
            name=body.name,
            base_model=body.base_model or settings_.model_name,
            artifact_path=str(path),
            rank=body.rank,
        )
        if row is None:
            raise APIError(404, "tenant not found", code="tenant_not_found")
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="adapter.register",
            target_type="adapter",
            target_id=str(row["id"]),
            metadata={"name": body.name, "version": row["version"]},
        )
        return row

    @app.get("/v1/adapters")
    async def list_adapters(
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        rows = await _db(request).list_adapters(ctx.tenant_id)
        return {"adapters": rows}

    @app.get("/v1/adapters/{adapter_id}")
    async def get_adapter(
        adapter_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        return await _adapter_check(_db(request), ctx, adapter_id)

    @app.get("/v1/adapters/{adapter_id}/evaluations")
    async def list_adapter_evaluations(
        adapter_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        db = _db(request)
        await _adapter_check(db, ctx, adapter_id)
        rows = await db.list_eval_runs(ctx.tenant_id, adapter_id)
        return {"evaluations": rows}

    @app.post("/v1/adapters/{adapter_id}/activate")
    async def activate_adapter(
        adapter_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        db = _db(request)
        await _adapter_check(db, ctx, adapter_id)
        latest = await db.get_latest_eval_run(ctx.tenant_id, adapter_id)
        if latest is None or not latest["passed"]:
            raise APIError(
                409,
                "adapter has not passed evaluation and cannot be activated",
                code="evaluation_not_passed",
            )
        updated = await db.set_adapter_status(ctx.tenant_id, adapter_id, "ACTIVE")
        if updated is None:  # pragma: no cover - deleted between check and update
            raise APIError(
                404, f"adapter not found: {adapter_id}", code="adapter_not_found"
            )
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="adapter.activate",
            target_type="adapter",
            target_id=str(adapter_id),
            metadata={"name": updated["name"], "version": updated["version"]},
        )
        return updated

    @app.post("/v1/adapters/{adapter_id}/deactivate")
    async def deactivate_adapter(
        adapter_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        db = _db(request)
        updated = await db.set_adapter_status(ctx.tenant_id, adapter_id, "INACTIVE")
        if updated is None:
            raise APIError(
                404, f"adapter not found: {adapter_id}", code="adapter_not_found"
            )
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="adapter.deactivate",
            target_type="adapter",
            target_id=str(adapter_id),
            metadata={"name": updated["name"], "version": updated["version"]},
        )
        return updated

    # ----------------------------------------------------- datasets & training
    @app.post("/v1/datasets", status_code=201)
    async def upload_dataset(
        request: Request,
        name: str = Form(...),
        format_: str = Form(..., alias="format"),
        file: UploadFile = File(...),
        ctx: AuthContext = Depends(_require_control),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        if not DATASET_NAME_RE.match(name):
            raise APIError(
                400,
                "dataset name must be 1-64 chars of letters, digits, '.', '_' or "
                "'-' and start with a letter or digit",
                code="invalid_dataset_name",
            )
        if format_ not in DATASET_FORMATS:
            raise APIError(
                400,
                f"format must be one of {', '.join(DATASET_FORMATS)}",
                code="invalid_dataset_format",
            )
        limit = int(settings_.max_dataset_bytes)
        content = await file.read(limit + 1)
        if len(content) > limit:
            raise APIError(
                413,
                f"dataset is larger than the {limit} byte limit",
                code="dataset_too_large",
            )
        try:
            sample_count, sha256 = validate_dataset(content, format_)
        except DatasetValidationError as exc:
            raise APIError(
                400, str(exc), error_type="invalid_request_error", code="invalid_dataset"
            ) from exc
        dataset_id = uuid.uuid4()
        path = write_dataset_file(
            Path(settings_.datasets_dir).resolve(), str(dataset_id), content
        )
        row = await db.create_dataset(
            tenant_id=ctx.tenant_id,
            name=name,
            fmt=format_,
            sample_count=sample_count,
            sha256=sha256,
            size_bytes=len(content),
            storage_path=str(path),
        )
        if row is None:
            raise APIError(404, "tenant not found", code="tenant_not_found")
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="dataset.upload",
            target_type="dataset",
            target_id=str(row["id"]),
            metadata={
                "name": name,
                "format": format_,
                "sample_count": sample_count,
                "size_bytes": len(content),
            },
        )
        return row

    @app.get("/v1/datasets")
    async def list_datasets(
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        rows = await _db(request).list_datasets(ctx.tenant_id)
        return {"datasets": rows}

    @app.post("/v1/fine_tuning/jobs", status_code=201)
    async def create_fine_tuning_job(
        body: FineTuningJobCreateRequest,
        request: Request,
        response: Response,
        ctx: AuthContext = Depends(_require_control),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        dataset = await db.get_dataset(ctx.tenant_id, body.dataset_id)
        if dataset is None:
            raise APIError(
                404,
                f"dataset not found: {body.dataset_id}",
                code="dataset_not_found",
            )
        result = await db.create_training_job(
            tenant_id=ctx.tenant_id,
            dataset_id=body.dataset_id,
            base_model=body.base_model or settings_.model_name,
            adapter_name=body.adapter_name,
            hyperparams=dict(body.hyperparams),
            client_token=body.client_token,
        )
        if result is None:
            raise APIError(404, "tenant not found", code="tenant_not_found")
        row, created = result
        if not created:
            response.status_code = 200
            return row
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="training_job.create",
            target_type="training_job",
            target_id=str(row["id"]),
            metadata={
                "dataset_id": str(body.dataset_id),
                "adapter_name": body.adapter_name,
                "base_model": row["base_model"],
            },
        )
        return row

    @app.get("/v1/fine_tuning/jobs")
    async def list_fine_tuning_jobs(
        request: Request,
        status: str | None = None,
        limit: int = 100,
        ctx: AuthContext = Depends(_require_control),
    ):
        if status is not None and status not in _TRAINING_JOB_STATUSES:
            raise APIError(
                400,
                "status must be one of " + ", ".join(_TRAINING_JOB_STATUSES),
                code="invalid_request",
            )
        rows = await _db(request).list_training_jobs(
            ctx.tenant_id, status=status, limit=max(1, min(limit, 500))
        )
        return {"jobs": rows}

    @app.get("/v1/fine_tuning/jobs/{job_id}")
    async def get_fine_tuning_job(
        job_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        row = await _db(request).get_training_job(ctx.tenant_id, job_id)
        if row is None:
            raise APIError(
                404, f"training job not found: {job_id}", code="training_job_not_found"
            )
        return row

    @app.post("/v1/fine_tuning/jobs/{job_id}/cancel")
    async def cancel_fine_tuning_job(
        job_id: uuid.UUID,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        db = _db(request)
        row, outcome = await db.request_cancel_training_job(ctx.tenant_id, job_id)
        if row is None or outcome == "not_found":
            raise APIError(
                404, f"training job not found: {job_id}", code="training_job_not_found"
            )
        if outcome == "terminal":
            raise APIError(
                409,
                "training job is already in a terminal state",
                code="job_not_cancellable",
            )
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="training_job.cancel",
            target_type="training_job",
            target_id=str(job_id),
            metadata={"outcome": outcome},
        )
        return row

    @app.get("/admin/jobs")
    async def admin_list_jobs(
        request: Request,
        tenant_id: uuid.UUID | None = None,
        status: str | None = None,
        limit: int = 100,
        ctx: AuthContext = Depends(_require_admin),
    ):
        if status is not None and status not in _TRAINING_JOB_STATUSES:
            raise APIError(
                400,
                "status must be one of " + ", ".join(_TRAINING_JOB_STATUSES),
                code="invalid_request",
            )
        rows = await _db(request).list_training_jobs(
            tenant_id, status=status, limit=max(1, min(limit, 500))
        )
        return {"jobs": rows}

    @app.post("/v1/adapters/{adapter_id}/evaluate", status_code=201)
    async def evaluate_adapter_version(
        adapter_id: uuid.UUID,
        body: AdapterEvaluateRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_control),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        adapter = await _adapter_check(db, ctx, adapter_id)
        dataset = await db.get_dataset(ctx.tenant_id, body.dataset_id)
        if dataset is None:
            raise APIError(
                404,
                f"dataset not found: {body.dataset_id}",
                code="dataset_not_found",
            )
        worker = TrainingWorker(db, settings_)
        try:
            eval_run = await worker.evaluate_adapter(adapter, dataset)
        except TrainingError as exc:
            raise APIError(
                500,
                f"evaluation failed: {exc}",
                error_type="server_error",
                code="evaluation_failed",
            ) from exc
        await _audit(
            request,
            tenant_id=ctx.tenant_id,
            actor=ctx,
            action="adapter.evaluate",
            target_type="adapter",
            target_id=str(adapter_id),
            metadata={
                "dataset_id": str(body.dataset_id),
                "score": eval_run["metrics"].get("score"),
                "passed": eval_run["passed"],
            },
        )
        return eval_run

    # -------------------------------------------------------------- inference
    @app.get("/v1/models")
    async def list_models(
        request: Request,
        ctx: AuthContext = Depends(_require_inference),
    ):
        settings_: ServerSettings = request.app.state.settings
        rows = await _db(request).list_adapters(ctx.tenant_id)
        data: list[dict[str, Any]] = [
            {
                "id": settings_.base_model_name,
                "object": "model",
                "created": int(app.state.started_at),
                "owned_by": "loraserve",
            }
        ]
        for row in rows:
            if row["status"] != "ACTIVE":
                continue
            data.append(
                {
                    "id": row["name"],
                    "object": "model",
                    "created": int(row["created_at"].timestamp()),
                    "owned_by": "loraserve",
                    "root": row["base_model"],
                    "version": row["version"],
                }
            )
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
        ctx: AuthContext = Depends(_require_inference),
    ):
        settings_: ServerSettings = request.app.state.settings
        db = _db(request)
        eng_worker = _worker(request)
        quota_backend = _quota(request)
        idem: IdempotencyStore | None = getattr(request.app.state, "idempotency", None)
        request_id = request.state.request_id
        tenant_id = str(ctx.tenant_id)
        stream = bool(body.stream)
        include_usage = bool((body.stream_options or {}).get("include_usage", False))
        stop_sequences: list[str] = list(body.stop or [])
        client_request_id = body.client_request_id
        background_tasks: set[asyncio.Task] = request.app.state.background_tasks

        model = body.model
        if model == settings_.base_model_name:
            adapter_id: str | None = None
        else:
            adapter_row = await db.get_active_adapter(ctx.tenant_id, model)
            if adapter_row is None:
                raise APIError(
                    404,
                    f"model not found: {model}",
                    code="model_not_found",
                )
            adapter_id = str(adapter_row["id"])
            ensure_adapter = getattr(eng_worker, "ensure_adapter", None)
            if ensure_adapter is not None:
                try:
                    await ensure_adapter(adapter_id, str(adapter_row["artifact_path"]))
                except Exception as exc:
                    logger.exception("adapter load failed adapter_id=%s", adapter_id)
                    raise APIError(
                        503,
                        f"adapter {model!r} could not be loaded",
                        error_type="server_error",
                        code="adapter_unavailable",
                    ) from exc

        tokenizer = eng_worker.tokenizer
        if tokenizer is None:
            raise APIError(
                503,
                "engine tokenizer is not available",
                error_type="server_error",
                code="tokenizer_unavailable",
            )
        messages = [message.model_dump() for message in body.messages]
        try:
            prompt_ids = encode_prompt(tokenizer, messages)
        except (ValueError, TypeError) as exc:
            raise APIError(
                400, f"failed to render chat prompt: {exc}", code="invalid_prompt"
            )
        prompt_len = len(prompt_ids)
        max_model_len = settings_.max_model_len
        if prompt_len >= max_model_len:
            raise APIError(
                400,
                f"prompt has {prompt_len} tokens, exceeding the context limit "
                f"({max_model_len}); use a shorter conversation",
                code="context_length_exceeded",
            )
        requested_max = (
            body.max_tokens if body.max_tokens is not None else body.max_completion_tokens
        )
        if requested_max is None:
            requested_max = settings_.default_max_tokens
        effective_max = min(requested_max, max_model_len - prompt_len)
        if effective_max <= 0:
            raise APIError(
                400,
                "no room left for completion tokens",
                code="context_length_exceeded",
            )
        try:
            params = SamplingParams(
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=effective_max,
                seed=body.seed,
            )
        except ValueError as exc:
            raise APIError(
                400, str(exc) or "invalid sampling parameters", code="invalid_request"
            )

        # ------------------------------------------------------- idempotency
        if client_request_id is not None and idem is not None:
            try:
                outcome = await idem.begin(tenant_id, client_request_id)
            except QuotaBackendUnavailable as exc:
                logger.warning(
                    "idempotency backend unavailable request_id=%s", request_id
                )
                raise APIError(
                    503,
                    "quota service is unavailable",
                    error_type="server_error",
                    code="service_unavailable",
                ) from exc
            if outcome.state == "in_progress":
                raise APIError(
                    409,
                    "a request with this client_request_id is already in progress",
                    code="request_in_progress",
                )
            if outcome.state == "done":
                record = outcome.response or {}
                return Response(
                    content=record.get("body", ""),
                    status_code=int(record.get("status_code", 200)),
                    media_type=record.get("media_type", "application/json"),
                    headers={"x-idempotent-replay": "true"},
                )

        # ------------------------------------------------------- quota reserve
        tenant = await db.get_tenant(ctx.tenant_id)
        quota_row = (tenant or {}).get("quota") or {}
        reserve_tokens = prompt_len + effective_max
        exec_id = uuid.uuid4().hex

        async def _db_usage_loader(tid: str, start_iso: str, end_iso: str) -> int:
            return await db.sum_usage_for_month(tid, start_iso, end_iso)

        try:
            await quota_backend.reserve(
                tenant_id=tenant_id,
                request_id=exec_id,
                monthly_limit=quota_row.get("monthly_token_limit"),
                rpm_limit=quota_row.get("rpm_limit"),
                tpm_limit=quota_row.get("tpm_limit"),
                reserve_tokens=reserve_tokens,
                db_usage_loader=_db_usage_loader,
            )
        except QuotaRejection as exc:
            await _safe_idem_abort(idem, tenant_id, client_request_id)
            headers = (
                {"Retry-After": "1"} if exc.code == "rate_limit_exceeded" else None
            )
            error_type = (
                "rate_limit_error"
                if exc.code == "rate_limit_exceeded"
                else "insufficient_quota"
            )
            raise APIError(
                exc.status_code,
                exc.message,
                error_type=error_type,
                code=exc.code,
                headers=headers,
            ) from exc
        except QuotaBackendUnavailable as exc:
            await _safe_idem_abort(idem, tenant_id, client_request_id)
            logger.warning(
                "quota backend unavailable request_id=%s", request_id, exc_info=True
            )
            raise APIError(
                503,
                "quota service is unavailable",
                error_type="server_error",
                code="service_unavailable",
            ) from exc

        started = time.perf_counter()

        # -------------------------------------------------------- non-streaming
        if not stream:
            try:
                result = await eng_worker.submit(
                    prompt_ids,
                    adapter_id=adapter_id,
                    sampling_params=params,
                    tenant_id=tenant_id,
                )
            except Exception as exc:  # noqa: BLE001 - mapped by _raise_engine_error
                await _record_usage(
                    request=request,
                    quota=quota_backend,
                    db=db,
                    exec_id=exec_id,
                    request_id=request_id,
                    tenant_id=tenant_id,
                    adapter_id=adapter_id,
                    model=model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    stream=False,
                    status="failed",
                )
                await _safe_idem_abort(idem, tenant_id, client_request_id)
                _raise_engine_error(
                    exc,
                    adapter_id=adapter_id,
                    model=model,
                    request_id=request_id,
                )

            content = decode_tokens(tokenizer, result.generated_ids)
            hit_stop = False
            if stop_sequences:
                cut = _earliest_stop_index(content, stop_sequences)
                if cut is not None:
                    content = content[:cut]
                    hit_stop = True
            finish_reason = (
                "length"
                if result.finish_reason == "length" and not hit_stop
                else "stop"
            )
            prompt_tokens = result.prompt_tokens or prompt_len
            completion_tokens = (
                result.completion_tokens
                if result.completion_tokens is not None
                else len(result.generated_ids)
            )
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            payload = {
                "id": completion_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
            await _record_usage(
                request=request,
                quota=quota_backend,
                db=db,
                exec_id=exec_id,
                request_id=request_id,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                stream=False,
                status="completed",
                queue_ms=result.queue_ms,
                prefill_ms=result.prefill_ms,
                decode_ms=result.decode_ms,
                total_ms=result.total_ms
                or round((time.perf_counter() - started) * 1000.0, 3),
            )
            if client_request_id is not None and idem is not None:
                try:
                    await idem.finish(
                        tenant_id,
                        client_request_id,
                        status_code=200,
                        media_type="application/json",
                        body=json.dumps(
                            payload, ensure_ascii=False, separators=(",", ":")
                        ),
                    )
                except Exception:
                    logger.warning(
                        "failed to store idempotent response request_id=%s",
                        request_id,
                        exc_info=True,
                    )
            return payload

        # ------------------------------------------------------------ streaming
        try:
            handle = await eng_worker.submit_stream(
                prompt_ids,
                adapter_id=adapter_id,
                sampling_params=params,
                tenant_id=tenant_id,
            )
        except Exception as exc:  # noqa: BLE001 - mapped by _raise_engine_error
            await _record_usage(
                request=request,
                quota=quota_backend,
                db=db,
                exec_id=exec_id,
                request_id=request_id,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                model=model,
                prompt_tokens=0,
                completion_tokens=0,
                stream=True,
                status="failed",
            )
            await _safe_idem_abort(idem, tenant_id, client_request_id)
            _raise_engine_error(
                exc, adapter_id=adapter_id, model=model, request_id=request_id
            )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stop_filter = StopSequenceFilter(stop_sequences)
        events = handle.events

        async def _detached_finalize(initial_tokens: int) -> None:
            """Drain remaining worker events after disconnect/slow client, then bill."""
            total_tokens = initial_tokens
            result: GenerationResult | None = None
            try:
                while True:
                    event = await asyncio.wait_for(events.get(), timeout=10.0)
                    etype = event.get("type")
                    if etype == "tokens":
                        total_tokens += len(event.get("token_ids") or [])
                    elif etype == "done":
                        result = event.get("result")
                        break
                    elif etype == "error":
                        break
            except Exception as exc:  # noqa: BLE001 - best effort billing
                logger.warning("detached finalize drain failed: %s", exc)
            if result is not None:
                prompt_tokens = result.prompt_tokens or prompt_len
                completion_tokens = result.completion_tokens
                queue_ms: float | None = result.queue_ms
                prefill_ms: float | None = result.prefill_ms
                decode_ms: float | None = result.decode_ms
                total_ms: float | None = result.total_ms
            else:
                prompt_tokens = prompt_len
                completion_tokens = total_tokens
                queue_ms = prefill_ms = decode_ms = None
                total_ms = round((time.perf_counter() - started) * 1000.0, 3)
            await _record_usage(
                request=request,
                quota=quota_backend,
                db=db,
                exec_id=exec_id,
                request_id=request_id,
                tenant_id=tenant_id,
                adapter_id=adapter_id,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                stream=True,
                status="cancelled",
                queue_ms=queue_ms,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
                total_ms=total_ms,
            )
            if client_request_id is not None and idem is not None:
                await _safe_idem_abort(idem, tenant_id, client_request_id)

        async def event_generator():
            parts: list[str] = []
            generated_tokens = 0
            generated_ids_all: list[int] = []
            emitted_text = ""
            stopped = False
            final_result: GenerationResult | None = None
            error_payload: dict[str, Any] | None = None
            finalized = False

            def remember(chunk: str) -> str:
                parts.append(chunk)
                return chunk

            def spawn_detached() -> None:
                task = asyncio.create_task(_detached_finalize(generated_tokens))
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)

            def text_chunk(text: str) -> str:
                return encode_sse(
                    chat_completion_chunk(
                        chunk_id=completion_id,
                        model=model,
                        created=created,
                        delta={"content": text},
                    )
                )

            try:
                yield remember(
                    encode_sse(
                        chat_completion_chunk(
                            chunk_id=completion_id,
                            model=model,
                            created=created,
                            delta={"role": "assistant", "content": ""},
                        )
                    )
                )
                while final_result is None and error_payload is None:
                    try:
                        event = await asyncio.wait_for(events.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            handle.cancel("client_disconnect")
                            finalized = True
                            spawn_detached()
                            return
                        continue
                    etype = event.get("type")
                    if etype == "tokens":
                        token_ids = event.get("token_ids") or []
                        generated_tokens += len(token_ids)
                        if stopped:
                            continue
                        generated_ids_all.extend(int(t) for t in token_ids)
                        # Decode the whole prefix and emit only the new suffix:
                        # per-token decode loses whitespace for many tokenizers.
                        try:
                            full_text = decode_tokens(tokenizer, generated_ids_all)
                        except ValueError:
                            full_text = emitted_text + decode_tokens(
                                tokenizer, [int(t) for t in token_ids]
                            )
                        if full_text.startswith(emitted_text):
                            text = full_text[len(emitted_text):]
                            emitted_text = full_text
                        else:  # pragma: no cover - non-prefix tokenizer
                            text = decode_tokens(
                                tokenizer, [int(t) for t in token_ids]
                            )
                            emitted_text += text
                        safe = stop_filter.feed(text)
                        if stop_filter.stopped:
                            stopped = True
                            handle.cancel("stop")
                        if safe:
                            yield remember(text_chunk(safe))
                    elif etype == "error":
                        exc = event.get("error")
                        if isinstance(exc, SlowClientError):
                            # The consumer could not keep up; stop writing and
                            # bill whatever the worker actually generated.
                            handle.cancel("slow_client")
                            finalized = True
                            spawn_detached()
                            return
                        if exc is None:
                            exc = RuntimeError("generation failed")
                        _, payload = _engine_error_details(
                            exc,
                            adapter_id=adapter_id,
                            model=model,
                            request_id=request_id,
                        )
                        error_payload = payload
                    elif etype == "done":
                        final_result = event.get("result")
                        break

                if error_payload is not None:
                    finalized = True

                    async def _finish_error() -> None:
                        await _record_usage(
                            request=request,
                            quota=quota_backend,
                            db=db,
                            exec_id=exec_id,
                            request_id=request_id,
                            tenant_id=tenant_id,
                            adapter_id=adapter_id,
                            model=model,
                            prompt_tokens=0,
                            completion_tokens=0,
                            stream=True,
                            status="failed",
                        )
                        if client_request_id is not None and idem is not None:
                            await _safe_idem_abort(idem, tenant_id, client_request_id)

                    task = asyncio.create_task(_finish_error())
                    background_tasks.add(task)
                    task.add_done_callback(background_tasks.discard)
                    yield remember(encode_sse({"error": error_payload}))
                    yield remember(SSE_DONE)
                    await asyncio.shield(task)
                    return

                if final_result is None:  # pragma: no cover - defensive
                    return

                if not stopped:
                    tail = stop_filter.flush()
                    if tail:
                        yield remember(text_chunk(tail))

                result = final_result
                prompt_tokens = result.prompt_tokens or prompt_len
                completion_tokens = (
                    result.completion_tokens
                    if result.completion_tokens is not None
                    else generated_tokens
                )
                if stopped:
                    finish_reason = "stop"
                    stream_status = "completed"
                elif result.finish_reason == "length":
                    finish_reason = "length"
                    stream_status = "completed"
                elif result.finish_reason == "cancelled":
                    finish_reason = "stop"
                    stream_status = "cancelled"
                else:
                    finish_reason = "stop"
                    stream_status = "completed"
                usage_obj = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                yield remember(
                    encode_sse(
                        chat_completion_chunk(
                            chunk_id=completion_id,
                            model=model,
                            created=created,
                            delta={},
                            finish_reason=finish_reason,
                        )
                    )
                )
                if include_usage:
                    yield remember(
                        encode_sse(
                            chat_completion_chunk(
                                chunk_id=completion_id,
                                model=model,
                                created=created,
                                delta={},
                                usage=usage_obj,
                                include_choices=False,
                            )
                        )
                    )
                yield remember(SSE_DONE)

                finalized = True

                async def _finish_stream() -> None:
                    await _record_usage(
                        request=request,
                        quota=quota_backend,
                        db=db,
                        exec_id=exec_id,
                        request_id=request_id,
                        tenant_id=tenant_id,
                        adapter_id=adapter_id,
                        model=model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        stream=True,
                        status=stream_status,
                        queue_ms=result.queue_ms,
                        prefill_ms=result.prefill_ms,
                        decode_ms=result.decode_ms,
                        total_ms=result.total_ms
                        or round((time.perf_counter() - started) * 1000.0, 3),
                    )
                    if client_request_id is not None and idem is not None:
                        if stream_status == "completed":
                            try:
                                await idem.finish(
                                    tenant_id,
                                    client_request_id,
                                    status_code=200,
                                    media_type="text/event-stream",
                                    body="".join(parts),
                                )
                            except Exception:
                                logger.warning(
                                    "failed to store idempotent SSE response "
                                    "request_id=%s",
                                    request_id,
                                    exc_info=True,
                                )
                        else:
                            await _safe_idem_abort(
                                idem, tenant_id, client_request_id
                            )

                task = asyncio.create_task(_finish_stream())
                background_tasks.add(task)
                task.add_done_callback(background_tasks.discard)
                await asyncio.shield(task)
            finally:
                if not finalized:
                    # Client went away / generator was closed early.
                    handle.cancel("client_disconnect")
                    spawn_detached()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers=dict(SSE_HEADERS),
        )

    return app
