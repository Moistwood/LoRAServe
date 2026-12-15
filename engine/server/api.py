"""FastAPI platform API (M4A): auth, tenants/keys/quotas, adapters, inference.

Streaming (SSE), quota/rate limiting, usage records and metrics arrive in M4B.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request

from engine.cache.adapter_pool import AdapterNotFoundError, AdapterPoolFullError
from engine.cache.block_manager import OutOfMemoryError
from engine.server.auth import AuthContext, require_scope
from engine.server.chat import decode_tokens, encode_prompt
from engine.server.config import ServerSettings
from engine.server.db import Database
from engine.server.errors import APIError, install_error_handlers
from engine.server.schemas import (
    AdapterRegisterRequest,
    ApiKeyCreateRequest,
    ChatCompletionRequest,
    QuotaUpdateRequest,
    TenantCreateRequest,
    TenantUpdateRequest,
)
from engine.server.security import generate_api_key, hash_api_key
from engine.server.worker import EngineWorker, build_engine
from engine.types import SamplingParams

logger = logging.getLogger("loraserve.api")

# FastAPI dependencies are resolved once at import time so that route signatures
# contain only ``Depends(<name>)`` instead of nested calls.
_require_admin = require_scope("admin")
_require_control = require_scope("control")
_require_inference = require_scope("inference")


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


def _has_stop(stop: str | list[str] | None) -> bool:
    if stop is None:
        return False
    if isinstance(stop, str):
        return stop != ""
    return any(item != "" for item in stop)


def create_app(
    settings: ServerSettings | None = None,
    *,
    database: Database | None = None,
    worker: EngineWorker | None = None,
) -> FastAPI:
    """Build the API app. ``database``/``worker`` may be injected for tests."""
    settings = settings or ServerSettings()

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
        owns_db = db is None
        owns_worker = eng_worker is None
        if owns_db:
            db = Database(settings.database_url)
            await db.connect()
            app.state.db = db
        if owns_worker:
            eng_worker = EngineWorker(build_engine(settings))
            eng_worker.start()
            app.state.worker = eng_worker
        try:
            await _preload_active_adapters(app)
            yield
        finally:
            if owns_worker and eng_worker is not None:
                eng_worker.stop()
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
    app.state.started_at = time.time()
    install_error_handlers(app)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "").strip()
        if (
            incoming
            and len(incoming) <= 64
            and all(33 <= ord(ch) < 127 for ch in incoming)
        ):
            request_id = incoming
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        request.state.tenant_id = None
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers["x-request-id"] = request_id
        logger.info(
            json.dumps(
                {
                    "event": "request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": duration_ms,
                    "tenant_id": getattr(request.state, "tenant_id", None),
                }
            )
        )
        return response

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
                db_ok = await db.ping()
        except Exception:  # noqa: BLE001 - readiness probe must not raise
            db_ok = False
        engine_ok = eng_worker is not None and eng_worker.is_running()
        if db_ok and engine_ok:
            return {"status": "ready", "database": "ok", "engine": "ok"}
        detail = f"database={'ok' if db_ok else 'down'}, engine={'ok' if engine_ok else 'down'}"
        raise APIError(
            503,
            f"service is not ready: {detail}",
            error_type="server_error",
            code="not_ready",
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
        # NOTE(M5): the evaluation gate (latest eval_runs.passed == true) will be
        # enforced here once training/evaluation produce adapters.
        db = _db(request)
        updated = await db.set_adapter_status(ctx.tenant_id, adapter_id, "ACTIVE")
        if updated is None:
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

        if body.stream:
            raise APIError(
                400,
                "stream=true is not supported yet (planned for M4B)",
                code="unsupported_parameter",
            )
        if body.stream_options is not None:
            raise APIError(
                400,
                "stream_options is not supported yet (planned for M4B)",
                code="unsupported_parameter",
            )
        if body.client_request_id is not None:
            raise APIError(
                400,
                "client_request_id is not supported yet (planned for M4B)",
                code="unsupported_parameter",
            )
        if _has_stop(body.stop):
            raise APIError(
                400,
                "stop sequences are not supported yet (planned for M4B)",
                code="unsupported_parameter",
            )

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

        try:
            result = await eng_worker.submit(
                prompt_ids,
                adapter_id=adapter_id,
                sampling_params=params,
                tenant_id=str(ctx.tenant_id),
            )
        except OutOfMemoryError as exc:
            raise APIError(
                503,
                str(exc) or "engine is out of KV cache memory; retry later",
                error_type="server_error",
                code="out_of_memory",
            )
        except AdapterPoolFullError as exc:
            raise APIError(
                503,
                str(exc) or "no adapter slot is available right now; retry later",
                error_type="server_error",
                code="adapter_pool_busy",
            )
        except AdapterNotFoundError:
            raise APIError(
                503,
                f"adapter {model!r} is not loaded in the engine",
                error_type="server_error",
                code="adapter_not_loaded",
            )
        except ValueError as exc:
            if adapter_id is not None:
                raise APIError(
                    503,
                    f"adapter {model!r} is not loaded in the engine",
                    error_type="server_error",
                    code="adapter_not_loaded",
                )
            raise APIError(400, str(exc) or "invalid request", code="invalid_request")
        except Exception:
            logger.exception(
                "generation failed request_id=%s tenant_id=%s model=%s",
                request.state.request_id,
                ctx.tenant_id,
                model,
            )
            raise APIError(
                503,
                "generation failed",
                error_type="server_error",
                code="engine_error",
            )

        content = decode_tokens(tokenizer, result.generated_ids)
        finish_reason = "length" if result.finish_reason == "length" else "stop"
        prompt_tokens = result.prompt_tokens or prompt_len
        completion_tokens = (
            result.completion_tokens
            if result.completion_tokens is not None
            else len(result.generated_ids)
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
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

    return app
