"""Shared fixtures for platform API tests.

The API tests run against a real Postgres database named ``loraserve_test``
(override with ``LORASERVE_TEST_DATABASE_URL``) and a real Redis database
(override with ``LORASERVE_TEST_REDIS_URL``, default db 15); tests are skipped
when either service is unreachable. Each test truncates all tables / flushes the
Redis test database, so dev data is never touched.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
import psycopg
import pytest
import pytest_asyncio
from redis.asyncio import Redis

from engine.server.api import create_app
from engine.server.config import ServerSettings
from engine.server.db import Database
from engine.server.migrate import apply_migrations
from engine.server.security import hash_api_key
from engine.server.worker import GenerationResult, SlowClientError, WorkerSnapshot

# psycopg's async driver cannot run on Windows' default ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TEST_DB_URL = os.environ.get(
    "LORASERVE_TEST_DATABASE_URL",
    "postgresql://loraserve:loraserve@localhost:5432/loraserve_test",
)
TEST_REDIS_URL = os.environ.get(
    "LORASERVE_TEST_REDIS_URL", "redis://localhost:6379/15"
)
PEPPER = "test-pepper"

TABLES = (
    "tenants, api_keys, tenant_quotas, datasets, adapters, training_jobs, "
    "eval_runs, usage_records, audit_events"
)


class FakeTokenizer:
    """One token per whitespace-separated word, plus a generation-prompt token."""

    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=True
    ):
        ids = [1]
        for message in messages:
            words = message["content"].split()
            ids.extend([101] * len(words))
        if add_generation_prompt:
            ids.append(2)
        return ids if tokenize else "dummy prompt text"

    def encode(self, text, add_special_tokens=True) -> list[int]:
        return [1] + [101] * len(text.split())

    def decode(self, token_ids, skip_special_tokens=True) -> str:
        return " ".join(f"t{int(token)}" for token in token_ids)


class FakeGenerationStream:
    """Controllable event stream handshake handed back by FakeWorker."""

    def __init__(self, *, prompt_tokens: int) -> None:
        self.events: asyncio.Queue = asyncio.Queue(maxsize=256)
        self.prompt_tokens = prompt_tokens
        self.cancel_reasons: list[str] = []
        self._cancelled = asyncio.Event()
        self._producer: asyncio.Task | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self, reason: str = "client_disconnect") -> None:
        self.cancel_reasons.append(reason)
        self._cancelled.set()


class FakeWorker:
    """Stand-in for :class:`EngineWorker` with scriptable failures."""

    def __init__(self, tokenizer: Any = None) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else FakeTokenizer()
        self.running = True
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.result = GenerationResult(
            generated_ids=[11, 12, 13],
            finish_reason="stop",
            prompt_tokens=0,
            completion_tokens=3,
        )
        self.error: BaseException | None = None
        self.stream_error: BaseException | None = None
        self.stream_chunks: list[list[int]] = [[11], [12], [13]]
        self.stream_finish_reason = "stop"
        self.stream_slow_client = False
        self.stream_mid_error: BaseException | None = None
        self.stream_mid_error_after = 1
        self.stream_gate: asyncio.Event | None = None
        self.stream_handles: list[FakeGenerationStream] = []
        self.ensured_adapters: list[dict[str, str]] = []
        self.ensure_adapter_error: BaseException | None = None
        self.snapshot_value = WorkerSnapshot(
            running=True,
            num_running_sequences=1,
            num_waiting_sequences=2,
            kv_blocks_total=16,
            kv_blocks_used=5,
            requests_completed=7,
            prompt_tokens=70,
            completion_tokens=30,
        )

    def is_running(self) -> bool:
        return self.running

    async def ensure_adapter(self, adapter_id: str, path: str) -> None:
        self.ensured_adapters.append({"adapter_id": adapter_id, "path": path})
        if self.ensure_adapter_error is not None:
            raise self.ensure_adapter_error

    async def snapshot(self) -> WorkerSnapshot:
        self.snapshot_value.running = self.running
        return self.snapshot_value

    def _record_call(self, prompt_ids, adapter_id, sampling_params, tenant_id) -> dict[str, Any]:
        call = {
            "prompt_ids": list(prompt_ids),
            "adapter_id": adapter_id,
            "sampling_params": sampling_params,
            "tenant_id": tenant_id,
        }
        self.calls.append(call)
        return call

    async def submit(
        self,
        prompt_ids,
        *,
        adapter_id=None,
        sampling_params=None,
        tenant_id="default",
    ) -> GenerationResult:
        self._record_call(prompt_ids, adapter_id, sampling_params, tenant_id)
        if self.error is not None:
            raise self.error
        return GenerationResult(
            generated_ids=list(self.result.generated_ids),
            finish_reason=self.result.finish_reason,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(self.result.generated_ids),
            queue_ms=1.0,
            total_ms=2.0,
        )

    async def submit_stream(
        self,
        prompt_ids,
        *,
        adapter_id=None,
        sampling_params=None,
        tenant_id="default",
    ) -> FakeGenerationStream:
        call = self._record_call(prompt_ids, adapter_id, sampling_params, tenant_id)
        self.stream_calls.append(call)
        if self.stream_error is not None:
            raise self.stream_error
        handle = FakeGenerationStream(prompt_tokens=len(prompt_ids))
        self.stream_handles.append(handle)
        handle._producer = asyncio.create_task(self._produce(handle))
        return handle

    async def _produce(self, handle: FakeGenerationStream) -> None:
        generated: list[int] = []
        try:
            if self.stream_slow_client:
                await handle.events.put(
                    {"type": "error", "error": SlowClientError("consumer too slow")}
                )
                await handle.events.put(
                    {
                        "type": "done",
                        "result": GenerationResult(
                            generated_ids=[],
                            finish_reason="cancelled",
                            prompt_tokens=handle.prompt_tokens,
                            completion_tokens=0,
                        ),
                    }
                )
                return
            for index, chunk in enumerate(self.stream_chunks):
                if (
                    self.stream_mid_error is not None
                    and index >= self.stream_mid_error_after
                ):
                    await handle.events.put(
                        {"type": "error", "error": self.stream_mid_error}
                    )
                    return
                if handle.cancelled:
                    break
                if self.stream_gate is not None and not self.stream_gate.is_set():
                    wait_gate = asyncio.create_task(self.stream_gate.wait())
                    wait_cancel = asyncio.create_task(handle._cancelled.wait())
                    try:
                        await asyncio.wait(
                            {wait_gate, wait_cancel},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for task in (wait_gate, wait_cancel):
                            if not task.done():
                                task.cancel()
                    if handle.cancelled:
                        break
                if handle.cancelled:
                    break
                ids = [int(token) for token in chunk]
                generated.extend(ids)
                await handle.events.put({"type": "tokens", "token_ids": ids})
                await asyncio.sleep(0)
            finish_reason = (
                "cancelled" if handle.cancelled else self.stream_finish_reason
            )
            await handle.events.put(
                {
                    "type": "done",
                    "result": GenerationResult(
                        generated_ids=generated,
                        finish_reason=finish_reason,
                        prompt_tokens=handle.prompt_tokens,
                        completion_tokens=len(generated),
                        queue_ms=1.0,
                        prefill_ms=0.5,
                        decode_ms=1.0,
                        total_ms=2.5,
                    ),
                }
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - forward to consumer
            await handle.events.put({"type": "error", "error": exc})

    async def call(self, fn):
        raise RuntimeError("FakeWorker.call is not used in these tests")


def _database_name(url: str) -> str:
    parsed = urlparse(url)
    return parsed.path.lstrip("/") or "loraserve_test"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    parsed = urlparse(TEST_DB_URL)
    admin_url = urlunparse(
        parsed._replace(
            path="/postgres",
            query="",
            fragment="",
        )
    )
    try:
        with psycopg.connect(admin_url, autocommit=True) as conn:
            db_name = _database_name(TEST_DB_URL)
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (db_name,)
            ).fetchone()
            if exists is None:
                conn.execute(f'CREATE DATABASE "{db_name}"')
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres test database is not reachable: {exc}")
    apply_migrations(TEST_DB_URL)
    return TEST_DB_URL


@pytest_asyncio.fixture
async def db(test_db_url: str):
    database = Database(TEST_DB_URL, min_size=1, max_size=5)
    await database.connect()
    async with database.connection() as conn:
        await conn.execute(f"TRUNCATE {TABLES} RESTART IDENTITY CASCADE")
    try:
        yield database
    finally:
        await database.close()


@pytest_asyncio.fixture
async def redis():
    client = Redis.from_url(TEST_REDIS_URL, decode_responses=True)
    try:
        await client.ping()
    except Exception as exc:  # noqa: BLE001 - skip when Redis is unavailable
        await client.aclose()
        pytest.skip(f"Redis test database is not reachable: {exc}")
    await client.flushdb()
    try:
        yield client
    finally:
        try:
            await client.flushdb()
        except Exception:  # noqa: BLE001, S110 - best effort cleanup
            pass
        await client.aclose()


@pytest.fixture
def settings(tmp_path) -> ServerSettings:
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()
    return ServerSettings(
        database_url=TEST_DB_URL,
        api_key_pepper=PEPPER,
        adapters_dir=adapters_dir,
        datasets_dir=tmp_path / "datasets",
        training_runs_dir=tmp_path / "training_runs",
        base_model_name="base",
        max_model_len=64,
        default_max_tokens=8,
        default_monthly_token_limit=100_000,
        default_rpm_limit=60,
        default_tpm_limit=6_000,
    )


async def _drain_background(app) -> None:
    tasks = list(getattr(app.state, "background_tasks", set()))
    if tasks:
        await asyncio.wait(tasks, timeout=3.0)


@pytest_asyncio.fixture
async def client(db: Database, settings: ServerSettings, redis: Redis):
    worker = FakeWorker()
    app = create_app(settings, database=db, worker=worker, redis=redis)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as http_client:
        http_client.worker = worker  # type: ignore[attr-defined]
        http_client.app = app  # type: ignore[attr-defined]
        http_client.redis = redis  # type: ignore[attr-defined]
        http_client.db = db  # type: ignore[attr-defined]
        yield http_client
        await _drain_background(app)
        producer_tasks = [
            handle._producer
            for handle in worker.stream_handles
            if handle._producer is not None and not handle._producer.done()
        ]
        for task in producer_tasks:
            task.cancel()
        if producer_tasks:
            await asyncio.gather(*producer_tasks, return_exceptions=True)


@pytest_asyncio.fixture
async def admin_headers(db: Database) -> dict[str, str]:
    tenant = await db.create_tenant(
        name=f"admin-{uuid.uuid4().hex[:8]}",
        monthly_token_limit=100_000,
        rpm_limit=60,
        tpm_limit=6_000,
    )
    raw_key = f"ls_admin.{uuid.uuid4().hex}"
    await db.create_api_key(
        tenant["id"],
        key_hash=hash_api_key(raw_key, PEPPER),
        key_prefix="ls_admin",
        scopes=["inference", "control", "admin"],
    )
    return {"Authorization": f"Bearer {raw_key}"}
