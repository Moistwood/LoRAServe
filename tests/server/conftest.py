"""Shared fixtures for platform API tests.

The API tests run against a real Postgres database named ``loraserve_test``
(override with ``LORASERVE_TEST_DATABASE_URL``); skipped when Postgres is
unreachable. Each test truncates all tables, so it never touches dev data.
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

from engine.server.api import create_app
from engine.server.config import ServerSettings
from engine.server.db import Database
from engine.server.migrate import apply_migrations
from engine.server.security import hash_api_key
from engine.server.worker import GenerationResult

# psycopg's async driver cannot run on Windows' default ProactorEventLoop.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TEST_DB_URL = os.environ.get(
    "LORASERVE_TEST_DATABASE_URL",
    "postgresql://loraserve:loraserve@localhost:5432/loraserve_test",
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


class FakeWorker:
    """Stand-in for :class:`EngineWorker` with scriptable failures."""

    def __init__(self, tokenizer: Any = None) -> None:
        self.tokenizer = tokenizer if tokenizer is not None else FakeTokenizer()
        self.running = True
        self.calls: list[dict[str, Any]] = []
        self.result = GenerationResult(
            generated_ids=[11, 12, 13],
            finish_reason="stop",
            prompt_tokens=0,
            completion_tokens=3,
        )
        self.error: BaseException | None = None

    def is_running(self) -> bool:
        return self.running

    async def submit(
        self,
        prompt_ids,
        *,
        adapter_id=None,
        sampling_params=None,
        tenant_id="default",
    ) -> GenerationResult:
        self.calls.append(
            {
                "prompt_ids": list(prompt_ids),
                "adapter_id": adapter_id,
                "sampling_params": sampling_params,
                "tenant_id": tenant_id,
            }
        )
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


@pytest.fixture
def settings(tmp_path) -> ServerSettings:
    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir()
    return ServerSettings(
        database_url=TEST_DB_URL,
        api_key_pepper=PEPPER,
        adapters_dir=adapters_dir,
        base_model_name="base",
        max_model_len=64,
        default_max_tokens=8,
        default_monthly_token_limit=100_000,
        default_rpm_limit=60,
        default_tpm_limit=6_000,
    )


@pytest_asyncio.fixture
async def client(db: Database, settings: ServerSettings):
    worker = FakeWorker()
    app = create_app(settings, database=db, worker=worker)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as http_client:
        http_client.worker = worker  # type: ignore[attr-defined]
        http_client.app = app  # type: ignore[attr-defined]
        yield http_client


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
