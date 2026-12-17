"""Tests for M6: ops CLI, quota reconciliation and the read-only admin UI.

The tests use the real Postgres test database and Redis test db.  The CLI is
exercised through ``cli.run_command`` with an explicit context (plus one
end-to-end ``cli.main`` test through environment variables) and the admin UI is
fetched from the real ASGI app.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import pytest
from conftest import PEPPER, TEST_REDIS_URL

from engine.server import cli
from engine.server.quota import RedisQuota, month_key, usage_key
from engine.server.reconcile import reconcile_month

# --------------------------------------------------------------------- helpers
CHAT_BODY: dict[str, Any] = {
    "model": "base",
    "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello world"},
    ],
}

USAGE = {
    "adapter_id": None,
    "model": "base",
    "stream": False,
    "status": "completed",
}


async def _usage_row(db, tenant_id: str, request_id: str) -> dict[str, Any] | None:
    async with db.connection() as conn:
        cur = await conn.execute(
            "SELECT * FROM usage_records WHERE request_id = %s", (request_id,)
        )
        return await cur.fetchone()


async def _wait_usage(db, tenant_id: str, timeout: float = 3.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        async with db.connection() as conn:
            cur = await conn.execute(
                "SELECT * FROM usage_records WHERE tenant_id = %s "
                "ORDER BY created_at LIMIT 1",
                (tenant_id,),
            )
            row = await cur.fetchone()
        if row is not None:
            return row
        await asyncio.sleep(0.02)
    raise AssertionError("usage record did not appear in time")


def _cli_ctx(settings, db, redis) -> cli.CliContext:
    return cli.CliContext(
        settings=settings, db=db, redis=redis, quota=RedisQuota(redis)
    )


async def _run_cli(ctx: cli.CliContext, *argv: str) -> dict[str, Any]:
    parser = cli.build_parser()
    return await cli.run_command(ctx, parser.parse_args(list(argv)))


def _check(report: dict[str, Any], tenant_id: str) -> dict[str, Any]:
    return next(item for item in report["tenants"] if item["tenant_id"] == tenant_id)


# ------------------------------------------------------------ reconcile tests
async def test_reconcile_detects_drift_without_fixing(db, redis):
    tenant = await db.create_tenant(
        name="reconcile-acme",
        monthly_token_limit=10_000,
        rpm_limit=60,
        tpm_limit=0,
    )
    tenant_id = str(tenant["id"])
    now = datetime.now(timezone.utc)
    month = month_key(now)
    await db.add_usage_record(
        request_id="r1",
        tenant_id=tenant_id,
        prompt_tokens=30,
        completion_tokens=12,
        total_tokens=42,
        **USAGE,
    )
    # The real-time counter drifted above the source of truth.
    await redis.set(usage_key(tenant_id, month), 100)
    quota = RedisQuota(redis)

    report = await reconcile_month(db, quota, now=now, fix=False)
    assert report.month == month
    assert report.checked == 1
    assert report.drifted == 1
    assert report.repaired == 0
    assert report.ok is False
    check = _check(report.to_dict(), tenant_id)
    assert check["tenant_name"] == "reconcile-acme"
    assert check["db_tokens"] == 42
    assert check["outstanding_tokens"] == 0
    assert check["expected_tokens"] == 42
    assert check["redis_tokens"] == 100
    assert check["drift_tokens"] == 58
    assert check["fixed"] is False
    assert check["consistent"] is False
    # An audit-only run never mutates Redis.
    assert await quota.get_monthly_usage(tenant_id, now=now) == 100

    # A second tenant with a consistent counter is reported but not drifted.
    other = await db.create_tenant(
        name="reconcile-ok",
        monthly_token_limit=10_000,
        rpm_limit=60,
        tpm_limit=0,
    )
    other_id = str(other["id"])
    await redis.set(usage_key(other_id, month), 5)
    await db.add_usage_record(
        request_id="r2",
        tenant_id=other_id,
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
        **USAGE,
    )
    report2 = await reconcile_month(db, quota, now=now)
    assert report2.checked == 2
    assert report2.drifted == 1
    other_check = _check(report2.to_dict(), other_id)
    assert other_check["drift_tokens"] == 0
    assert other_check["consistent"] is True


async def test_reconcile_fix_repairs_drift_with_cas(db, redis):
    tenant = await db.create_tenant(
        name="reconcile-fix",
        monthly_token_limit=10_000,
        rpm_limit=60,
        tpm_limit=0,
    )
    tenant_id = str(tenant["id"])
    now = datetime.now(timezone.utc)
    month = month_key(now)
    await db.add_usage_record(
        request_id="r1",
        tenant_id=tenant_id,
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
        **USAGE,
    )
    await redis.set(usage_key(tenant_id, month), 100)
    quota = RedisQuota(redis)

    report = await reconcile_month(db, quota, now=now, fix=True)
    assert report.drifted == 1
    assert report.repaired == 1
    assert report.ok is True
    check = _check(report.to_dict(), tenant_id)
    assert check["fixed"] is True
    assert check["consistent"] is True
    assert check["expected_tokens"] == 5
    assert await quota.get_monthly_usage(tenant_id, now=now) == 5

    # A follow-up run sees a consistent counter and repairs nothing.
    again = await reconcile_month(db, quota, now=now, fix=True)
    assert again.drifted == 0
    assert again.repaired == 0
    assert again.ok is True


async def test_reconcile_includes_outstanding_reservations(db, redis):
    tenant = await db.create_tenant(
        name="reconcile-inflight",
        monthly_token_limit=1_000,
        rpm_limit=10,
        tpm_limit=1_000,
    )
    tenant_id = str(tenant["id"])
    now = datetime.now(timezone.utc)
    month = month_key(now)
    await db.add_usage_record(
        request_id="r1",
        tenant_id=tenant_id,
        prompt_tokens=15,
        completion_tokens=5,
        total_tokens=20,
        **USAGE,
    )
    quota = RedisQuota(redis)
    # Counter starts at the DB total, then an in-flight request reserves 10.
    await redis.set(usage_key(tenant_id, month), 20)
    await quota.reserve(
        tenant_id=tenant_id,
        request_id="inflight-1",
        monthly_limit=1_000,
        rpm_limit=0,
        tpm_limit=0,
        reserve_tokens=10,
        now=now,
    )

    report = await reconcile_month(db, quota, now=now)
    check = _check(report.to_dict(), tenant_id)
    assert check["redis_tokens"] == 30
    assert check["db_tokens"] == 20
    assert check["outstanding_tokens"] == 10
    assert check["expected_tokens"] == 30
    assert check["drift_tokens"] == 0
    assert report.ok is True

    # Drift while a reservation is in flight: repair must restore the expected
    # value (DB 20 + outstanding 10) and keep the reservation itself intact.
    await redis.set(usage_key(tenant_id, month), 50)
    fixed = await reconcile_month(db, quota, now=now, fix=True)
    assert fixed.drifted == 1
    assert fixed.repaired == 1
    assert await quota.get_monthly_usage(tenant_id, now=now) == 30
    assert (await quota.outstanding_reservations())[(tenant_id, month)] == 10
    # Settling the surviving reservation applies the usual delta (4 - 10).
    assert await quota.settle("inflight-1", 4) == -6
    assert await quota.get_monthly_usage(tenant_id, now=now) == 24


async def test_reconcile_reports_unknown_redis_tenant_and_fixes_it(db, redis):
    quota = RedisQuota(redis)
    now = datetime.now(timezone.utc)
    month = month_key(now)
    ghost = str(uuid.uuid4())
    await redis.set(usage_key(ghost, month), 7)

    report = await reconcile_month(db, quota, now=now)
    check = _check(report.to_dict(), ghost)
    assert check["tenant_name"] is None
    assert check["db_tokens"] == 0
    assert check["expected_tokens"] == 0
    assert check["redis_tokens"] == 7
    assert check["drift_tokens"] == 7
    assert check["fixed"] is False
    assert report.drifted == 1
    assert report.ok is False

    fixed = await reconcile_month(db, quota, now=now, fix=True)
    assert fixed.repaired == 1
    assert fixed.ok is True
    ghost_check = _check(fixed.to_dict(), ghost)
    assert ghost_check["fixed"] is True
    assert ghost_check["consistent"] is True
    assert await quota.get_monthly_usage(ghost, now=now) == 0


async def test_quota_lazy_rebuild_preserves_outstanding_reservations(db, redis):
    tenant = await db.create_tenant(
        name="rebuild-tenant",
        monthly_token_limit=1_000,
        rpm_limit=10,
        tpm_limit=1_000,
    )
    tenant_id = str(tenant["id"])
    now = datetime.now(timezone.utc)
    month = month_key(now)
    await db.add_usage_record(
        request_id="r1",
        tenant_id=tenant_id,
        prompt_tokens=30,
        completion_tokens=10,
        total_tokens=40,
        **USAGE,
    )
    quota = RedisQuota(redis)
    # Request A reserves 10 with no DB loader (counter created at 10).
    await quota.reserve(
        tenant_id=tenant_id,
        request_id="req-a",
        monthly_limit=1_000,
        rpm_limit=0,
        tpm_limit=0,
        reserve_tokens=10,
        now=now,
    )
    # Redis loses only the monthly counter; the reservation hash survives.
    await redis.delete(usage_key(tenant_id, month))

    async def loader(tid: str, start_iso: str, end_iso: str) -> int:
        assert tid == tenant_id
        return await db.sum_usage_for_month(tid, start_iso, end_iso)

    # Request B triggers the lazy rebuild: 40 (DB) + 10 (in-flight A) + 5 (B).
    await quota.reserve(
        tenant_id=tenant_id,
        request_id="req-b",
        monthly_limit=1_000,
        rpm_limit=0,
        tpm_limit=0,
        reserve_tokens=5,
        db_usage_loader=loader,
        now=now,
    )
    assert await quota.get_monthly_usage(tenant_id, now=now) == 55

    # Settling A replaces its 10-token reservation with the actual 7; B (5) is
    # still outstanding, so nothing changes on B's settle.
    assert await quota.settle("req-a", 7) == -3
    assert await quota.get_monthly_usage(tenant_id, now=now) == 52
    assert await quota.settle("req-b", 5) == 0
    assert await quota.get_monthly_usage(tenant_id, now=now) == 52


# ------------------------------------------------------------------- CLI tests
async def test_cli_tenant_key_quota_usage_lifecycle(
    client, db, redis, settings
):
    ctx = _cli_ctx(settings, db, redis)

    created = await _run_cli(
        ctx,
        "tenant-create",
        "--name",
        "cli-acme",
        "--monthly-tokens",
        "1234",
        "--rpm",
        "5",
        "--tpm",
        "600",
    )
    tenant = created["tenant"]
    tenant_id = str(tenant["id"])
    assert uuid.UUID(tenant_id)
    assert tenant["name"] == "cli-acme"
    assert tenant["quota"]["monthly_token_limit"] == 1234
    assert tenant["quota"]["rpm_limit"] == 5
    assert tenant["quota"]["tpm_limit"] == 600

    listed = await _run_cli(ctx, "tenants")
    assert [str(item["id"]) for item in listed["tenants"]] == [tenant_id]

    key_created = await _run_cli(
        ctx,
        "key-create",
        "--tenant-id",
        tenant_id,
        "--scopes",
        "inference,control",
    )
    raw_key = key_created["key"]
    api_key = key_created["api_key"]
    assert raw_key.startswith("ls_")
    assert "." in raw_key
    assert api_key["key_prefix"] == raw_key.split(".")[0]
    assert api_key["scopes"] == ["inference", "control"]
    assert str(api_key["tenant_id"]) == tenant_id
    assert "key_hash" not in api_key

    keys = await _run_cli(ctx, "keys", "--tenant-id", tenant_id)
    assert len(keys["keys"]) == 1
    assert keys["keys"][0]["id"] == api_key["id"]
    assert "key_hash" not in keys["keys"][0]

    updated = await _run_cli(
        ctx,
        "quota-set",
        "--tenant-id",
        tenant_id,
        "--monthly-tokens",
        "5000",
        "--tpm",
        "500",
    )
    assert updated["quota"]["monthly_token_limit"] == 5000
    assert updated["quota"]["rpm_limit"] == 5
    assert updated["quota"]["tpm_limit"] == 500
    with pytest.raises(ValueError, match="nothing to update"):
        await _run_cli(ctx, "quota-set", "--tenant-id", tenant_id)

    with pytest.raises(ValueError, match="unknown scope"):
        await _run_cli(
            ctx, "key-create", "--tenant-id", tenant_id, "--scopes", "inference,bogus"
        )
    with pytest.raises(LookupError, match="not found"):
        await _run_cli(
            ctx, "key-create", "--tenant-id", str(uuid.uuid4()), "--scopes", "inference"
        )

    # Usage query sees a record inserted directly into Postgres.
    await db.add_usage_record(
        request_id="cli-usage-1",
        tenant_id=tenant_id,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        **USAGE,
    )
    usage = await _run_cli(ctx, "usage", "--tenant-id", tenant_id, "--group-by", "tenant")
    assert usage["object"] == "usage.summary"
    assert usage["requests"] == 1
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == 15
    assert usage["groups"] == [
        {
            "key": tenant_id,
            "requests": 1,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
    ]
    with pytest.raises(ValueError, match="--from must not be after --to"):
        await _run_cli(ctx, "usage", "--from", "2026-01-02T00:00:00Z", "--to", "2026-01-01T00:00:00Z")

    jobs = await _run_cli(ctx, "jobs")
    assert jobs == {"jobs": []}

    # Revoking via the CLI takes effect for the API immediately.
    revoked = await _run_cli(ctx, "key-revoke", "--key-id", str(api_key["id"]))
    assert revoked["api_key"]["status"] == "revoked"
    with pytest.raises(LookupError, match="not found"):
        await _run_cli(ctx, "key-revoke", "--key-id", str(uuid.uuid4()))
    denied = await client.post(
        "/v1/chat/completions",
        json=CHAT_BODY,
        headers={"Authorization": f"Bearer {raw_key}"},
    )
    assert denied.status_code == 401

    # A key minted by the CLI authenticates against the API.
    key2 = await _run_cli(
        ctx, "key-create", "--tenant-id", tenant_id, "--scopes", "inference"
    )
    ok = await client.post(
        "/v1/chat/completions",
        json=CHAT_BODY,
        headers={"Authorization": f"Bearer {key2['key']}"},
    )
    assert ok.status_code == 200, ok.text

    audit = await _run_cli(ctx, "audit", "--tenant-id", tenant_id, "--limit", "50")
    actions = [event["action"] for event in audit["events"]]
    assert "cli.tenant.create" in actions
    assert actions.count("cli.key.create") == 2
    assert actions.count("cli.key.revoke") == 1
    assert "cli.quota.set" in actions
    for event in audit["events"]:
        if event["action"].startswith("cli."):
            assert event["actor_key_id"] is None


async def test_cli_reconcile_quotas_command_writes_audit(db, redis, settings):
    ctx = _cli_ctx(settings, db, redis)
    tenant = await db.create_tenant(
        name="cli-reconcile",
        monthly_token_limit=1_000,
        rpm_limit=10,
        tpm_limit=1_000,
    )
    tenant_id = str(tenant["id"])
    now = datetime.now(timezone.utc)
    month = month_key(now)
    await db.add_usage_record(
        request_id="r1",
        tenant_id=tenant_id,
        prompt_tokens=20,
        completion_tokens=10,
        total_tokens=30,
        **USAGE,
    )
    await redis.set(usage_key(tenant_id, month), 100)

    report = await _run_cli(ctx, "reconcile-quotas", "--fix")
    assert report["month"] == month
    assert report["fix"] is True
    assert report["drifted"] == 1
    assert report["repaired"] == 1
    assert report["ok"] is True
    check = _check(report, tenant_id)
    assert check["db_tokens"] == 30
    assert check["expected_tokens"] == 30
    assert check["redis_tokens"] == 100
    assert check["drift_tokens"] == 70
    assert check["fixed"] is True
    assert check["consistent"] is True
    assert await redis.get(usage_key(tenant_id, month)) == "30"

    events = await db.list_audit_events(None, limit=20)
    reconcile_events = [
        event for event in events if event["action"] == "cli.quota.reconcile"
    ]
    assert len(reconcile_events) == 1
    event = reconcile_events[0]
    assert event["actor_key_id"] is None
    assert event["tenant_id"] is None
    assert event["metadata"]["drifted"] == 1
    assert event["metadata"]["repaired"] == 1
    assert event["metadata"]["tenants"] == [tenant_id]

    # Repaired counters make the next fix run a no-op (and write no event).
    again = await _run_cli(ctx, "reconcile-quotas", "--fix")
    assert again["drifted"] == 0
    assert again["repaired"] == 0
    events = await db.list_audit_events(None, limit=20)
    assert (
        sum(1 for item in events if item["action"] == "cli.quota.reconcile") == 1
    )

    # --month selects another (empty) month instead of the current one.
    other = await _run_cli(ctx, "reconcile-quotas", "--month", "202001")
    assert other["month"] == "202001"
    assert other["drifted"] == 0
    assert other["ok"] is True


async def test_cli_ping_and_input_errors(db, redis, settings):
    ctx = _cli_ctx(settings, db, redis)
    assert await _run_cli(ctx, "ping") == {"db": True, "redis": True}
    with pytest.raises(ValueError, match="invalid --from"):
        await _run_cli(ctx, "usage", "--from", "not-a-date")
    with pytest.raises(ValueError, match="invalid --month"):
        await _run_cli(ctx, "reconcile-quotas", "--month", "2026-01")
    with pytest.raises(ValueError, match="invalid --tenant-id"):
        await _run_cli(ctx, "keys", "--tenant-id", "nope")


def test_cli_main_exit_codes_and_json_output(test_db_url, monkeypatch, capsys):
    monkeypatch.setenv("LORASERVE_DATABASE_URL", test_db_url)
    monkeypatch.setenv("LORASERVE_REDIS_URL", TEST_REDIS_URL)
    monkeypatch.setenv("LORASERVE_API_KEY_PEPPER", PEPPER)

    assert (
        cli.main(
            [
                "tenant-create",
                "--name",
                f"cli-main-{uuid.uuid4().hex[:8]}",
                "--monthly-tokens",
                "999",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()
    created = json.loads(captured.out)
    assert created["tenant"]["quota"]["monthly_token_limit"] == 999
    tenant_id = created["tenant"]["id"]

    assert cli.main(["keys", "--tenant-id", tenant_id]) == 0
    assert json.loads(capsys.readouterr().out)["keys"] == []

    # User errors are JSON on stderr (stdout stays clean) with exit status 2.
    assert cli.main(["keys", "--tenant-id", "not-a-uuid"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid --tenant-id" in json.loads(captured.err)["error"]["message"]

    # argparse errors also exit with status 2.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["key-create"])
    assert exc_info.value.code == 2


# --------------------------------------------------------------- admin UI test
async def test_admin_ui_is_served_without_auth(client):
    resp = await client.get("/admin/ui")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert resp.headers["cache-control"] == "no-store"
    assert "LoraServe 运维面板" in resp.text
    assert "/admin/usage" in resp.text
    # The page is read-only: the key input is an empty placeholder and keys
    # live only in sessionStorage (never in the HTML or localStorage).
    assert 'placeholder="ls_..."' in resp.text
    assert "sessionStorage" in resp.text
    assert "localStorage" not in resp.text
    assert "DELETE" not in resp.text and "PATCH" not in resp.text
    assert 'href="/client"' in resp.text


# --------------------------------------------------------------- client UI test
async def test_demo_client_is_served_and_wires_the_demo_flows(client):
    resp = await client.get("/client")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert resp.headers["cache-control"] == "no-store"
    assert "LoraServe 演示客户端" in resp.text
    # The client must reach every major API surface directly.
    for endpoint in (
        "/v1/models",
        "/v1/chat/completions",
        "/v1/datasets",
        "/v1/fine_tuning/jobs",
        "/v1/adapters",
        "/v1/usage",
        "/readyz",
    ):
        assert endpoint in resp.text
    # It streams SSE via fetch (no EventSource: POST cannot carry a body there).
    assert "ReadableStream" not in resp.text or "getReader" in resp.text
    assert "getReader" in resp.text
    assert '"[DONE]"' in resp.text
    # No embedded credentials, no persistent storage of the API key, and all
    # rendering goes through textContent (no innerHTML injection sinks).
    assert 'placeholder="ls_..."' in resp.text
    assert "sessionStorage" in resp.text
    assert "localStorage" not in resp.text
    assert "innerHTML" not in resp.text
    assert "eval(" not in resp.text


# ------------------------------------------------------- Redis flush recovery
async def test_redis_flush_rebuilds_monthly_quota_from_db(
    client, admin_headers, db
):
    resp = await client.post(
        "/admin/tenants", json={"name": "flush-tenant"}, headers=admin_headers
    )
    assert resp.status_code == 201, resp.text
    tenant = resp.json()
    tenant_id = tenant["id"]
    resp = await client.patch(
        f"/admin/tenants/{tenant_id}/quotas",
        json={"monthly_token_limit": 100_000},
        headers=admin_headers,
    )
    assert resp.status_code == 200, resp.text
    resp = await client.post(
        f"/admin/tenants/{tenant_id}/keys",
        json={"scopes": ["inference"]},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    headers = {"Authorization": f"Bearer {resp.json()['key']}"}

    resp = await client.post(
        "/v1/chat/completions", json=CHAT_BODY, headers=headers
    )
    assert resp.status_code == 200, resp.text
    row = await _wait_usage(db, tenant_id)
    used = row["total_tokens"]
    assert used == 9  # FakeWorker: 6 prompt + 3 completion tokens

    # Wipe every Redis key: counters, reservations, rate limits, idempotency.
    await client.redis.flushdb()
    # Lower the limit so any further reservation would exceed it.
    await client.db.set_quotas(uuid.UUID(tenant_id), monthly_token_limit=used)

    resp = await client.post(
        "/v1/chat/completions", json=CHAT_BODY, headers=headers
    )
    assert resp.status_code == 429, resp.text
    assert resp.json()["error"]["code"] == "quota_exceeded"
    assert len(client.worker.calls) == 1

    # The counter was rebuilt from usage_records before enforcing the limit.
    month = month_key(datetime.now(timezone.utc))
    rebuilt = await client.redis.get(usage_key(tenant_id, month))
    assert rebuilt == str(used)
