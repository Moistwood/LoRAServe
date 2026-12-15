"""DB-layer tests: atomic status transitions, idempotent revoke, isolation."""

from __future__ import annotations

import uuid

import pytest

from engine.server.db import Database
from engine.server.errors import ConflictError
from engine.server.security import hash_api_key

PEPPER = "test-pepper"


async def _make_tenant(db: Database, name: str | None = None) -> dict:
    return await db.create_tenant(
        name=name or f"t-{uuid.uuid4().hex[:8]}",
        monthly_token_limit=100_000,
        rpm_limit=60,
        tpm_limit=6000,
    )


async def _make_key(db: Database, tenant_id, scopes: list[str]) -> tuple[str, dict]:
    raw = f"ls_k.{uuid.uuid4().hex}"
    row = await db.create_api_key(
        tenant_id,
        key_hash=hash_api_key(raw, PEPPER),
        key_prefix="ls_k",
        scopes=scopes,
    )
    assert row is not None
    return raw, row


async def test_duplicate_tenant_raises_conflict(db: Database):
    await _make_tenant(db, name="same")
    with pytest.raises(ConflictError):
        await _make_tenant(db, name="same")


async def test_api_key_for_missing_tenant_returns_none(db: Database):
    assert (
        await db.create_api_key(
            uuid.uuid4(),
            key_hash="h",
            key_prefix="ls_x",
            scopes=["inference"],
        )
        is None
    )


async def test_find_api_key_for_auth_and_revoke_is_idempotent(db: Database):
    tenant = await _make_tenant(db)
    raw, row = await _make_key(db, tenant["id"], ["inference"])

    found = await db.find_api_key_for_auth(hash_api_key(raw, PEPPER))
    assert found is not None
    assert found["key_id"] == row["id"]
    assert found["tenant_id"] == tenant["id"]
    assert found["scopes"] == ["inference"]
    assert found["key_status"] == "active"
    assert found["tenant_status"] == "active"

    revoked = await db.revoke_api_key(row["id"])
    assert revoked is not None
    assert revoked["status"] == "revoked"
    # second revoke still returns the row (idempotent)
    again = await db.revoke_api_key(row["id"])
    assert again is not None
    assert again["status"] == "revoked"
    assert await db.revoke_api_key(uuid.uuid4()) is None

    found = await db.find_api_key_for_auth(hash_api_key(raw, PEPPER))
    assert found is not None
    assert found["key_status"] == "revoked"


async def test_activate_deactivates_only_same_name_siblings(db: Database):
    tenant = await _make_tenant(db)
    other = await _make_tenant(db)
    base = "Qwen/Qwen2.5-0.5B-Instruct"
    a1 = await db.create_adapter(
        tenant_id=tenant["id"], name="a", base_model=base, artifact_path="p1", rank=8
    )
    a2 = await db.create_adapter(
        tenant_id=tenant["id"], name="a", base_model=base, artifact_path="p2", rank=8
    )
    b1 = await db.create_adapter(
        tenant_id=tenant["id"], name="b", base_model=base, artifact_path="p3", rank=8
    )
    o1 = await db.create_adapter(
        tenant_id=other["id"], name="a", base_model=base, artifact_path="p4", rank=8
    )
    assert a1 is not None and a2 is not None and b1 is not None and o1 is not None
    assert a1["version"] == 1 and a2["version"] == 2

    await db.set_adapter_status(tenant["id"], a1["id"], "ACTIVE")
    await db.set_adapter_status(tenant["id"], b1["id"], "ACTIVE")
    await db.set_adapter_status(other["id"], o1["id"], "ACTIVE")
    # activating a2 deactivates only a1 (same tenant, same name)
    await db.set_adapter_status(tenant["id"], a2["id"], "ACTIVE")

    assert (await db.get_adapter(tenant["id"], a1["id"]))["status"] == "INACTIVE"
    assert (await db.get_adapter(tenant["id"], a2["id"]))["status"] == "ACTIVE"
    assert (await db.get_adapter(tenant["id"], b1["id"]))["status"] == "ACTIVE"
    assert (await db.get_adapter(other["id"], o1["id"]))["status"] == "ACTIVE"

    active = await db.list_active_adapters()
    assert {row["id"] for row in active} == {a2["id"], b1["id"], o1["id"]}

    # cross-tenant fetch returns None
    assert await db.get_adapter(other["id"], a2["id"]) is None


async def test_set_adapter_status_rejects_unknown_status(db: Database):
    tenant = await _make_tenant(db)
    adapter = await db.create_adapter(
        tenant_id=tenant["id"],
        name="a",
        base_model="base",
        artifact_path="p",
        rank=8,
    )
    with pytest.raises(ValueError):
        await db.set_adapter_status(tenant["id"], adapter["id"], "BOGUS")


async def test_get_active_adapter_scoped_and_only_active(db: Database):
    tenant = await _make_tenant(db)
    other = await _make_tenant(db)
    adapter = await db.create_adapter(
        tenant_id=tenant["id"],
        name="lora",
        base_model="base",
        artifact_path="p",
        rank=8,
    )
    assert await db.get_active_adapter(tenant["id"], "lora") is None
    await db.set_adapter_status(tenant["id"], adapter["id"], "ACTIVE")
    found = await db.get_active_adapter(tenant["id"], "lora")
    assert found is not None and found["id"] == adapter["id"]
    assert await db.get_active_adapter(other["id"], "lora") is None


async def test_audit_events_scoped_by_tenant(db: Database):
    t1 = await _make_tenant(db)
    t2 = await _make_tenant(db)
    await db.add_audit_event(
        tenant_id=t1["id"],
        actor_key_id=None,
        action="a.one",
        target_type="tenant",
        target_id=str(t1["id"]),
    )
    await db.add_audit_event(
        tenant_id=t2["id"],
        actor_key_id=None,
        action="a.two",
        target_type="tenant",
        target_id=str(t2["id"]),
    )
    events = await db.list_audit_events(t1["id"])
    assert [e["action"] for e in events] == ["a.one"]
    all_events = await db.list_audit_events()
    assert {e["action"] for e in all_events} == {"a.one", "a.two"}
