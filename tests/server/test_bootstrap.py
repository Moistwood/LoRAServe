"""Tests for the first-admin-key bootstrap helper."""

from __future__ import annotations

import pytest

from engine.server.bootstrap import bootstrap


@pytest.mark.asyncio
async def test_bootstrap_creates_tenant_and_usable_admin_key(db, settings, client):
    tenant_id, key_id, raw_key = await bootstrap(settings, "bootstrap-admin")

    assert raw_key.startswith("ls_")
    # The printed key works against the real API and carries all scopes.
    headers = {"Authorization": f"Bearer {raw_key}"}
    models = await client.get("/v1/models", headers=headers)
    assert models.status_code == 200
    tenants = await client.get("/admin/tenants", headers=headers)
    assert tenants.status_code == 200
    names = [row["name"] for row in tenants.json()["tenants"]]
    assert "bootstrap-admin" in names

    # Running again reuses the tenant and issues a distinct key.
    tenant_id2, key_id2, raw_key2 = await bootstrap(settings, "bootstrap-admin")
    assert tenant_id2 == tenant_id
    assert key_id2 != key_id
    assert raw_key2 != raw_key


@pytest.mark.asyncio
async def test_bootstrap_rejects_unknown_scope(db, settings):
    with pytest.raises(ValueError, match="unknown scopes"):
        await bootstrap(settings, "bootstrap-admin", ["admin", "root"])
