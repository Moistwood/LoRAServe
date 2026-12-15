"""API tests for the M4A platform server (auth, admin, adapters, inference).

These tests run against a real Postgres test database (see conftest.py) and a
scripted FakeWorker, so no GPU is required.
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx
import pytest

from engine.cache.adapter_pool import AdapterNotFoundError, AdapterPoolFullError
from engine.cache.block_manager import OutOfMemoryError


# --------------------------------------------------------------------- helpers
async def create_tenant(
    client: httpx.AsyncClient, admin_headers: dict[str, str], name: str | None = None
) -> dict[str, Any]:
    resp = await client.post(
        "/admin/tenants",
        json={"name": name or f"t-{uuid.uuid4().hex[:8]}"},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def create_key(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    tenant_id: str,
    scopes: list[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    resp = await client.post(
        f"/admin/tenants/{tenant_id}/keys",
        json={"scopes": scopes},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return {"Authorization": f"Bearer {body['key']}"}, body


async def register_adapter(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    name: str = "my-lora",
    artifact_path: str | None = None,
) -> httpx.Response:
    return await client.post(
        "/v1/adapters",
        json={
            "name": name,
            "artifact_path": artifact_path or f"paths/{name}",
        },
        headers=headers,
    )


async def pass_eval(
    client: httpx.AsyncClient, tenant_id: str, adapter_id: str
) -> None:
    """Record a passing evaluation so the adapter may be activated."""
    await client.db.add_eval_run(
        tenant_id=tenant_id,
        adapter_id=adapter_id,
        dataset_path="test-dataset",
        metrics={"score": 0.9},
        passed=True,
    )


def chat_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "base",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello world"},
        ],
    }
    body.update(overrides)
    return body


# -------------------------------------------------------------- ops / headers
async def test_healthz_and_readyz(client: httpx.AsyncClient):
    resp = await client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert len(resp.headers["x-request-id"]) == 32

    resp = await client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ready",
        "database": "ok",
        "redis": "ok",
        "engine": "ok",
    }


async def test_readyz_reports_engine_down(client: httpx.AsyncClient):
    client.worker.running = False
    resp = await client.get("/readyz")
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["type"] == "server_error"
    assert err["code"] == "not_ready"
    assert "engine=down" in err["message"]
    assert err["request_id"] == resp.headers["x-request-id"]


async def test_request_id_echo_and_sanitize(client: httpx.AsyncClient):
    resp = await client.get("/healthz", headers={"X-Request-Id": "req-12345"})
    assert resp.headers["x-request-id"] == "req-12345"

    resp = await client.get("/healthz", headers={"X-Request-Id": "bad id with spaces"})
    assert resp.headers["x-request-id"] != "bad id with spaces"
    assert len(resp.headers["x-request-id"]) == 32


async def test_unknown_route_and_method_use_error_envelope(client: httpx.AsyncClient):
    resp = await client.get("/nope")
    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["code"] == "not_found"
    assert err["request_id"] == resp.headers["x-request-id"]

    resp = await client.delete("/healthz")
    assert resp.status_code == 405
    assert resp.json()["error"]["code"] == "method_not_allowed"


# ----------------------------------------------------------------------- auth
async def test_missing_auth_header(client: httpx.AsyncClient):
    resp = await client.get("/v1/models")
    assert resp.status_code == 401
    err = resp.json()["error"]
    assert err["type"] == "authentication_error"
    assert err["code"] == "invalid_api_key"
    assert err["request_id"] == resp.headers["x-request-id"]
    assert resp.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "value", ["Basic abc", "Bearer", "Bearer   ", "nonsense", "Bearer ls_x.nope"]
)
async def test_malformed_or_unknown_keys_are_401(
    client: httpx.AsyncClient, value: str
):
    resp = await client.get("/v1/models", headers={"Authorization": value})
    assert resp.status_code == 401, value
    assert resp.json()["error"]["code"] == "invalid_api_key"


# -------------------------------------------------------------- tenants / keys
async def test_create_tenant_and_key(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    assert tenant["name"]
    assert tenant["status"] == "active"
    assert tenant["quota"]["monthly_token_limit"] == 100_000
    assert tenant["quota"]["rpm_limit"] == 60
    assert tenant["quota"]["tpm_limit"] == 6000

    headers, key = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    assert key["key"].startswith("ls_")
    assert key["key"].startswith(key["key_prefix"] + ".")
    assert key["status"] == "active"
    assert key["scopes"] == ["inference"]
    assert "key_hash" not in key

    resp = await client.get("/v1/models", headers=headers)
    assert resp.status_code == 200
    models = resp.json()
    assert models["object"] == "list"
    assert [m["id"] for m in models["data"]] == ["base"]

    # inference-only key cannot use control or admin endpoints
    resp = await client.get("/v1/adapters", headers=headers)
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"
    assert resp.json()["error"]["type"] == "permission_error"

    resp = await client.get("/admin/tenants", headers=headers)
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"


async def test_duplicate_tenant_name_is_409(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    await create_tenant(client, admin_headers, name="dup")
    resp = await client.post(
        "/admin/tenants", json={"name": "dup"}, headers=admin_headers
    )
    assert resp.status_code == 409
    err = resp.json()["error"]
    assert err["code"] == "conflict"
    assert err["type"] == "invalid_request_error"


async def test_tenant_list_get_update_and_quota_patch(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers, name="tenant-a")

    resp = await client.get("/admin/tenants", headers=admin_headers)
    assert resp.status_code == 200
    names = [t["name"] for t in resp.json()["tenants"]]
    assert "tenant-a" in names

    resp = await client.get(f"/admin/tenants/{tenant['id']}", headers=admin_headers)
    assert resp.status_code == 200
    assert resp.json()["id"] == tenant["id"]

    missing = uuid.uuid4()
    resp = await client.get(f"/admin/tenants/{missing}", headers=admin_headers)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "tenant_not_found"

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}/quotas",
        json={"rpm_limit": 10, "monthly_token_limit": 5000},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    quota = resp.json()
    assert quota["rpm_limit"] == 10
    assert quota["monthly_token_limit"] == 5000
    assert quota["tpm_limit"] == 6000

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}/quotas", json={}, headers=admin_headers
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}/quotas",
        json={"rpm_limit": -1},
        headers=admin_headers,
    )
    assert resp.status_code == 400

    resp = await client.patch(
        f"/admin/tenants/{missing}/quotas",
        json={"rpm_limit": 5},
        headers=admin_headers,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "tenant_not_found"


async def test_suspend_tenant_blocks_requests(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    assert (await client.get("/v1/models", headers=headers)).status_code == 200

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}",
        json={"status": "suspended"},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "suspended"

    resp = await client.get("/v1/models", headers=headers)
    assert resp.status_code == 403
    err = resp.json()["error"]
    assert err["code"] == "tenant_suspended"
    assert err["type"] == "permission_error"

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}",
        json={"status": "bogus"},
        headers=admin_headers,
    )
    assert resp.status_code == 400

    resp = await client.patch(
        f"/admin/tenants/{tenant['id']}",
        json={"status": "active"},
        headers=admin_headers,
    )
    assert resp.status_code == 200
    assert (await client.get("/v1/models", headers=headers)).status_code == 200

    resp = await client.patch(
        f"/admin/tenants/{uuid.uuid4()}",
        json={"status": "active"},
        headers=admin_headers,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "tenant_not_found"


async def test_revoke_key_takes_effect_immediately(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, key = await create_key(
        client, admin_headers, tenant["id"], ["inference"]
    )
    assert (await client.get("/v1/models", headers=headers)).status_code == 200

    resp = await client.delete(f"/admin/keys/{key['id']}", headers=admin_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "revoked"

    resp = await client.get("/v1/models", headers=headers)
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "invalid_api_key"

    # revoking again is idempotent; unknown key is 404
    resp = await client.delete(f"/admin/keys/{key['id']}", headers=admin_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "revoked"

    resp = await client.delete(
        f"/admin/keys/{uuid.uuid4()}", headers=admin_headers
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "key_not_found"

    # creating a key for a missing tenant is 404
    resp = await client.post(
        f"/admin/tenants/{uuid.uuid4()}/keys",
        json={"scopes": ["inference"]},
        headers=admin_headers,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "tenant_not_found"


async def test_key_validation(client: httpx.AsyncClient, admin_headers: dict[str, str]):
    tenant = await create_tenant(client, admin_headers)
    for scopes in ([], ["bogus"], None):
        resp = await client.post(
            f"/admin/tenants/{tenant['id']}/keys",
            json={"scopes": scopes},
            headers=admin_headers,
        )
        assert resp.status_code == 400, scopes
        assert resp.json()["error"]["code"] == "invalid_request"


async def test_validation_errors_use_error_envelope(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    resp = await client.post("/admin/tenants", json={}, headers=admin_headers)
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "invalid_request"
    assert err["request_id"] == resp.headers["x-request-id"]

    resp = await client.post(
        "/admin/tenants", json={"name": "   "}, headers=admin_headers
    )
    assert resp.status_code == 400


async def test_audit_events_recorded(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers, name="audit-me")
    await create_key(client, admin_headers, tenant["id"], ["control"])

    resp = await client.get(
        "/admin/audit", params={"tenant_id": tenant["id"]}, headers=admin_headers
    )
    assert resp.status_code == 200
    events = resp.json()["events"]
    actions = {e["action"] for e in events}
    assert "tenant.create" in actions
    assert "api_key.create" in actions
    for event in events:
        assert event["tenant_id"] == tenant["id"]
        assert event["actor_key_id"]


# -------------------------------------------------------------------- adapters
async def test_adapter_lifecycle(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    control, _ = await create_key(client, admin_headers, tenant["id"], ["control"])
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])

    resp = await register_adapter(client, control)
    assert resp.status_code == 201, resp.text
    adapter = resp.json()
    assert adapter["name"] == "my-lora"
    assert adapter["status"] == "PENDING_EVAL"
    assert adapter["version"] == 1
    assert adapter["base_model"]
    assert adapter["rank"] == 8
    assert adapter["artifact_path"].replace("\\", "/").endswith("paths/my-lora")

    # rank must be a positive integer
    resp = await client.post(
        "/v1/adapters",
        json={"name": "rank-bad", "artifact_path": "x", "rank": 0},
        headers=control,
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"

    # registering the same name again bumps the version
    resp = await register_adapter(client, control)
    assert resp.status_code == 201
    adapter2 = resp.json()
    assert adapter2["version"] == 2
    assert adapter2["id"] != adapter["id"]

    # inference-only key cannot register or list adapters as control
    resp = await register_adapter(client, infer, name="other")
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"

    resp = await client.get("/v1/adapters", headers=control)
    assert resp.status_code == 200
    assert {a["name"] for a in resp.json()["adapters"]} == {"my-lora"}

    resp = await client.get(f"/v1/adapters/{adapter['id']}", headers=control)
    assert resp.status_code == 200
    assert resp.json()["id"] == adapter["id"]

    resp = await client.get(f"/v1/adapters/{uuid.uuid4()}", headers=control)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "adapter_not_found"

    resp = await client.get(
        f"/v1/adapters/{adapter['id']}/evaluations", headers=control
    )
    assert resp.status_code == 200
    assert resp.json() == {"evaluations": []}

    # not ACTIVE yet -> not listed or callable
    resp = await client.get("/v1/models", headers=infer)
    assert [m["id"] for m in resp.json()["data"]] == ["base"]
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="my-lora"), headers=infer
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"

    # activate v1 (only after a passing evaluation)
    not_passed = await client.post(
        f"/v1/adapters/{adapter['id']}/activate", headers=control
    )
    assert not_passed.status_code == 409
    assert not_passed.json()["error"]["code"] == "evaluation_not_passed"
    await pass_eval(client, tenant["id"], adapter["id"])
    await pass_eval(client, tenant["id"], adapter2["id"])
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ACTIVE"
    resp = await client.get("/v1/models", headers=infer)
    assert [m["id"] for m in resp.json()["data"]] == ["base", "my-lora"]

    # activate v2 -> v1 deactivated, models still expose one "my-lora"
    resp = await client.post(f"/v1/adapters/{adapter2['id']}/activate", headers=control)
    assert resp.status_code == 200
    resp = await client.get(f"/v1/adapters/{adapter['id']}", headers=control)
    assert resp.json()["status"] == "INACTIVE"
    resp = await client.get("/v1/models", headers=infer)
    data = resp.json()["data"]
    assert [m["id"] for m in data] == ["base", "my-lora"]
    assert data[1]["version"] == 2

    # deactivate
    resp = await client.post(
        f"/v1/adapters/{adapter2['id']}/deactivate", headers=control
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "INACTIVE"
    resp = await client.get("/v1/models", headers=infer)
    assert [m["id"] for m in resp.json()["data"]] == ["base"]

    # missing adapter
    for action in ("activate", "deactivate"):
        resp = await client.post(
            f"/v1/adapters/{uuid.uuid4()}/{action}", headers=control
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "adapter_not_found"


async def test_adapter_path_must_stay_inside_adapters_dir(
    client: httpx.AsyncClient, admin_headers: dict[str, str], settings
):
    tenant = await create_tenant(client, admin_headers)
    control, _ = await create_key(client, admin_headers, tenant["id"], ["control"])
    for raw in ("../outside", "a/../../outside", "/etc/passwd", str(settings.adapters_dir)):
        resp = await register_adapter(client, control, name="bad", artifact_path=raw)
        assert resp.status_code == 400, raw
        assert resp.json()["error"]["code"] == "invalid_artifact_path"

    resp = await register_adapter(
        client, control, name="good", artifact_path="nested/dir"
    )
    assert resp.status_code == 201, resp.text

    for name in ("-bad", "has space", "a/b", ""):
        resp = await register_adapter(client, control, name=name)
        assert resp.status_code == 400, name
        assert resp.json()["error"]["code"] == "invalid_request"


async def test_tenant_isolation(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    t_a = await create_tenant(client, admin_headers)
    t_b = await create_tenant(client, admin_headers)
    ctrl_a, _ = await create_key(client, admin_headers, t_a["id"], ["control"])
    ctrl_b, _ = await create_key(client, admin_headers, t_b["id"], ["control"])
    inf_b, _ = await create_key(client, admin_headers, t_b["id"], ["inference"])

    resp = await register_adapter(client, ctrl_a, name="lora-a")
    adapter_a = resp.json()
    await pass_eval(client, t_a["id"], adapter_a["id"])
    resp = await client.post(
        f"/v1/adapters/{adapter_a['id']}/activate", headers=ctrl_a
    )
    assert resp.status_code == 200

    # B cannot see or mutate A's adapter
    resp = await client.get("/v1/adapters", headers=ctrl_b)
    assert resp.json()["adapters"] == []
    for method, path in (
        ("get", f"/v1/adapters/{adapter_a['id']}"),
        ("get", f"/v1/adapters/{adapter_a['id']}/evaluations"),
        ("post", f"/v1/adapters/{adapter_a['id']}/activate"),
        ("post", f"/v1/adapters/{adapter_a['id']}/deactivate"),
    ):
        resp = await getattr(client, method)(path, headers=ctrl_b)
        assert resp.status_code == 404, (method, path)
        assert resp.json()["error"]["code"] == "adapter_not_found"

    # B's model list does not include A's adapter; chat with it is model_not_found
    resp = await client.get("/v1/models", headers=inf_b)
    assert [m["id"] for m in resp.json()["data"]] == ["base"]
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="lora-a"), headers=inf_b
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"


# ------------------------------------------------------------------ inference
async def test_chat_completions_base_model(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    resp = await client.post("/v1/chat/completions", json=chat_body(), headers=infer)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert body["model"] == "base"
    assert isinstance(body["created"], int)
    choice = body["choices"][0]
    assert choice["index"] == 0
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "t11 t12 t13"}
    # 4 words + [1] + [2] = 6 prompt tokens, 3 completion tokens
    assert body["usage"] == {
        "prompt_tokens": 6,
        "completion_tokens": 3,
        "total_tokens": 9,
    }

    call = client.worker.calls[-1]
    assert call["adapter_id"] is None
    assert call["tenant_id"] == tenant["id"]
    assert call["sampling_params"].max_tokens == 8  # settings.default_max_tokens
    assert call["sampling_params"].temperature == 1.0
    assert call["sampling_params"].top_p == 1.0
    assert call["sampling_params"].seed is None


async def test_chat_length_finish_reason(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    client.worker.result = type(client.worker.result)(
        generated_ids=[11, 12], finish_reason="length", prompt_tokens=0, completion_tokens=2
    )
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(max_tokens=2), headers=infer
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["finish_reason"] == "length"
    assert resp.json()["usage"]["completion_tokens"] == 2


async def test_chat_sampling_params_and_clamping(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    resp = await client.post(
        "/v1/chat/completions",
        json=chat_body(max_tokens=3, temperature=0.0, top_p=0.9, seed=7),
        headers=infer,
    )
    assert resp.status_code == 200
    params = client.worker.calls[-1]["sampling_params"]
    assert params.max_tokens == 3
    assert params.temperature == 0.0
    assert params.top_p == 0.9
    assert params.seed == 7

    # max_completion_tokens alias
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(max_completion_tokens=4), headers=infer
    )
    assert resp.status_code == 200
    assert client.worker.calls[-1]["sampling_params"].max_tokens == 4

    assert client.worker.calls[-1]["sampling_params"].seed is None

    # clamp to remaining context: 60 words + [1] + [2] = 62 tokens; 64 - 62 = 2
    body = {
        "model": "base",
        "messages": [{"role": "user", "content": " ".join(["w"] * 60)}],
        "max_tokens": 50,
    }
    resp = await client.post("/v1/chat/completions", json=body, headers=infer)
    assert resp.status_code == 200
    assert client.worker.calls[-1]["sampling_params"].max_tokens == 2


async def test_chat_context_length_exceeded(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    body = {
        "model": "base",
        "messages": [{"role": "user", "content": " ".join(["w"] * 62)}],
    }
    resp = await client.post("/v1/chat/completions", json=body, headers=infer)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "context_length_exceeded"
    assert client.worker.calls == []


async def test_chat_m4b_parameter_validation(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    bad_overrides = (
        {"stream_options": {"include_usage": True}},  # requires stream=true
        {"stream": True, "stream_options": {"include_usage": "yes"}},
        {"stream": True, "stream_options": {"other": 1}},
        {"stop": ["a", "b", "c", "d", "e"]},  # too many stop sequences
        {"stop": [""]},
        {"stop": [123]},
        {"client_request_id": "has spaces"},
        {"client_request_id": "x" * 129},
    )
    for override in bad_overrides:
        resp = await client.post(
            "/v1/chat/completions", json=chat_body(**override), headers=infer
        )
        assert resp.status_code == 400, override
        assert resp.json()["error"]["code"] == "invalid_request"
    assert client.worker.calls == []

    # empty stop list and stream=False are accepted
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stop=[], stream=False), headers=infer
    )
    assert resp.status_code == 200
    assert len(client.worker.calls) == 1

    # a single stop string is normalized to a list
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(stop="END"), headers=infer
    )
    assert resp.status_code == 200


async def test_chat_validation_errors(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    infer, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    bad_bodies = [
        {"model": "base", "messages": []},
        {"model": "base", "messages": [{"role": "tool", "content": "x"}]},
        {
            "model": "base",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        },
        {"model": "base", "messages": [{"role": "user", "content": "hi"}], "temperature": 3},
        {"model": "base", "messages": [{"role": "user", "content": "hi"}], "top_p": 0},
        {"model": "base", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"model": "base"},
    ]
    for body in bad_bodies:
        resp = await client.post("/v1/chat/completions", json=body, headers=infer)
        assert resp.status_code == 400, body
        assert resp.json()["error"]["code"] == "invalid_request"
    assert client.worker.calls == []


async def test_chat_routes_to_active_adapter(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    control, _ = await create_key(
        client, admin_headers, tenant["id"], ["control", "inference"]
    )
    adapter = (await register_adapter(client, control, name="lora-x")).json()
    await pass_eval(client, tenant["id"], adapter["id"])
    await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)

    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="lora-x"), headers=control
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["model"] == "lora-x"
    assert client.worker.calls[-1]["adapter_id"] == adapter["id"]

    await client.post(f"/v1/adapters/{adapter['id']}/deactivate", headers=control)
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="lora-x"), headers=control
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"


async def test_chat_maps_engine_errors(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(
        client, admin_headers, tenant["id"], ["inference", "control"]
    )
    adapter = (await register_adapter(client, headers, name="lora-err")).json()
    await pass_eval(client, tenant["id"], adapter["id"])
    await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=headers)

    cases = [
        (OutOfMemoryError("kv cache full"), 503, "out_of_memory"),
        (AdapterPoolFullError("no slot"), 503, "adapter_pool_busy"),
        (AdapterNotFoundError("missing"), 503, "adapter_not_loaded"),
    ]
    for exc, status, code in cases:
        client.worker.error = exc
        resp = await client.post(
            "/v1/chat/completions", json=chat_body(model="lora-err"), headers=headers
        )
        assert resp.status_code == status, (exc, resp.text)
        assert resp.json()["error"]["code"] == code

    # adapter not registered in the engine (ValueError) -> 503 adapter_not_loaded
    client.worker.error = ValueError("adapter 'x' is not registered")
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="lora-err"), headers=headers
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "adapter_not_loaded"

    # ValueError on the base model -> 400 invalid_request
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="base"), headers=headers
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"

    # unexpected failure -> 503 engine_error (no internals leaked)
    client.worker.error = RuntimeError("boom secret detail")
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(model="base"), headers=headers
    )
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "engine_error"
    assert "secret" not in err["message"]


async def test_chat_missing_tokenizer_is_503(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await create_tenant(client, admin_headers)
    headers, _ = await create_key(client, admin_headers, tenant["id"], ["inference"])
    client.worker.tokenizer = None
    resp = await client.post(
        "/v1/chat/completions", json=chat_body(), headers=headers
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "tokenizer_unavailable"
