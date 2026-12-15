"""Tests for M5: dataset uploads, training jobs, worker, eval gate, admin jobs.

The API tests run against the real Postgres test database with a scripted
``FakeWorker`` for inference. The training worker is exercised end-to-end with
tiny scripted subprocesses instead of a real QLoRA run, so no GPU is required.
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from engine.server import api as api_module
from engine.server.datasets import DatasetValidationError, validate_dataset
from engine.server.training_worker import TrainingError, TrainingWorker

# --------------------------------------------------------------------- helpers
SFT_LINES = (
    '{"messages":[{"role":"user","content":"hi"},'
    '{"role":"assistant","content":"hello"}]}\n'
    '{"messages":[{"role":"system","content":"be nice"},'
    '{"role":"user","content":"bye"},{"role":"assistant","content":"bye!"}]}\n'
)
DPO_LINES = '{"prompt":"q","chosen":"good","rejected":"bad"}\n'
TOOL_LINES = (
    '{"messages":[{"role":"user","content":"weather?"},'
    '{"role":"assistant","content":"sunny"}],'
    '"tools":[{"type":"function","function":{"name":"weather"}}]}\n'
)

FAKE_TRAIN = """\
import json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mode = spec.get("hyperparams", {}).get("mode", "ok")
if mode == "fail":
    print("boom-fail", file=sys.stderr)
    sys.exit(2)
out = Path(spec["output_dir"])
out.mkdir(parents=True, exist_ok=True)
if mode == "no_adapter":
    sys.exit(0)
(out / "adapter_config.json").write_text(
    json.dumps({"peft_type": "LORA"}), encoding="utf-8"
)
(out / "metrics.json").write_text(
    json.dumps({"train_loss": 0.5, "samples": 2}), encoding="utf-8"
)
Path(spec["progress_path"]).write_text(
    json.dumps({"progress": 0.4}), encoding="utf-8"
)
print("train-done")
"""

FAKE_TRAIN_SLOW = """\
import json, sys, time
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(spec["progress_path"]).write_text(
    json.dumps({"progress": 0.1}), encoding="utf-8"
)
print("slow-train-started", flush=True)
time.sleep(60)
"""

FAKE_EVAL_PASS = """\
import json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(spec["output_path"]).write_text(
    json.dumps({"score": 0.9, "passed": True, "metrics": {"eval_loss": 0.1}}),
    encoding="utf-8",
)
"""

FAKE_EVAL_FAIL = """\
import json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
Path(spec["output_path"]).write_text(
    json.dumps({"score": 0.1, "passed": False, "metrics": {"eval_loss": 2.3}}),
    encoding="utf-8",
)
"""

FAKE_EVAL_CRASH = """\
import sys
print("eval-crash", file=sys.stderr)
sys.exit(3)
"""


@pytest.fixture
def scripts(tmp_path) -> dict[str, Path]:
    sources = {
        "train": FAKE_TRAIN,
        "train_slow": FAKE_TRAIN_SLOW,
        "eval_pass": FAKE_EVAL_PASS,
        "eval_fail": FAKE_EVAL_FAIL,
        "eval_crash": FAKE_EVAL_CRASH,
    }
    paths: dict[str, Path] = {}
    for name, source in sources.items():
        path = tmp_path / f"fake_{name}.py"
        path.write_text(source, encoding="utf-8")
        paths[name] = path
    return paths


async def _tenant(db) -> dict[str, Any]:
    return await db.create_tenant(
        name=f"w-{uuid.uuid4().hex[:8]}",
        monthly_token_limit=100_000,
        rpm_limit=60,
        tpm_limit=6_000,
    )


async def _dataset(db, tenant, tmp_path) -> dict[str, Any]:
    path = tmp_path / f"ds-{uuid.uuid4().hex[:8]}.jsonl"
    path.write_text(SFT_LINES, encoding="utf-8")
    row = await db.create_dataset(
        tenant_id=tenant["id"],
        name=f"ds-{uuid.uuid4().hex[:8]}",
        fmt="sft",
        sample_count=2,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size_bytes=path.stat().st_size,
        storage_path=str(path),
    )
    assert row is not None
    return row


async def _job(
    db,
    tenant,
    dataset,
    *,
    adapter_name: str = "lora-1",
    hyperparams: dict[str, Any] | None = None,
    client_token: str | None = None,
):
    result = await db.create_training_job(
        tenant_id=tenant["id"],
        dataset_id=dataset["id"],
        base_model="base-model",
        adapter_name=adapter_name,
        hyperparams=hyperparams or {"rank": 4, "epochs": 1},
        client_token=client_token,
    )
    assert result is not None
    return result


def _make_worker(
    db,
    settings,
    scripts: dict[str, Path],
    *,
    train: str = "train",
    eval_: str = "eval_pass",
    **overrides,
) -> TrainingWorker:
    options: dict[str, Any] = {
        "train_command": [sys.executable, str(scripts[train]), "{spec}"],
        "eval_command": [sys.executable, str(scripts[eval_]), "{spec}"],
        "poll_interval": 0.05,
        "heartbeat_interval": 0.05,
        "lease_seconds": 30.0,
        "max_attempts": 1,
    }
    options.update(overrides)
    return TrainingWorker(db, settings, **options)


async def _wait_running(db, tenant_id, job_id, timeout: float = 8.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        row = await db.get_training_job(tenant_id, job_id)
        if row is not None and row["status"] == "RUNNING":
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach RUNNING in {timeout}s")


async def _create_tenant_api(client, admin_headers, name: str | None = None):
    resp = await client.post(
        "/admin/tenants",
        json={"name": name or f"t-{uuid.uuid4().hex[:8]}"},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


async def _key_api(client, admin_headers, tenant_id: str, scopes: list[str]):
    resp = await client.post(
        f"/admin/tenants/{tenant_id}/keys",
        json={"scopes": scopes},
        headers=admin_headers,
    )
    assert resp.status_code == 201, resp.text
    return {"Authorization": f"Bearer {resp.json()['key']}"}


async def _upload(
    client,
    headers,
    *,
    name: str = "ds-1",
    fmt: str = "sft",
    content: str = SFT_LINES,
    filename: str = "data.jsonl",
) -> httpx.Response:
    return await client.post(
        "/v1/datasets",
        data={"name": name, "format": fmt},
        files={"file": (filename, content.encode("utf-8"), "application/json")},
        headers=headers,
    )


async def _upload_ok(client, headers, **kwargs) -> dict[str, Any]:
    resp = await _upload(client, headers, **kwargs)
    assert resp.status_code == 201, resp.text
    return resp.json()


class StubTrainingWorker:
    """API-level stand-in for :class:`TrainingWorker` for the evaluate route."""

    mode = "pass"

    def __init__(self, db, settings) -> None:
        self.db = db
        self.settings = settings

    async def evaluate_adapter(self, adapter, dataset):
        if StubTrainingWorker.mode == "error":
            raise TrainingError("boom-eval")
        passed = StubTrainingWorker.mode == "pass"
        metrics = {"score": 0.9 if passed else 0.1, "passed": passed}
        run = await self.db.add_eval_run(
            tenant_id=dataset["tenant_id"],
            adapter_id=adapter["id"],
            dataset_path=dataset["storage_path"],
            metrics=metrics,
            passed=passed,
        )
        await self.db.set_adapter_status(
            dataset["tenant_id"],
            adapter["id"],
            "ACTIVE" if passed else "REJECTED",
        )
        return run


# ---------------------------------------------------------- dataset validation
def test_validate_dataset_helpers():
    count, digest = validate_dataset(SFT_LINES.encode(), "sft")
    assert count == 2
    assert digest == hashlib.sha256(SFT_LINES.encode()).hexdigest()

    # blank lines are skipped
    padded = ("\n" + SFT_LINES + "\n\n").encode()
    assert validate_dataset(padded, "sft")[0] == 2
    assert validate_dataset(DPO_LINES.encode(), "dpo")[0] == 1
    assert validate_dataset(TOOL_LINES.encode(), "tool_call")[0] == 1

    bad_inputs = [
        (b"", "sft"),
        (b"\xff\xfe", "sft"),
        (b"not json\n", "sft"),
        (b"[1, 2]\n", "sft"),
        (b'{"messages": "nope"}\n', "sft"),
        (b'{"messages": []}\n', "sft"),
        (
            b'{"messages":[{"role":"user","content":"x"}]}\n',
            "sft",
        ),  # no assistant turn
        (
            (
                b'{"messages":[{"role":"tool","content":"x"},'
                b'{"role":"assistant","content":"y"}]}\n'
            ),
            "tool_call",
        ),
        (
            (
                b'{"messages":[{"role":"user","content":1},'
                b'{"role":"assistant","content":"y"}]}\n'
            ),
            "sft",
        ),
        (b'{"prompt":"","chosen":"a","rejected":"b"}\n', "dpo"),
        (b'{"prompt":"q","chosen":"a"}\n', "dpo"),
        (
            (
                b'{"messages":[{"role":"user","content":"x"},'
                b'{"role":"assistant","content":"y"}],"tools":"no"}\n'
            ),
            "tool_call",
        ),
        (SFT_LINES.encode(), "bogus"),
    ]
    for content, fmt in bad_inputs:
        with pytest.raises(DatasetValidationError):
            validate_dataset(content, fmt)


# --------------------------------------------------------------- datasets API
async def test_dataset_upload_list_and_formats(
    client: httpx.AsyncClient, admin_headers: dict[str, str], db
):
    tenant = await _create_tenant_api(client, admin_headers, name="ds-owner")
    control = await _key_api(client, admin_headers, tenant["id"], ["control"])

    resp = await _upload(client, control, name="sft-1")
    assert resp.status_code == 201, resp.text
    row = resp.json()
    assert row["name"] == "sft-1"
    assert row["format"] == "sft"
    assert row["sample_count"] == 2
    assert row["size_bytes"] == len(SFT_LINES.encode("utf-8"))
    assert row["sha256"] == hashlib.sha256(SFT_LINES.encode("utf-8")).hexdigest()
    stored = Path(row["storage_path"])
    assert stored.exists()
    assert stored.read_text(encoding="utf-8") == SFT_LINES
    datasets_dir = Path(client.app.state.settings.datasets_dir).resolve()
    assert stored.resolve().parent == datasets_dir

    for fmt, payload in (("dpo", DPO_LINES), ("tool_call", TOOL_LINES)):
        resp = await _upload(client, control, name=f"{fmt}-1", fmt=fmt, content=payload)
        assert resp.status_code == 201, (fmt, resp.text)
        assert resp.json()["sample_count"] == 1
        assert resp.json()["format"] == fmt

    resp = await client.get("/v1/datasets", headers=control)
    assert resp.status_code == 200
    names = {d["name"] for d in resp.json()["datasets"]}
    assert names == {"sft-1", "dpo-1", "tool_call-1"}

    # dataset names are unique per tenant -> 409 conflict
    resp = await _upload(client, control, name="sft-1")
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "conflict"

    events = await db.list_audit_events(uuid.UUID(tenant["id"]))
    uploads = [e for e in events if e["action"] == "dataset.upload"]
    assert len(uploads) == 3
    assert uploads[0]["target_type"] == "dataset"
    assert uploads[0]["metadata"]["name"]


async def test_dataset_upload_validation_limits_and_scopes(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    settings,
):
    tenant = await _create_tenant_api(client, admin_headers)
    control = await _key_api(client, admin_headers, tenant["id"], ["control"])
    infer = await _key_api(client, admin_headers, tenant["id"], ["inference"])

    cases = [
        ("bad name!", "sft", SFT_LINES, 400, "invalid_dataset_name"),
        ("ok", "bogus", SFT_LINES, 400, "invalid_dataset_format"),
        ("ok", "sft", "not json\n", 400, "invalid_dataset"),
        (
            "ok",
            "sft",
            '{"messages":[{"role":"user","content":"hi"}]}\n',
            400,
            "invalid_dataset",
        ),
        ("ok", "dpo", '{"prompt":"q","chosen":"good"}\n', 400, "invalid_dataset"),
        ("ok", "sft", "   \n", 400, "invalid_dataset"),
    ]
    for name, fmt, content, status, code in cases:
        resp = await _upload(client, control, name=name, fmt=fmt, content=content)
        assert resp.status_code == status, (name, fmt, resp.text)
        assert resp.json()["error"]["code"] == code, (name, fmt, resp.json())

    original_limit = settings.max_dataset_bytes
    settings.max_dataset_bytes = 10
    try:
        resp = await _upload(client, control, name="too-big", content="x" * 100)
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "dataset_too_large"
    finally:
        settings.max_dataset_bytes = original_limit

    # inference-only keys cannot upload or list datasets
    resp = await _upload(client, infer, name="no-perm")
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"
    resp = await client.get("/v1/datasets", headers=infer)
    assert resp.status_code == 403

    # nothing valid was stored
    resp = await client.get("/v1/datasets", headers=control)
    assert resp.json() == {"datasets": []}


# ---------------------------------------------------------- fine-tuning jobs
async def test_fine_tuning_job_api_lifecycle(
    client: httpx.AsyncClient, admin_headers: dict[str, str], settings
):
    tenant = await _create_tenant_api(client, admin_headers, name="job-owner")
    control = await _key_api(client, admin_headers, tenant["id"], ["control"])
    infer = await _key_api(client, admin_headers, tenant["id"], ["inference"])
    dataset = await _upload_ok(client, control, name="job-ds")

    body = {
        "adapter_name": "lora-1",
        "dataset_id": dataset["id"],
        "hyperparams": {"rank": 16, "epochs": 2, "learning_rate": 1e-4},
        "client_token": "tok-1",
    }
    resp = await client.post("/v1/fine_tuning/jobs", json=body, headers=control)
    assert resp.status_code == 201, resp.text
    job = resp.json()
    assert job["status"] == "QUEUED"
    assert job["adapter_name"] == "lora-1"
    assert job["dataset_id"] == dataset["id"]
    assert job["attempts"] == 0
    assert job["progress"] == 0.0
    assert job["base_model"] == settings.model_name
    assert job["hyperparams"] == {"rank": 16, "epochs": 2, "learning_rate": 1e-4}
    assert job["tenant_id"] == tenant["id"]

    # idempotent replay with the same client token -> 200 and the same job
    resp = await client.post("/v1/fine_tuning/jobs", json=body, headers=control)
    assert resp.status_code == 200, resp.text
    assert resp.json()["id"] == job["id"]

    # a different token creates a second job
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-2", "dataset_id": dataset["id"], "client_token": "tok-2"},
        headers=control,
    )
    assert resp.status_code == 201, resp.text
    job2 = resp.json()
    assert job2["id"] != job["id"]

    # missing dataset -> 404
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-x", "dataset_id": str(uuid.uuid4())},
        headers=control,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "dataset_not_found"

    # request validation -> 400
    bad_bodies = [
        {"adapter_name": "bad name!", "dataset_id": dataset["id"]},
        {"adapter_name": "ok", "dataset_id": dataset["id"], "hyperparams": {"bogus": 1}},
        {"adapter_name": "ok", "dataset_id": dataset["id"], "hyperparams": {"rank": 0}},
        {"adapter_name": "ok", "dataset_id": dataset["id"], "hyperparams": {"rank": 8.5}},
        {"adapter_name": "ok", "dataset_id": dataset["id"], "client_token": "bad token!"},
        {"dataset_id": dataset["id"]},
    ]
    for bad in bad_bodies:
        resp = await client.post("/v1/fine_tuning/jobs", json=bad, headers=control)
        assert resp.status_code == 400, bad
        assert resp.json()["error"]["code"] == "invalid_request"

    # list / get / filter
    resp = await client.get("/v1/fine_tuning/jobs", headers=control)
    assert resp.status_code == 200
    ids = [j["id"] for j in resp.json()["jobs"]]
    assert ids == [job2["id"], job["id"]]
    resp = await client.get(
        "/v1/fine_tuning/jobs", params={"status": "QUEUED"}, headers=control
    )
    assert [j["id"] for j in resp.json()["jobs"]] == [job2["id"], job["id"]]
    resp = await client.get(
        "/v1/fine_tuning/jobs", params={"status": "SUCCEEDED"}, headers=control
    )
    assert resp.json() == {"jobs": []}
    resp = await client.get(
        "/v1/fine_tuning/jobs", params={"status": "NOPE"}, headers=control
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"
    resp = await client.get(f"/v1/fine_tuning/jobs/{job['id']}", headers=control)
    assert resp.status_code == 200
    assert resp.json()["id"] == job["id"]
    resp = await client.get(f"/v1/fine_tuning/jobs/{uuid.uuid4()}", headers=control)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "training_job_not_found"

    # cancel a QUEUED job -> CANCELLED immediately; cancelling again -> 409
    resp = await client.post(
        f"/v1/fine_tuning/jobs/{job['id']}/cancel", headers=control
    )
    assert resp.status_code == 200, resp.text
    cancelled = resp.json()
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["error"] == "cancelled"
    assert cancelled["finished_at"] is not None
    assert cancelled["cancel_requested"] is True
    resp = await client.post(
        f"/v1/fine_tuning/jobs/{job['id']}/cancel", headers=control
    )
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "job_not_cancellable"
    resp = await client.post(
        f"/v1/fine_tuning/jobs/{uuid.uuid4()}/cancel", headers=control
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "training_job_not_found"

    # inference-only keys cannot submit, list or cancel jobs
    resp = await client.get("/v1/fine_tuning/jobs", headers=infer)
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"
    resp = await client.post("/v1/fine_tuning/jobs", json=body, headers=infer)
    assert resp.status_code == 403
    resp = await client.post(
        f"/v1/fine_tuning/jobs/{job2['id']}/cancel", headers=infer
    )
    assert resp.status_code == 403

    events = await client.db.list_audit_events(uuid.UUID(tenant["id"]))
    actions = [e["action"] for e in events]
    assert "training_job.create" in actions
    assert "training_job.cancel" in actions
    cancel_event = next(e for e in events if e["action"] == "training_job.cancel")
    assert cancel_event["metadata"]["outcome"] == "cancelled"


async def test_fine_tuning_job_isolation_and_admin_view(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant_a = await _create_tenant_api(client, admin_headers, name="jobs-a")
    tenant_b = await _create_tenant_api(client, admin_headers, name="jobs-b")
    ctrl_a = await _key_api(client, admin_headers, tenant_a["id"], ["control"])
    ctrl_b = await _key_api(client, admin_headers, tenant_b["id"], ["control"])

    ds_a = await _upload_ok(client, ctrl_a, name="ds-a")
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-a", "dataset_id": ds_a["id"]},
        headers=ctrl_a,
    )
    assert resp.status_code == 201, resp.text
    job_a = resp.json()

    # B cannot use A's dataset
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-b", "dataset_id": ds_a["id"]},
        headers=ctrl_b,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "dataset_not_found"

    ds_b = await _upload_ok(client, ctrl_b, name="ds-b")
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-b", "dataset_id": ds_b["id"]},
        headers=ctrl_b,
    )
    assert resp.status_code == 201, resp.text
    job_b = resp.json()

    # dataset lists are tenant-scoped
    resp = await client.get("/v1/datasets", headers=ctrl_b)
    assert [d["id"] for d in resp.json()["datasets"]] == [ds_b["id"]]

    # B cannot read or cancel A's job
    resp = await client.get(f"/v1/fine_tuning/jobs/{job_a['id']}", headers=ctrl_b)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "training_job_not_found"
    resp = await client.post(
        f"/v1/fine_tuning/jobs/{job_a['id']}/cancel", headers=ctrl_b
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "training_job_not_found"

    # lists only show the caller's tenant
    resp = await client.get("/v1/fine_tuning/jobs", headers=ctrl_b)
    assert [j["id"] for j in resp.json()["jobs"]] == [job_b["id"]]

    # admin sees all jobs with tenant names and can filter
    resp = await client.get("/admin/jobs", headers=admin_headers)
    assert resp.status_code == 200
    rows = resp.json()["jobs"]
    assert {r["id"] for r in rows} == {job_a["id"], job_b["id"]}
    assert {r["tenant_name"] for r in rows} == {"jobs-a", "jobs-b"}

    resp = await client.get(
        "/admin/jobs", params={"tenant_id": tenant_a["id"]}, headers=admin_headers
    )
    assert [r["id"] for r in resp.json()["jobs"]] == [job_a["id"]]

    resp = await client.get(
        "/admin/jobs", params={"status": "QUEUED"}, headers=admin_headers
    )
    assert {r["id"] for r in resp.json()["jobs"]} == {job_a["id"], job_b["id"]}

    resp = await client.get(
        "/admin/jobs", params={"status": "weird"}, headers=admin_headers
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_request"

    # control keys cannot use the admin endpoint
    resp = await client.get("/admin/jobs", headers=ctrl_a)
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "insufficient_scope"


async def test_metrics_include_training_gauges(
    client: httpx.AsyncClient, admin_headers: dict[str, str]
):
    tenant = await _create_tenant_api(client, admin_headers)
    control = await _key_api(client, admin_headers, tenant["id"], ["control"])
    dataset = await _upload_ok(client, control, name="metrics-ds")
    resp = await client.post(
        "/v1/fine_tuning/jobs",
        json={"adapter_name": "lora-m", "dataset_id": dataset["id"]},
        headers=control,
    )
    assert resp.status_code == 201, resp.text

    resp = await client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "loraserve_training_jobs" in text
    assert 'loraserve_training_jobs{status="QUEUED"}' in text
    assert "loraserve_training_worker_heartbeat_lag_seconds" in text


# ------------------------------------------------------ evaluation/activation
async def test_activation_requires_passing_evaluation(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    db,
    monkeypatch,
):
    tenant = await _create_tenant_api(client, admin_headers, name="eval-tenant")
    control = await _key_api(client, admin_headers, tenant["id"], ["control"])
    dataset = await _upload_ok(client, control, name="eval-ds")
    resp = await client.post(
        "/v1/adapters",
        json={"name": "gate-lora", "artifact_path": "paths/gate-lora"},
        headers=control,
    )
    assert resp.status_code == 201, resp.text
    adapter = resp.json()

    # no evaluation yet -> cannot activate
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "evaluation_not_passed"

    monkeypatch.setattr(api_module, "TrainingWorker", StubTrainingWorker)
    StubTrainingWorker.mode = "fail"
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=control,
    )
    assert resp.status_code == 201, resp.text
    failed_run = resp.json()
    assert failed_run["adapter_id"] == adapter["id"]
    assert failed_run["passed"] is False
    assert failed_run["metrics"]["score"] == pytest.approx(0.1)
    resp = await client.get(f"/v1/adapters/{adapter['id']}", headers=control)
    assert resp.json()["status"] == "REJECTED"
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "evaluation_not_passed"

    # a passing evaluation makes the adapter activatable
    StubTrainingWorker.mode = "pass"
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=control,
    )
    assert resp.status_code == 201, resp.text
    passed_run = resp.json()
    assert passed_run["passed"] is True
    assert passed_run["metrics"]["score"] == pytest.approx(0.9)
    resp = await client.get(f"/v1/adapters/{adapter['id']}", headers=control)
    assert resp.json()["status"] == "ACTIVE"
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "ACTIVE"

    resp = await client.get(
        f"/v1/adapters/{adapter['id']}/evaluations", headers=control
    )
    assert resp.status_code == 200
    runs = resp.json()["evaluations"]
    assert len(runs) == 2
    assert [r["passed"] for r in runs] == [True, False]

    # a later failing evaluation revokes the passing gate
    StubTrainingWorker.mode = "fail"
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=control,
    )
    assert resp.status_code == 201
    resp = await client.post(f"/v1/adapters/{adapter['id']}/activate", headers=control)
    assert resp.status_code == 409
    assert resp.json()["error"]["code"] == "evaluation_not_passed"

    events = await db.list_audit_events(uuid.UUID(tenant["id"]))
    evaluate_events = [e for e in events if e["action"] == "adapter.evaluate"]
    assert len(evaluate_events) == 3
    assert evaluate_events[-1]["metadata"]["dataset_id"] == dataset["id"]
    assert evaluate_events[-1]["metadata"]["passed"] is False

    # the stub replaced the real worker; restore explicitly for other tests
    StubTrainingWorker.mode = "pass"


async def test_evaluate_endpoint_errors(
    client: httpx.AsyncClient,
    admin_headers: dict[str, str],
    monkeypatch,
):
    tenant_a = await _create_tenant_api(client, admin_headers, name="ev-a")
    tenant_b = await _create_tenant_api(client, admin_headers, name="ev-b")
    ctrl_a = await _key_api(client, admin_headers, tenant_a["id"], ["control"])
    ctrl_b = await _key_api(client, admin_headers, tenant_b["id"], ["control"])
    dataset = await _upload_ok(client, ctrl_a, name="ev-ds")
    resp = await client.post(
        "/v1/adapters",
        json={"name": "ev-lora", "artifact_path": "paths/ev-lora"},
        headers=ctrl_a,
    )
    assert resp.status_code == 201, resp.text
    adapter = resp.json()

    monkeypatch.setattr(api_module, "TrainingWorker", StubTrainingWorker)

    # unknown dataset
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": str(uuid.uuid4())},
        headers=ctrl_a,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "dataset_not_found"

    # missing adapter / other tenant's adapter
    resp = await client.post(
        f"/v1/adapters/{uuid.uuid4()}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=ctrl_a,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "adapter_not_found"
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=ctrl_b,
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "adapter_not_found"

    # worker failure -> 500 evaluation_failed
    StubTrainingWorker.mode = "error"
    resp = await client.post(
        f"/v1/adapters/{adapter['id']}/evaluate",
        json={"dataset_id": dataset["id"]},
        headers=ctrl_a,
    )
    assert resp.status_code == 500, resp.text
    body = resp.json()["error"]
    assert body["code"] == "evaluation_failed"
    assert body["type"] == "server_error"
    StubTrainingWorker.mode = "pass"


# ------------------------------------------------------------------ db layer
async def test_db_training_job_claim_and_fencing(db, tmp_path):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    job, created = await _job(db, tenant, dataset)
    assert created is True

    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=3)
    assert claimed is not None
    assert claimed["id"] == job["id"]
    assert claimed["status"] == "RUNNING"
    assert claimed["attempts"] == 1
    assert claimed["started_at"] is not None
    assert claimed["heartbeat_at"] is not None
    assert await db.claim_training_job(lease_seconds=30, max_attempts=3) is None

    lag = await db.training_heartbeat_lag_seconds()
    assert lag is not None
    assert 0.0 <= lag < 5.0

    assert await db.heartbeat_training_job(job["id"], 1) is True
    assert await db.heartbeat_training_job(job["id"], 2) is False
    assert await db.is_training_cancel_requested(job["id"], 1) is False
    assert await db.is_training_cancel_requested(job["id"], 2) is True

    await db.update_training_progress(job["id"], 0.5, 1)
    await db.update_training_progress(job["id"], 7.0, 1)  # clamped
    row = await db.get_training_job(tenant["id"], job["id"])
    assert row is not None
    assert row["progress"] == pytest.approx(1.0)

    # attempt-guarded CAS finish
    assert (
        await db.finish_training_job(job["id"], status="SUCCEEDED", expected_attempts=2)
        is None
    )
    done = await db.finish_training_job(
        job["id"], status="SUCCEEDED", expected_attempts=1
    )
    assert done is not None
    assert done["status"] == "SUCCEEDED"
    assert done["progress"] == pytest.approx(1.0)
    assert done["finished_at"] is not None
    # terminal jobs cannot be cancelled or refreshed
    _, outcome = await db.request_cancel_training_job(tenant["id"], job["id"])
    assert outcome == "terminal"
    assert await db.heartbeat_training_job(job["id"], 1) is False
    assert await db.count_training_jobs_by_status() == {"SUCCEEDED": 1}
    assert await db.training_heartbeat_lag_seconds() is None


async def test_db_training_job_recovery_and_retries(db, tmp_path):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)

    async def _make_stale(job_id) -> None:
        async with db.connection() as conn:
            await conn.execute(
                "UPDATE training_jobs SET heartbeat_at = now() - interval '1 hour' "
                "WHERE id = %s",
                (job_id,),
            )

    # stale RUNNING job is requeued for another attempt
    job1, _ = await _job(db, tenant, dataset, adapter_name="lora-r1")
    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=3)
    assert claimed is not None and claimed["id"] == job1["id"]
    await _make_stale(job1["id"])
    recovered = await db.recover_stale_training_jobs(
        lease_seconds=30, max_attempts=3
    )
    assert [r["id"] for r in recovered] == [job1["id"]]
    assert recovered[0]["status"] == "QUEUED"
    assert recovered[0]["heartbeat_at"] is None
    assert recovered[0]["attempts"] == 1
    reclaimed = await db.claim_training_job(lease_seconds=30, max_attempts=3)
    assert reclaimed is not None
    assert reclaimed["attempts"] == 2
    assert reclaimed["status"] == "RUNNING"

    # a stale job that asked for cancellation is finalized CANCELLED
    row, outcome = await db.request_cancel_training_job(tenant["id"], job1["id"])
    assert outcome == "cancel_requested"
    assert row is not None and row["cancel_requested"] is True
    await _make_stale(job1["id"])
    recovered = await db.recover_stale_training_jobs(
        lease_seconds=30, max_attempts=3
    )
    assert recovered[0]["status"] == "CANCELLED"
    assert recovered[0]["error"] == "cancelled"
    assert recovered[0]["finished_at"] is not None

    # a stale job at max attempts becomes FAILED with a clear error
    job2, _ = await _job(db, tenant, dataset, adapter_name="lora-r2")
    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=1)
    assert claimed is not None and claimed["id"] == job2["id"]
    await _make_stale(job2["id"])
    recovered = await db.recover_stale_training_jobs(
        lease_seconds=30, max_attempts=1
    )
    assert recovered[0]["status"] == "FAILED"
    assert recovered[0]["error"] == "lease expired after max attempts"
    assert recovered[0]["finished_at"] is not None
    assert await db.claim_training_job(lease_seconds=30, max_attempts=1) is None

    # fail_training_attempt requeues until max_attempts, then fails
    job3, _ = await _job(db, tenant, dataset, adapter_name="lora-r3")
    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=2)
    assert claimed is not None and claimed["id"] == job3["id"]
    await db.update_training_progress(job3["id"], 0.6, 1)
    assert (
        await db.fail_training_attempt(
            job3["id"], error="boom", max_attempts=2, expected_attempts=9
        )
        is None
    )
    requeued = await db.fail_training_attempt(
        job3["id"], error="boom", max_attempts=2, expected_attempts=1
    )
    assert requeued is not None
    assert requeued["status"] == "QUEUED"
    assert requeued["error"] == "boom"
    assert requeued["progress"] == pytest.approx(0.0)
    assert requeued["finished_at"] is None
    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=2)
    assert claimed is not None
    assert claimed["attempts"] == 2
    assert claimed["error"] is None
    failed = await db.fail_training_attempt(
        job3["id"], error="boom2", max_attempts=2, expected_attempts=2
    )
    assert failed is not None
    assert failed["status"] == "FAILED"
    assert failed["error"] == "boom2"
    assert failed["finished_at"] is not None

    # cancel_requested wins over a failing attempt
    job4, _ = await _job(db, tenant, dataset, adapter_name="lora-r4")
    claimed = await db.claim_training_job(lease_seconds=30, max_attempts=1)
    assert claimed is not None and claimed["id"] == job4["id"]
    await db.request_cancel_training_job(tenant["id"], job4["id"])
    cancelled = await db.fail_training_attempt(
        job4["id"], error="ignored", max_attempts=1, expected_attempts=1
    )
    assert cancelled is not None
    assert cancelled["status"] == "CANCELLED"
    assert cancelled["error"] == "cancelled"

    counts = await db.count_training_jobs_by_status()
    assert counts == {"CANCELLED": 2, "FAILED": 2}


async def test_db_training_job_idempotency(db, tmp_path):
    tenant_a = await _tenant(db)
    tenant_b = await _tenant(db)
    dataset_a = await _dataset(db, tenant_a, tmp_path)
    dataset_b = await _dataset(db, tenant_b, tmp_path)

    job_a, created = await _job(db, tenant_a, dataset_a, client_token="tok-1")
    assert created is True
    again, created = await _job(db, tenant_a, dataset_a, client_token="tok-1")
    assert created is False
    assert again["id"] == job_a["id"]

    other, created = await _job(db, tenant_a, dataset_a, client_token="tok-2")
    assert created is True
    assert other["id"] != job_a["id"]

    # tokens are scoped per tenant
    job_b, created = await _job(db, tenant_b, dataset_b, client_token="tok-1")
    assert created is True
    assert job_b["id"] != job_a["id"]


# -------------------------------------------------------------- training worker
async def test_training_worker_success_creates_adapter_and_eval(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    job, _ = await _job(db, tenant, dataset, hyperparams={"rank": 4, "epochs": 1})

    worker = _make_worker(db, settings, scripts)
    finished = await worker.run_once()
    assert finished is not None
    assert finished["status"] == "SUCCEEDED"

    row = await db.get_training_job(tenant["id"], job["id"])
    assert row is not None
    assert row["status"] == "SUCCEEDED"
    assert row["attempts"] == 1
    assert row["progress"] == pytest.approx(1.0)
    assert row["finished_at"] is not None
    metrics = row["metrics"]
    assert metrics["passed"] is True
    assert metrics["score"] == pytest.approx(0.9)
    assert metrics["train_loss"] == pytest.approx(0.5)
    adapter_id = row["result_adapter_id"]
    assert adapter_id is not None
    assert row["adapter_id"] == adapter_id
    assert metrics["adapter_id"] == str(adapter_id)

    adapter = await db.get_adapter(tenant["id"], adapter_id)
    assert adapter is not None
    assert adapter["status"] == "ACTIVE"
    assert adapter["name"] == "lora-1"
    assert adapter["base_model"] == "base-model"
    assert adapter["rank"] == 4
    adapter_dir = Path(adapter["artifact_path"])
    assert (adapter_dir / "adapter_config.json").exists()
    assert (adapter_dir / "metrics.json").exists()

    runs = await db.list_eval_runs(tenant["id"], adapter_id)
    assert len(runs) == 1
    assert runs[0]["passed"] is True
    assert runs[0]["metrics"]["score"] == pytest.approx(0.9)
    assert runs[0]["metrics"]["eval_loss"] == pytest.approx(0.1)
    assert runs[0]["dataset_path"] == dataset["storage_path"]

    run_dir = Path(settings.training_runs_dir).resolve() / (
        f"job-{job['id']}-attempt-1"
    )
    assert (run_dir / "train.log").read_text(encoding="utf-8").strip() == "train-done"
    assert (run_dir / "eval.log").exists()
    assert (run_dir / "train_spec.json").exists()
    assert (run_dir / "eval_spec.json").exists()

    # the queue is empty now
    assert await worker.run_once() is None


async def test_training_worker_failed_eval_rejects_adapter(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    job, _ = await _job(db, tenant, dataset)

    worker = _make_worker(db, settings, scripts, eval_="eval_fail")
    finished = await worker.run_once()
    assert finished is not None
    assert finished["status"] == "SUCCEEDED"
    assert finished["metrics"]["passed"] is False
    assert finished["metrics"]["score"] == pytest.approx(0.1)

    row = await db.get_training_job(tenant["id"], job["id"])
    assert row is not None
    adapter = await db.get_adapter(tenant["id"], row["result_adapter_id"])
    assert adapter is not None
    assert adapter["status"] == "REJECTED"
    runs = await db.list_eval_runs(tenant["id"], adapter["id"])
    assert len(runs) == 1
    assert runs[0]["passed"] is False
    assert runs[0]["metrics"]["eval_loss"] == pytest.approx(2.3)


async def test_training_worker_retries_and_fails_training_error(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    await _job(
        db, tenant, dataset, hyperparams={"rank": 4, "mode": "fail"}
    )

    worker = _make_worker(db, settings, scripts, max_attempts=2)
    first = await worker.run_once()
    assert first is not None
    assert first["status"] == "QUEUED"
    assert first["attempts"] == 1
    assert first["finished_at"] is None
    assert "training subprocess exited with code 2" in first["error"]
    assert "boom-fail" in first["error"]

    second = await worker.run_once()
    assert second is not None
    assert second["status"] == "FAILED"
    assert second["attempts"] == 2
    assert second["finished_at"] is not None
    assert "training subprocess exited with code 2" in second["error"]
    assert await db.list_adapters(tenant["id"]) == []
    assert await worker.run_once() is None


async def test_training_worker_missing_adapter_artifact_fails(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    await _job(
        db, tenant, dataset, hyperparams={"rank": 4, "mode": "no_adapter"}
    )

    worker = _make_worker(db, settings, scripts, max_attempts=1)
    finished = await worker.run_once()
    assert finished is not None
    assert finished["status"] == "FAILED"
    assert "training produced no PEFT adapter" in finished["error"]
    assert await db.list_adapters(tenant["id"]) == []


async def test_training_worker_eval_crash_fails_job(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    await _job(db, tenant, dataset)

    worker = _make_worker(db, settings, scripts, eval_="eval_crash", max_attempts=1)
    finished = await worker.run_once()
    assert finished is not None
    assert finished["status"] == "FAILED"
    assert "evaluation subprocess exited with code 3" in finished["error"]
    assert "eval-crash" in finished["error"]

    # the adapter was registered but has no evaluation yet
    adapters = await db.list_adapters(tenant["id"])
    assert len(adapters) == 1
    assert adapters[0]["status"] == "PENDING_EVAL"
    assert await db.list_eval_runs(tenant["id"], adapters[0]["id"]) == []


async def test_training_worker_cancel_running_job(db, settings, tmp_path, scripts):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    job, _ = await _job(db, tenant, dataset)

    worker = _make_worker(db, settings, scripts, train="train_slow", max_attempts=1)
    task = asyncio.create_task(worker.run_once())
    try:
        await _wait_running(db, tenant["id"], job["id"])
        row, outcome = await db.request_cancel_training_job(tenant["id"], job["id"])
        assert outcome == "cancel_requested"
        assert row is not None and row["cancel_requested"] is True
        finished = await asyncio.wait_for(task, 20.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert finished is not None
    assert finished["status"] == "CANCELLED"
    assert finished["error"] == "cancelled"
    stored = await db.get_training_job(tenant["id"], job["id"])
    assert stored is not None
    assert stored["status"] == "CANCELLED"
    assert stored["finished_at"] is not None
    assert await db.list_adapters(tenant["id"]) == []


async def test_training_worker_loses_attempt_on_fencing(db, settings, tmp_path, scripts):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    job, _ = await _job(db, tenant, dataset)

    worker = _make_worker(db, settings, scripts, train="train_slow", max_attempts=1)
    task = asyncio.create_task(worker.run_once())
    try:
        await _wait_running(db, tenant["id"], job["id"])
        # Simulate another worker reclaiming the job by bumping the attempt.
        async with db.connection() as conn:
            await conn.execute(
                "UPDATE training_jobs SET attempts = attempts + 1 WHERE id = %s",
                (job["id"],),
            )
        result = await asyncio.wait_for(task, 20.0)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    # The stale worker reports "lost"; it must not touch the new owner's job.
    assert result is None
    stored = await db.get_training_job(tenant["id"], job["id"])
    assert stored is not None
    assert stored["attempts"] == 2
    assert stored["status"] == "RUNNING"
    assert stored["finished_at"] is None
    assert await db.list_adapters(tenant["id"]) == []


async def test_training_worker_evaluate_adapter_manual(
    db, settings, tmp_path, scripts
):
    tenant = await _tenant(db)
    dataset = await _dataset(db, tenant, tmp_path)
    adapter_dir = tmp_path / "manual-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    adapter = await db.create_adapter(
        tenant_id=tenant["id"],
        name="manual-lora",
        base_model="base-model",
        artifact_path=str(adapter_dir),
        rank=8,
    )
    assert adapter is not None
    assert adapter["status"] == "PENDING_EVAL"

    # passing evaluation
    worker = _make_worker(db, settings, scripts)
    run = await worker.evaluate_adapter(adapter, dataset)
    assert run["passed"] is True
    assert run["metrics"]["score"] == pytest.approx(0.9)
    assert run["metrics"]["eval_loss"] == pytest.approx(0.1)
    assert run["adapter_id"] == adapter["id"]
    refreshed = await db.get_adapter(tenant["id"], adapter["id"])
    assert refreshed is not None and refreshed["status"] == "ACTIVE"

    # failing evaluation
    worker = _make_worker(db, settings, scripts, eval_="eval_fail")
    run = await worker.evaluate_adapter(adapter, dataset)
    assert run["passed"] is False
    assert run["metrics"]["score"] == pytest.approx(0.1)
    refreshed = await db.get_adapter(tenant["id"], adapter["id"])
    assert refreshed is not None and refreshed["status"] == "REJECTED"
    runs = await db.list_eval_runs(tenant["id"], adapter["id"])
    assert len(runs) == 2

    # crashing evaluation raises TrainingError
    worker = _make_worker(db, settings, scripts, eval_="eval_crash")
    with pytest.raises(TrainingError, match="eval exited with code 3"):
        await worker.evaluate_adapter(adapter, dataset)

    # missing dataset file raises TrainingError
    Path(dataset["storage_path"]).unlink()
    worker = _make_worker(db, settings, scripts)
    with pytest.raises(TrainingError, match="dataset file is missing"):
        await worker.evaluate_adapter(adapter, dataset)

    # the eval working directories live under training_runs_dir
    runs_dir = Path(settings.training_runs_dir).resolve()
    eval_dirs = list(runs_dir.glob(f"eval-{adapter['id']}-*"))
    assert len(eval_dirs) == 3
