"""Admin/ops CLI for LoraServe (M6).

Run with ``python -m engine.server.cli <command> ...``.  The CLI connects
directly to Postgres and Redis using the same ``LORASERVE_*`` environment
variables as the API server, so it does not need the server process (or a
GPU) to be running.  Output is JSON on stdout; errors are JSON on stderr and
exit status 2.

Commands cover tenant/key/quota lifecycle, usage queries, training job
inspection, quota reconciliation (``reconcile-quotas``), audit log inspection,
health probing and migrations.  CLI mutations (tenant/key/quota/reconcile) are
written to ``audit_events`` with ``actor_key_id = NULL`` and a ``cli.*``
action name so they are distinguishable from API-driven changes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from redis.asyncio import Redis

from engine.server.config import ServerSettings
from engine.server.db import Database
from engine.server.migrate import apply_migrations
from engine.server.quota import QuotaBackendUnavailable, RedisQuota, month_bounds
from engine.server.reconcile import reconcile_month
from engine.server.security import SCOPES, generate_api_key, hash_api_key

JOB_STATUSES = ("QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED")


@dataclass
class CliContext:
    settings: ServerSettings
    db: Database
    redis: Redis
    quota: RedisQuota


def _parse_uuid(value: str, *, name: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"invalid {name}: {value!r}") from exc


def _parse_iso(value: str, *, name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid {name} timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _parse_month(value: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y%m").replace(
            day=1, tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise ValueError(f"invalid --month {value!r}, expected YYYYMM") from exc


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


# --------------------------------------------------------------------- handlers
async def cmd_tenants(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    return {"tenants": await ctx.db.list_tenants(limit=args.limit)}


async def cmd_tenant_create(
    ctx: CliContext, args: argparse.Namespace
) -> dict[str, Any]:
    monthly = (
        args.monthly_tokens
        if args.monthly_tokens is not None
        else ctx.settings.default_monthly_token_limit
    )
    rpm = args.rpm if args.rpm is not None else ctx.settings.default_rpm_limit
    tpm = args.tpm if args.tpm is not None else ctx.settings.default_tpm_limit
    tenant = await ctx.db.create_tenant(
        name=args.name,
        monthly_token_limit=monthly,
        rpm_limit=rpm,
        tpm_limit=tpm,
    )
    await ctx.db.add_audit_event(
        tenant_id=tenant["id"],
        actor_key_id=None,
        action="cli.tenant.create",
        target_type="tenant",
        target_id=str(tenant["id"]),
        metadata={"name": args.name, "monthly_tokens": monthly, "rpm": rpm, "tpm": tpm},
    )
    return {"tenant": tenant}


async def cmd_keys(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = (
        _parse_uuid(args.tenant_id, name="--tenant-id")
        if args.tenant_id
        else None
    )
    return {"keys": await ctx.db.list_api_keys(tenant_id)}


async def cmd_key_create(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _parse_uuid(args.tenant_id, name="--tenant-id")
    scopes = [scope.strip() for scope in args.scopes.split(",") if scope.strip()]
    if not scopes:
        raise ValueError("at least one scope is required (e.g. --scopes inference)")
    unknown = [scope for scope in scopes if scope not in SCOPES]
    if unknown:
        raise ValueError(
            f"unknown scope(s) {', '.join(unknown)}; valid scopes: {', '.join(SCOPES)}"
        )
    if await ctx.db.get_tenant(tenant_id) is None:
        raise LookupError(f"tenant {tenant_id} not found")
    raw_key, prefix = generate_api_key()
    row = await ctx.db.create_api_key(
        tenant_id,
        key_hash=hash_api_key(raw_key, ctx.settings.api_key_pepper),
        key_prefix=prefix,
        scopes=scopes,
    )
    assert row is not None
    await ctx.db.add_audit_event(
        tenant_id=tenant_id,
        actor_key_id=None,
        action="cli.key.create",
        target_type="api_key",
        target_id=str(row["id"]),
        metadata={"key_prefix": prefix, "scopes": scopes},
    )
    # ``key`` is the plaintext (shown once); ``api_key`` is the metadata row.
    return {"api_key": row, "key": raw_key}


async def cmd_key_revoke(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    key_id = _parse_uuid(args.key_id, name="--key-id")
    row = await ctx.db.revoke_api_key(key_id)
    if row is None:
        raise LookupError(f"api key {key_id} not found")
    await ctx.db.add_audit_event(
        tenant_id=row["tenant_id"],
        actor_key_id=None,
        action="cli.key.revoke",
        target_type="api_key",
        target_id=str(key_id),
        metadata={"key_prefix": row["key_prefix"]},
    )
    return {"api_key": row}


async def cmd_quota_set(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = _parse_uuid(args.tenant_id, name="--tenant-id")
    values = {
        "monthly_token_limit": args.monthly_tokens,
        "rpm_limit": args.rpm,
        "tpm_limit": args.tpm,
    }
    provided = {key: value for key, value in values.items() if value is not None}
    if not provided:
        raise ValueError(
            "nothing to update: pass at least one of "
            "--monthly-tokens, --rpm, --tpm"
        )
    row = await ctx.db.set_quotas(tenant_id, **provided)
    if row is None:
        raise LookupError(f"tenant {tenant_id} not found")
    await ctx.db.add_audit_event(
        tenant_id=tenant_id,
        actor_key_id=None,
        action="cli.quota.set",
        target_type="tenant_quota",
        target_id=str(tenant_id),
        metadata=provided,
    )
    return {"quota": row}


async def cmd_usage(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    start = (
        _parse_iso(args.from_, name="--from")
        if args.from_
        else month_bounds(now)[0]
    )
    end = _parse_iso(args.to, name="--to") if args.to else now
    if start > end:
        raise ValueError("--from must not be after --to")
    tenant_id = (
        _parse_uuid(args.tenant_id, name="--tenant-id")
        if args.tenant_id
        else None
    )
    summary = await ctx.db.query_usage(
        start=_iso(start),
        end=_iso(end),
        tenant_id=str(tenant_id) if tenant_id is not None else None,
        group_by=args.group_by,
    )
    return {
        "object": "usage.summary",
        "from": _iso(start),
        "to": _iso(end),
        "group_by": args.group_by,
        "tenant_id": str(tenant_id) if tenant_id is not None else None,
        **summary,
    }


async def cmd_jobs(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = (
        _parse_uuid(args.tenant_id, name="--tenant-id")
        if args.tenant_id
        else None
    )
    jobs = await ctx.db.list_training_jobs(
        tenant_id, status=args.status, limit=args.limit
    )
    return {"jobs": jobs}


async def cmd_reconcile(
    ctx: CliContext, args: argparse.Namespace
) -> dict[str, Any]:
    now = _parse_month(args.month) if args.month else datetime.now(timezone.utc)
    report = await reconcile_month(ctx.db, ctx.quota, now=now, fix=args.fix)
    if args.fix and report.repaired:
        await ctx.db.add_audit_event(
            tenant_id=None,
            actor_key_id=None,
            action="cli.quota.reconcile",
            target_type="quota",
            target_id=report.month,
            metadata={
                "drifted": report.drifted,
                "repaired": report.repaired,
                "tenants": [
                    check.tenant_id
                    for check in report.tenants
                    if check.drift_tokens != 0 and check.fixed
                ],
            },
        )
    return report.to_dict()


async def cmd_audit(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    tenant_id = (
        _parse_uuid(args.tenant_id, name="--tenant-id")
        if args.tenant_id
        else None
    )
    events = await ctx.db.list_audit_events(tenant_id, limit=args.limit)
    return {"events": events}


async def cmd_ping(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    db_ok = True
    try:
        async with ctx.db.connection() as conn:
            await conn.execute("SELECT 1")
    except Exception:  # noqa: BLE001 - health probe reports instead of failing
        db_ok = False
    redis_ok = True
    try:
        await ctx.quota.ping()
    except QuotaBackendUnavailable:
        redis_ok = False
    return {"db": db_ok, "redis": redis_ok}


async def cmd_migrate(ctx: CliContext, args: argparse.Namespace) -> dict[str, Any]:
    applied = apply_migrations(ctx.settings.database_url)
    return {"applied": list(applied)}


Handler = Callable[[CliContext, argparse.Namespace], Awaitable[dict[str, Any]]]
HANDLERS: dict[str, Handler] = {
    "tenants": cmd_tenants,
    "tenant-create": cmd_tenant_create,
    "keys": cmd_keys,
    "key-create": cmd_key_create,
    "key-revoke": cmd_key_revoke,
    "quota-set": cmd_quota_set,
    "usage": cmd_usage,
    "jobs": cmd_jobs,
    "reconcile-quotas": cmd_reconcile,
    "audit": cmd_audit,
    "ping": cmd_ping,
    "migrate": cmd_migrate,
}


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m engine.server.cli",
        description="LoraServe admin/ops CLI (prints JSON).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("tenants", help="list tenants with their quotas")
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(handler=cmd_tenants)

    p = sub.add_parser("tenant-create", help="create a tenant")
    p.add_argument("--name", required=True)
    p.add_argument("--monthly-tokens", type=int, default=None)
    p.add_argument("--rpm", type=int, default=None)
    p.add_argument("--tpm", type=int, default=None)
    p.set_defaults(handler=cmd_tenant_create)

    p = sub.add_parser("keys", help="list API key metadata")
    p.add_argument("--tenant-id", default=None)
    p.set_defaults(handler=cmd_keys)

    p = sub.add_parser("key-create", help="create an API key (plaintext shown once)")
    p.add_argument("--tenant-id", required=True)
    p.add_argument(
        "--scopes",
        default="inference",
        help="comma-separated: " + ",".join(SCOPES),
    )
    p.set_defaults(handler=cmd_key_create)

    p = sub.add_parser("key-revoke", help="revoke an API key")
    p.add_argument("--key-id", required=True)
    p.set_defaults(handler=cmd_key_revoke)

    p = sub.add_parser("quota-set", help="update a tenant's quotas")
    p.add_argument("--tenant-id", required=True)
    p.add_argument("--monthly-tokens", type=int, default=None)
    p.add_argument("--rpm", type=int, default=None)
    p.add_argument("--tpm", type=int, default=None)
    p.set_defaults(handler=cmd_quota_set)

    p = sub.add_parser("usage", help="query usage records")
    p.add_argument("--tenant-id", default=None)
    p.add_argument("--from", dest="from_", default=None, metavar="ISO8601")
    p.add_argument("--to", default=None, metavar="ISO8601")
    p.add_argument("--group-by", choices=("day", "adapter", "tenant"), default="day")
    p.set_defaults(handler=cmd_usage)

    p = sub.add_parser("jobs", help="list training jobs")
    p.add_argument("--tenant-id", default=None)
    p.add_argument("--status", choices=JOB_STATUSES, default=None)
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(handler=cmd_jobs)

    p = sub.add_parser(
        "reconcile-quotas",
        help="audit Redis monthly counters against Postgres and in-flight reservations",
    )
    p.add_argument("--month", default=None, metavar="YYYYMM")
    p.add_argument("--fix", action="store_true", help="repair drifted counters")
    p.set_defaults(handler=cmd_reconcile)

    p = sub.add_parser("audit", help="list audit events (newest first)")
    p.add_argument("--tenant-id", default=None)
    p.add_argument("--limit", type=int, default=100)
    p.set_defaults(handler=cmd_audit)

    p = sub.add_parser("ping", help="probe Postgres and Redis connectivity")
    p.set_defaults(handler=cmd_ping)

    p = sub.add_parser("migrate", help="apply pending SQL migrations")
    p.set_defaults(handler=cmd_migrate)

    return parser


async def run_command(
    ctx: CliContext, args: argparse.Namespace
) -> dict[str, Any]:
    """Run one parsed command against an explicit context (used by tests)."""
    handler = getattr(args, "handler", None) or HANDLERS[args.command]
    return await handler(ctx, args)


async def _run_cli(args: argparse.Namespace) -> dict[str, Any]:
    settings = ServerSettings()
    db = Database(settings.database_url)
    await db.connect()
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    ctx = CliContext(
        settings=settings, db=db, redis=redis, quota=RedisQuota(redis)
    )
    try:
        return await run_command(ctx, args)
    finally:
        try:
            await redis.aclose()
        finally:
            await db.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = asyncio.run(_run_cli(args))
    except (ValueError, LookupError, QuotaBackendUnavailable) as exc:
        print(json.dumps({"error": {"message": str(exc)}}), file=sys.stderr)
        return 2
    if args.command == "key-create":
        print(
            "note: the plaintext API key is shown only once; store it now",
            file=sys.stderr,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
