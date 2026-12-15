"""Bootstrap the first tenant and admin API key.

Usage::

    python -m engine.server.bootstrap [--tenant-name admin] [--scopes admin,control,inference]

The raw key is printed once and never stored in plaintext. Safe to re-run: an
existing tenant with the same name is reused and a fresh key is issued.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from engine.server.config import ServerSettings
from engine.server.db import Database
from engine.server.migrate import apply_migrations
from engine.server.security import SCOPES, generate_api_key, hash_api_key

DEFAULT_TENANT_NAME = "admin"


async def bootstrap(
    settings: ServerSettings,
    tenant_name: str = DEFAULT_TENANT_NAME,
    scopes: list[str] | None = None,
) -> tuple[uuid.UUID, uuid.UUID, str]:
    """Ensure the tenant exists and issue a new API key.

    Returns ``(tenant_id, key_id, raw_key)``. The caller must show ``raw_key``
    to the user once; only its hash is persisted.
    """
    scopes = list(scopes) if scopes is not None else list(SCOPES)
    invalid = sorted(set(scopes) - set(SCOPES))
    if invalid:
        raise ValueError(f"unknown scopes: {', '.join(invalid)}")

    database = Database(settings.database_url, min_size=1, max_size=2)
    await database.connect()
    try:
        tenants = await database.list_tenants(limit=1000)
        tenant = next((row for row in tenants if row["name"] == tenant_name), None)
        if tenant is None:
            tenant = await database.create_tenant(
                name=tenant_name,
                monthly_token_limit=settings.default_monthly_token_limit,
                rpm_limit=settings.default_rpm_limit,
                tpm_limit=settings.default_tpm_limit,
            )
        raw_key, prefix = generate_api_key()
        key = await database.create_api_key(
            tenant["id"],
            key_hash=hash_api_key(raw_key, settings.api_key_pepper),
            key_prefix=prefix,
            scopes=scopes,
        )
        if key is None:  # pragma: no cover - tenant was created just above
            raise RuntimeError(f"could not create API key for tenant {tenant_name}")
        await database.add_audit_event(
            tenant_id=tenant["id"],
            actor_key_id=None,
            action="api_key.bootstrap",
            target_type="api_key",
            target_id=str(key["id"]),
            metadata={"scopes": scopes},
        )
        return tenant["id"], key["id"], raw_key
    finally:
        await database.close()


def main(argv: list[str] | None = None) -> int:
    # psycopg's async driver cannot run on Windows' default ProactorEventLoop.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    parser = argparse.ArgumentParser(prog="python -m engine.server.bootstrap")
    parser.add_argument(
        "--tenant-name",
        default=DEFAULT_TENANT_NAME,
        help=f"tenant name to reuse or create (default: {DEFAULT_TENANT_NAME})",
    )
    parser.add_argument(
        "--scopes",
        default=",".join(SCOPES),
        help=f"comma-separated scopes, subset of {','.join(SCOPES)}",
    )
    parser.add_argument(
        "--skip-migrate",
        action="store_true",
        help="do not apply pending SQL migrations first",
    )
    args = parser.parse_args(argv)

    scopes = [scope.strip() for scope in args.scopes.split(",") if scope.strip()]
    invalid = sorted(set(scopes) - set(SCOPES))
    if invalid or not scopes:
        parser.error(
            f"invalid --scopes {args.scopes!r}; choose from {', '.join(SCOPES)}"
        )

    settings = ServerSettings()
    if not args.skip_migrate:
        applied = apply_migrations(settings.database_url)
        print(
            f"applied {len(applied)} migration(s): "
            f"{', '.join(applied) if applied else 'none'}"
        )
    tenant_id, key_id, raw_key = asyncio.run(
        bootstrap(settings, args.tenant_name, scopes)
    )
    print("tenant:  ", tenant_id)
    print("key id:  ", key_id)
    print("scopes:  ", ", ".join(scopes))
    print("api key: ", raw_key)
    print("Save this key now; it cannot be recovered later.")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
