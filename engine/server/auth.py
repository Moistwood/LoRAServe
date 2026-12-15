"""Bearer API key authentication and scope checks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from fastapi import Depends, Request

from engine.server.errors import APIError
from engine.server.security import hash_api_key

_AUTH_HEADERS = {"WWW-Authenticate": "Bearer"}


@dataclass(frozen=True)
class AuthContext:
    tenant_id: uuid.UUID
    key_id: uuid.UUID
    scopes: frozenset[str]
    key_prefix: str


def _extract_bearer(request: Request) -> str:
    header = request.headers.get("authorization")
    if not header:
        raise APIError(
            401,
            "missing Authorization header",
            error_type="authentication_error",
            code="invalid_api_key",
            headers=dict(_AUTH_HEADERS),
        )
    scheme, _, token = header.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise APIError(
            401,
            "Authorization header must use the Bearer scheme",
            error_type="authentication_error",
            code="invalid_api_key",
            headers=dict(_AUTH_HEADERS),
        )
    return token


async def authenticate(request: Request) -> AuthContext:
    """Resolve the bearer key to an active tenant + key context.

    Never leaks whether the key, its status or the tenant caused the failure.
    """
    settings = request.app.state.settings
    db = request.app.state.db
    raw_key = _extract_bearer(request)
    row = await db.find_api_key_for_auth(hash_api_key(raw_key, settings.api_key_pepper))
    if row is None or row["key_status"] != "active":
        raise APIError(
            401,
            "invalid API key",
            error_type="authentication_error",
            code="invalid_api_key",
            headers=dict(_AUTH_HEADERS),
        )
    if row["tenant_status"] != "active":
        raise APIError(
            403,
            "tenant is suspended",
            error_type="permission_error",
            code="tenant_suspended",
        )
    ctx = AuthContext(
        tenant_id=row["tenant_id"],
        key_id=row["key_id"],
        scopes=frozenset(row["scopes"]),
        key_prefix=row["key_prefix"],
    )
    await db.touch_api_key(ctx.key_id)
    request.state.tenant_id = str(ctx.tenant_id)
    return ctx


def require_scope(scope: str):
    """FastAPI dependency requiring a specific scope on an active API key."""

    async def dependency(
        request: Request, ctx: AuthContext = Depends(authenticate)
    ) -> AuthContext:
        if scope not in ctx.scopes:
            raise APIError(
                403,
                f"API key lacks required scope: {scope}",
                error_type="permission_error",
                code="insufficient_scope",
            )
        return ctx

    return dependency
