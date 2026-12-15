"""OpenAI-style error responses and shared API exceptions."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("loraserve.api")


class APIError(Exception):
    """An error that should be rendered as an OpenAI-style JSON error body."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.headers = headers or {}


class ConflictError(Exception):
    """Raised by DB helpers when a uniqueness constraint is violated."""


def request_id_of(request: Request) -> str:
    return getattr(request.state, "request_id", "") or ""


def error_response(
    request: Request,
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = request_id_of(request)
    payload = {
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
            "request_id": request_id,
        }
    }
    response_headers = {"x-request-id": request_id} if request_id else {}
    if headers:
        response_headers.update(headers)
    return JSONResponse(payload, status_code=status_code, headers=response_headers)


def install_error_handlers(app: FastAPI) -> None:
    """Register handlers so every error uses the ``{"error": ...}`` envelope."""

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        return error_response(
            request,
            exc.status_code,
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            headers=dict(exc.headers),
        )

    @app.exception_handler(ConflictError)
    async def conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
        return error_response(
            request, 409, str(exc), error_type="invalid_request_error", code="conflict"
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        msg = first.get("msg", "invalid request")
        detail = f"{loc}: {msg}" if loc else msg
        return error_response(
            request,
            400,
            f"invalid request body ({detail})",
            error_type="invalid_request_error",
            code="invalid_request",
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        if exc.status_code == 404:
            code = "not_found"
        elif exc.status_code == 405:
            code = "method_not_allowed"
        else:
            code = "http_error"
        return error_response(
            request,
            exc.status_code,
            message,
            error_type="invalid_request_error",
            code=code,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception(
            "unhandled error request_id=%s path=%s", request_id_of(request), request.url.path
        )
        return error_response(
            request,
            500,
            "internal server error",
            error_type="server_error",
            code="internal_error",
        )
