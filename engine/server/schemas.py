"""Pydantic request schemas for the platform API."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_CLIENT_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class TenantCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value


class TenantUpdateRequest(BaseModel):
    status: Literal["active", "suspended"]


class QuotaUpdateRequest(BaseModel):
    monthly_token_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    tpm_limit: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _at_least_one(self) -> QuotaUpdateRequest:
        if (
            self.monthly_token_limit is None
            and self.rpm_limit is None
            and self.tpm_limit is None
        ):
            raise ValueError("at least one quota field must be provided")
        return self


class ApiKeyCreateRequest(BaseModel):
    scopes: list[Literal["inference", "control", "admin"]] = Field(min_length=1)

    @field_validator("scopes")
    @classmethod
    def _dedupe_scopes(cls, value: list[str]) -> list[str]:
        deduped = list(dict.fromkeys(value))
        if not deduped:
            raise ValueError("scopes must not be empty")
        return deduped


class AdapterRegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    base_model: str | None = None
    artifact_path: str = Field(min_length=1, max_length=1024)
    rank: int = Field(default=8, ge=1, le=256)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not _ADAPTER_NAME_RE.match(value):
            raise ValueError(
                "name must start with a letter or digit and contain only "
                "letters, digits, '.', '_' or '-' (max 64 chars)"
            )
        return value

    @field_validator("artifact_path")
    @classmethod
    def _non_blank_path(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("artifact_path must not be blank")
        return value


class ChatMessage(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def _valid_role(cls, value: str) -> str:
        if value not in {"system", "user", "assistant"}:
            raise ValueError("role must be one of 'system', 'user', 'assistant'")
        return value

    @field_validator("content", mode="before")
    @classmethod
    def _text_only(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError(  # noqa: TRY004 - pydantic converts ValueError to a 400
                "content must be a string; multi-part content is not supported"
            )
        return value


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    client_request_id: str | None = None

    @field_validator("stop")
    @classmethod
    def _normalize_stop(cls, value: str | list[str] | None) -> list[str]:
        if value is None:
            return []
        stop = [value] if isinstance(value, str) else list(value)
        if len(stop) > 4:
            raise ValueError("stop accepts at most 4 sequences")
        for item in stop:
            if not isinstance(item, str):
                raise TypeError("stop sequences must be strings")
            if not item:
                raise ValueError("stop sequences must not be empty")
            if len(item) > 64:
                raise ValueError("stop sequences must be at most 64 characters")
        return stop

    @field_validator("client_request_id")
    @classmethod
    def _validate_client_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _CLIENT_REQUEST_ID_RE.match(value):
            raise ValueError(
                "client_request_id must be 1-128 characters of "
                "[A-Za-z0-9_.:-]"
            )
        return value

    @field_validator("stream_options")
    @classmethod
    def _validate_stream_options(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        unknown = sorted(set(value) - {"include_usage"})
        if unknown:
            raise ValueError(
                "stream_options only supports 'include_usage'; got "
                + ", ".join(unknown)
            )
        if "include_usage" in value and not isinstance(value["include_usage"], bool):
            raise ValueError("stream_options.include_usage must be a boolean")
        return value

    @model_validator(mode="after")
    def _check_stream_options_requires_stream(self) -> ChatCompletionRequest:
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options is only supported when stream is true")
        return self
