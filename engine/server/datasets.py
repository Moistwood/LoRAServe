"""Dataset upload validation and storage (M5).

A dataset is a UTF-8 JSON Lines file. Every non-empty line must be a JSON
object; the per-format rules are:

* ``sft`` / ``tool_call``: a non-empty ``messages`` list of
  ``{"role": system|user|assistant, "content": str}`` objects containing at
  least one ``user`` and one ``assistant`` turn (``tool_call`` additionally
  accepts an optional ``tools`` list);
* ``dpo``: non-empty string fields ``prompt``, ``chosen`` and ``rejected``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
DATASET_FORMATS = ("sft", "dpo", "tool_call")
_MESSAGE_ROLES = {"system", "user", "assistant"}


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset is not valid for its declared format."""


def _validate_messages(value: Any, where: str) -> None:
    if not isinstance(value, list) or not value:
        raise DatasetValidationError(f"{where}: 'messages' must be a non-empty list")
    roles: set[str] = set()
    for index, message in enumerate(value):
        if not isinstance(message, dict):
            raise DatasetValidationError(
                f"{where}: message {index} must be an object"
            )
        role = message.get("role")
        if role not in _MESSAGE_ROLES:
            raise DatasetValidationError(
                f"{where}: message {index} role must be one of "
                "system, user, assistant"
            )
        if not isinstance(message.get("content"), str):
            raise DatasetValidationError(
                f"{where}: message {index} content must be a string"
            )
        roles.add(role)
    if "user" not in roles or "assistant" not in roles:
        raise DatasetValidationError(
            f"{where}: 'messages' must contain at least one user and one assistant turn"
        )


def validate_dataset(content: bytes, fmt: str) -> tuple[int, str]:
    """Validate ``content`` as JSONL of format ``fmt``.

    Returns ``(sample_count, sha256_hex)`` or raises
    :class:`DatasetValidationError` with a line-numbered message.
    """
    if fmt not in DATASET_FORMATS:
        raise DatasetValidationError(
            f"unsupported dataset format: {fmt!r} "
            f"(expected one of {', '.join(DATASET_FORMATS)})"
        )
    if not content or not content.strip():
        raise DatasetValidationError("dataset is empty")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError("dataset must be UTF-8 encoded") from exc
    samples = 0
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        where = f"line {lineno}"
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"{where}: invalid JSON ({exc.msg})"
            ) from exc
        if not isinstance(obj, dict):
            raise DatasetValidationError(f"{where}: sample must be a JSON object")
        if fmt in ("sft", "tool_call"):
            _validate_messages(obj.get("messages"), where)
            if (
                fmt == "tool_call"
                and "tools" in obj
                and not isinstance(obj["tools"], list)
            ):
                raise DatasetValidationError(f"{where}: 'tools' must be a list")
        else:
            for key in ("prompt", "chosen", "rejected"):
                if not isinstance(obj.get(key), str) or not obj[key].strip():
                    raise DatasetValidationError(
                        f"{where}: '{key}' must be a non-empty string"
                    )
        samples += 1
    if samples == 0:
        raise DatasetValidationError("dataset contains no samples")
    return samples, hashlib.sha256(content).hexdigest()


def write_dataset_file(directory: Path, dataset_id: str, content: bytes) -> Path:
    """Atomically store raw dataset bytes under ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = (directory / f"{dataset_id}.jsonl").resolve()
    tmp = path.with_name(f".{dataset_id}.jsonl.tmp")
    tmp.write_bytes(content)
    tmp.replace(path)
    return path
