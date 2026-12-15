"""Chat prompt rendering helpers shared by the API layer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _extract_ids(encoded: Any) -> list[int]:
    """Normalise tokenizer output (list / tensor / BatchEncoding) to ``list[int]``."""
    if isinstance(encoded, Mapping):
        encoded = encoded.get("input_ids", [])
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not encoded:
        return []
    if isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(token) for token in encoded]


def _fallback_text(messages: list[dict[str, str]]) -> str:
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    lines.append("assistant:")
    return "\n".join(lines)


def encode_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Render a chat transcript with the tokenizer's template and return token ids.

    Raises ``ValueError`` if the prompt cannot be rendered or encodes to nothing.
    """
    apply_template = getattr(tokenizer, "apply_chat_template", None)
    if not messages:
        raise ValueError("messages must not be empty")
    if callable(apply_template):
        text: str | None = None
        try:
            templated = apply_template(
                messages, tokenize=True, add_generation_prompt=True
            )
        except TypeError:
            text = apply_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            ids = _extract_ids(templated)
            if ids:
                return ids
        if text is None:
            text = apply_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    else:
        text = _fallback_text(messages)

    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        ids = _extract_ids(encode(text))
    else:
        encoded = tokenizer(text, add_special_tokens=False)
        ids = _extract_ids(encoded)
    if not ids:
        raise ValueError("prompt encoded to zero tokens")
    return ids


def decode_tokens(tokenizer: Any, token_ids: list[int]) -> str:
    """Decode generated ids, skipping special tokens."""
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise ValueError("tokenizer does not support decode")  # noqa: TRY004
    text = decode(token_ids, skip_special_tokens=True)
    return text if isinstance(text, str) else str(text)
