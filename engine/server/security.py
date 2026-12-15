"""API key generation and hashing.

Keys look like ``ls_<12 hex prefix>.<secret>``.  Only a SHA-256 hash (peppered)
is stored; the plaintext is returned once at creation time.
"""

from __future__ import annotations

import hashlib
import secrets

SCOPES: tuple[str, ...] = ("inference", "control", "admin")
KEY_PREFIX_MARKER = "ls_"


def generate_api_key() -> tuple[str, str]:
    """Return ``(full_key, key_prefix)``; ``full_key`` is shown to the user once."""
    prefix = secrets.token_hex(6)
    secret = secrets.token_urlsafe(24)
    return f"{KEY_PREFIX_MARKER}{prefix}.{secret}", f"{KEY_PREFIX_MARKER}{prefix}"


def parse_api_key(raw_key: str) -> tuple[str, str] | None:
    """Split a key into ``(prefix, secret)`` or return ``None`` if malformed."""
    if not raw_key.startswith(KEY_PREFIX_MARKER):
        return None
    prefix, sep, secret = raw_key[len(KEY_PREFIX_MARKER) :].partition(".")
    if not sep or not prefix or not secret:
        return None
    return prefix, secret


def hash_api_key(raw_key: str, pepper: str) -> str:
    """Stable hash stored in ``api_keys.key_hash``."""
    return hashlib.sha256(f"{pepper}:{raw_key}".encode()).hexdigest()
