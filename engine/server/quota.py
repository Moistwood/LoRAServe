"""Multi-tenant token quota (M4).

Planned protocol: reserve ``prompt_tokens + max_tokens`` before enqueue with
an atomic Redis Lua script, then settle using actual usage when the request
finishes and refund the difference. See docs/design.md section 4.

TODO(M4): implement reservation, settlement, tenant limits.
"""
