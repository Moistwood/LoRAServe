"""Monthly token quota reconciliation between Redis and Postgres.

Redis monthly counters are the real-time enforcement point; Postgres
``usage_records`` is the source of truth.  Besides the lazy rebuild performed
by :class:`RedisQuota` on the first request after Redis loses a counter, this
module audits every tenant for a month:

    expected = db_tokens + outstanding_reservations
    drift    = redis_tokens - expected

With ``fix=True`` drifted counters are repaired with a compare-and-set so a
concurrent reserve/settle is never overwritten; callers can re-run the audit
if a repair loses the race (``fixed`` stays ``False`` for that tenant).

The report is plain JSON-serialisable data and is used by the admin CLI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from engine.server.db import Database
from engine.server.quota import RedisQuota, month_bounds, month_key


@dataclass
class TenantQuotaCheck:
    tenant_id: str
    tenant_name: str | None
    redis_tokens: int
    db_tokens: int
    outstanding_tokens: int
    expected_tokens: int
    drift_tokens: int
    fixed: bool = False

    @property
    def consistent(self) -> bool:
        """True when the counter matches the source of truth after this run."""
        return self.drift_tokens == 0 or self.fixed

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["consistent"] = self.consistent
        return data


@dataclass
class ReconcileReport:
    month: str
    period_start: str
    period_end: str
    fix: bool
    generated_at: str
    checked: int
    drifted: int
    repaired: int
    tenants: list[TenantQuotaCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.drifted == 0 or self.repaired == self.drifted

    def to_dict(self) -> dict[str, Any]:
        return {
            "month": self.month,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "fix": self.fix,
            "generated_at": self.generated_at,
            "ok": self.ok,
            "checked": self.checked,
            "drifted": self.drifted,
            "repaired": self.repaired,
            "tenants": [check.to_dict() for check in self.tenants],
        }


async def reconcile_month(
    db: Database,
    quota: RedisQuota,
    *,
    now: datetime | None = None,
    fix: bool = False,
) -> ReconcileReport:
    """Audit (and optionally repair) monthly token counters for ``now``'s month."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    month = month_key(now)
    start, end = month_bounds(now)

    db_totals = await db.usage_totals_by_tenant(start.isoformat(), end.isoformat())
    redis_totals = await quota.snapshot_monthly_usage(month)
    outstanding_all = await quota.outstanding_reservations()
    outstanding = {
        tenant_id: amount
        for (tenant_id, resv_month), amount in outstanding_all.items()
        if resv_month == month
    }
    tenants = await db.list_tenants(limit=100_000)
    names = {str(tenant["id"]): tenant.get("name") for tenant in tenants}

    tenant_ids = sorted(
        set(names) | set(db_totals) | set(redis_totals) | set(outstanding)
    )
    checks: list[TenantQuotaCheck] = []
    repaired = 0
    for tenant_id in tenant_ids:
        redis_tokens = int(redis_totals.get(tenant_id, 0))
        db_tokens = int(db_totals.get(tenant_id, 0))
        outstanding_tokens = int(outstanding.get(tenant_id, 0))
        expected = db_tokens + outstanding_tokens
        drift = redis_tokens - expected
        fixed = False
        if drift != 0 and fix:
            fixed = await quota.cas_monthly_usage(
                tenant_id, expected=redis_tokens, value=expected, now=now
            )
            if fixed:
                repaired += 1
        checks.append(
            TenantQuotaCheck(
                tenant_id=tenant_id,
                tenant_name=names.get(tenant_id),
                redis_tokens=redis_tokens,
                db_tokens=db_tokens,
                outstanding_tokens=outstanding_tokens,
                expected_tokens=expected,
                drift_tokens=drift,
                fixed=fixed,
            )
        )

    return ReconcileReport(
        month=month,
        period_start=start.isoformat(),
        period_end=end.isoformat(),
        fix=fix,
        generated_at=datetime.now(timezone.utc).isoformat(),
        checked=len(checks),
        drifted=sum(1 for check in checks if check.drift_tokens != 0),
        repaired=repaired,
        tenants=checks,
    )
