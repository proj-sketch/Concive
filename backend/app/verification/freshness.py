"""Recency & freshness evaluation independent of LLM confidence (Stage 5B)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional, Tuple

from backend.app.models.schemas import EvidenceObject, FreshnessStatus, TimeSensitivity


def _parse_iso(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def evaluate_freshness(
    published_at: Optional[str],
    updated_at: Optional[str],
    time_sensitivity: TimeSensitivity,
    now: Optional[datetime] = None,
) -> Tuple[FreshnessStatus, Optional[float]]:
    if time_sensitivity == TimeSensitivity.STATIC:
        return FreshnessStatus.NOT_TIME_SENSITIVE, None

    dt = _parse_iso(published_at) or _parse_iso(updated_at)
    if dt is None:
        return FreshnessStatus.UNDATED, None

    ref = now or datetime.now(timezone.utc)
    age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)

    if time_sensitivity == TimeSensitivity.LIVE:
        if age_days <= 7:
            return FreshnessStatus.FRESH, round(age_days, 1)
        if age_days <= 30:
            return FreshnessStatus.ACCEPTABLE, round(age_days, 1)
        return FreshnessStatus.STALE, round(age_days, 1)

    if time_sensitivity == TimeSensitivity.CURRENT:
        if age_days <= 60:
            return FreshnessStatus.FRESH, round(age_days, 1)
        if age_days <= 180:
            return FreshnessStatus.ACCEPTABLE, round(age_days, 1)
        return FreshnessStatus.STALE, round(age_days, 1)

    # RECENT
    if age_days <= 180:
        return FreshnessStatus.FRESH, round(age_days, 1)
    if age_days <= 400:
        return FreshnessStatus.ACCEPTABLE, round(age_days, 1)
    return FreshnessStatus.STALE, round(age_days, 1)


def apply_freshness(
    evidence: List[EvidenceObject],
    time_sensitivity: TimeSensitivity,
    now: Optional[datetime] = None,
) -> List[EvidenceObject]:
    for ev in evidence:
        status, age = evaluate_freshness(ev.published_at, ev.updated_at, time_sensitivity, now=now)
        ev.freshness_status = status
        ev.age_days = age
    return evidence
