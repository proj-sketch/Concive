"""Stage 5E: Claim-level verification, abstention logic, and evidence-based confidence grading."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

from backend.app.models.schemas import (
    ClaimVerification,
    ConfidenceLevel,
    ContradictionItem,
    EvidenceObject,
    FreshnessStatus,
    QueryAnalysis,
    SubQuery,
    TimeSensitivity,
    VerificationReport,
    VerificationStatus,
    utc_now_iso,
)
from backend.app.verification.claim_extractor import extract_confirmation_signal
from backend.app.verification.contradiction_detector import detect_contradictions
from backend.app.verification.freshness import apply_freshness
from backend.app.verification.source_ranker import compute_relevance, rank_evidence

_COMMON_QUERY_WORDS = {
    "who", "what", "when", "where", "which", "whom", "why", "how", "the", "and", "for",
    "with", "from", "current", "currently", "latest", "recent", "official", "officially",
    "confirmed", "ceo", "cfo", "cto", "president", "captain", "coach", "head", "team",
    "next", "match", "game", "schedule", "fixture", "release", "stable", "version",
    "new", "about", "find", "tell", "compare", "india", "indian", "against", "announced",
    "gpu", "architecture", "company", "tournament", "python", "microsoft", "nvidia", "icc",
    "t20", "t20i", "odi", "test", "cricket", "speed", "light", "vacuum",
}


def _extract_anchor_tokens(query: str) -> List[str]:
    """Identify specific rare/proper-noun entity tokens that evidence MUST match."""
    anchors: List[str] = []
    for m in re.finditer(r"\b([A-Za-z0-9][A-Za-z0-9._-]{3,})\b", query or ""):
        tok = m.group(1)
        tl = tok.lower()
        if tl in _COMMON_QUERY_WORDS:
            continue
        # Treat tokens with digits, mixed inner caps (e.g. OpenAI / ZxqNonexistentCorp99), or rare length>=10 as anchors
        has_digits = any(ch.isdigit() for ch in tok) and not re.match(r"^20\d{2}$", tok)
        has_inner_cap = any(ch.isupper() for ch in tok[1:])
        if has_digits or has_inner_cap:
            anchors.append(tl)
    return list(dict.fromkeys(anchors))


def _matches_anchors(ev: EvidenceObject, anchors: List[str]) -> bool:
    if not anchors:
        return True
    hay = f"{ev.source_title} {ev.supporting_passage} {ev.domain}".lower()
    return all(a in hay for a in anchors)


def _ev_matches_subquery(ev: EvidenceObject, sq: SubQuery) -> bool:
    if ev.subquery_id and ev.subquery_id == sq.id and ev.relevance_score >= 0.2:
        return True
    return compute_relevance(ev, sq.search_query or sq.question) >= 0.35


def _claim_freshness(evs: List[EvidenceObject], ts: TimeSensitivity) -> FreshnessStatus:
    if ts == TimeSensitivity.STATIC:
        return FreshnessStatus.NOT_TIME_SENSITIVE
    if not evs:
        return FreshnessStatus.UNDATED
    statuses = [e.freshness_status for e in evs]
    if FreshnessStatus.FRESH in statuses:
        return FreshnessStatus.FRESH
    if FreshnessStatus.ACCEPTABLE in statuses:
        return FreshnessStatus.ACCEPTABLE
    if all(s == FreshnessStatus.STALE for s in statuses):
        return FreshnessStatus.STALE
    return FreshnessStatus.UNDATED


def _independent_groups(evs: List[EvidenceObject]) -> Set[str]:
    return {e.syndication_group or e.domain or e.id for e in evs}


def validate_evidence(
    evidence: List[EvidenceObject],
    analysis: QueryAnalysis,
    provider_summary: Optional[List[Dict]] = None,
) -> VerificationReport:
    now_iso = utc_now_iso()
    if not evidence:
        return VerificationReport(
            overall_status=VerificationStatus.UNVERIFIED,
            confidence=ConfidenceLevel.INSUFFICIENT,
            reliability_factors={
                "source_authority": 0.0,
                "relevance": 0.0,
                "freshness": "none",
                "independent_sources": 0,
                "claim_coverage": 0.0,
                "contradiction_count": 0,
            },
            claims=[
                ClaimVerification(
                    claim=sq.required_fact or sq.question,
                    subquery=sq.question,
                    subquery_id=sq.id,
                    status=VerificationStatus.UNVERIFIED,
                    reason="No relevant web documents were retrieved.",
                )
                for sq in (analysis.subqueries or [])
            ],
            contradictions=[],
            unverified_claims=[sq.required_fact or sq.question for sq in (analysis.subqueries or [])],
            evidence=[],
            sources_count=0,
            independent_groups=0,
            last_checked=now_iso,
            abstention_recommended=True,
            abstention_reason="Insufficient evidence: no reliable public sources returned results for this query.",
            provider_summary=provider_summary or [],
        )

    ranked = rank_evidence(list(evidence), analysis)
    ranked = apply_freshness(ranked, analysis.time_sensitivity)
    # Re-sort so fresh/acceptable sources precede stale ones on time-sensitive queries!
    if analysis.time_sensitivity != TimeSensitivity.STATIC:
        fresh_weight = {
            FreshnessStatus.FRESH: 0.30,
            FreshnessStatus.ACCEPTABLE: 0.16,
            FreshnessStatus.UNDATED: 0.02,
            FreshnessStatus.STALE: -0.35,
            FreshnessStatus.NOT_TIME_SENSITIVE: 0.0,
        }
        ranked.sort(
            key=lambda e: (
                e.relevance_score >= 0.25,
                e.authority_score * 0.45 + e.relevance_score * 0.35 + fresh_weight.get(e.freshness_status, 0.0),
            ),
            reverse=True,
        )
        # Re-assign E1..EN IDs after final sort so [1] matches the best fresh source!
        for idx, e in enumerate(ranked, start=1):
            e.id = f"E{idx}"

    anchors = _extract_anchor_tokens(analysis.original_query)
    if anchors:
        anchored = [e for e in ranked if _matches_anchors(e, anchors)]
        if not anchored:
            return VerificationReport(
                overall_status=VerificationStatus.UNVERIFIED,
                confidence=ConfidenceLevel.INSUFFICIENT,
                reliability_factors={
                    "source_authority": 0.0,
                    "relevance": 0.0,
                    "freshness": "none",
                    "independent_sources": 0,
                    "claim_coverage": 0.0,
                    "contradiction_count": 0,
                    "missing_entity_anchors": anchors,
                },
                claims=[
                    ClaimVerification(
                        claim=sq.required_fact or sq.question,
                        subquery=sq.question,
                        subquery_id=sq.id,
                        status=VerificationStatus.UNVERIFIED,
                        reason=f"No retrieved source mentioned the requested entity ({', '.join(anchors)}).",
                    )
                    for sq in (analysis.subqueries or [])
                ],
                contradictions=[],
                unverified_claims=[sq.required_fact or sq.question for sq in (analysis.subqueries or [])],
                evidence=[],
                sources_count=0,
                independent_groups=0,
                last_checked=now_iso,
                abstention_recommended=True,
                abstention_reason=f"No reliable public source mentioned '{', '.join(anchors)}'.",
                provider_summary=provider_summary or [],
            )
        ranked = anchored
        for idx, e in enumerate(ranked, start=1):
            e.id = f"E{idx}"

    contradictions = detect_contradictions(ranked, analysis)

    high_contra_ids: Set[str] = {
        eid for c in contradictions if c.severity == "high" for eid in c.evidence_ids
    }
    outdated_contra_ids: Set[str] = {
        eid for c in contradictions if c.dimension == "outdated_vs_current" for eid in c.evidence_ids
    }

    subqueries = analysis.subqueries or [
        SubQuery(
            id="sq1",
            question=analysis.resolved_query,
            search_query=analysis.resolved_query,
            required_fact=analysis.resolved_query,
            time_sensitive=analysis.time_sensitivity != TimeSensitivity.STATIC,
        )
    ]

    claims: List[ClaimVerification] = []
    unverified_list: List[str] = []
    is_volatile = analysis.time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT)

    for sq in subqueries:
        matched = [e for e in ranked if _ev_matches_subquery(e, sq) and e.authority_score >= 0.2]
        ind_groups = _independent_groups(matched)
        best_auth = max((e.authority_score for e in matched), default=0.0)
        freshness = _claim_freshness(matched, analysis.time_sensitivity if sq.time_sensitive else TimeSensitivity.STATIC)
        contra_ids = [e.id for e in matched if e.id in high_contra_ids]

        # Distinguish official confirmed announcements from predictions/tentative reports.
        signals = [extract_confirmation_signal(e) for e in matched]
        is_schedule_sq = any(k in (sq.question + " " + sq.required_fact).lower() for k in ("next", "fixture", "schedule", "match", "opponent", "officially"))
        if any(s == "unconfirmed" for s in signals) and not any(
            s == "confirmed" and e.authority_tier <= 2 for s, e in zip(signals, matched)
        ):
            conf_status = "unconfirmed_or_tentative"
        elif any(s == "confirmed" for s in signals):
            conf_status = "official_confirmed"
        else:
            conf_status = "unknown"

        if not matched:
            status = VerificationStatus.UNVERIFIED
            reason = "No sufficiently relevant and reliable source matched this subquery."
        elif contra_ids and len(ind_groups) >= 1 and any(
            c.severity == "high" and set(c.evidence_ids) & set(contra_ids) for c in contradictions
        ):
            status = VerificationStatus.CONFLICTING
            reason = "Reliable sources disagree on this point; disagreement is preserved."
        elif sq.time_sensitive and freshness == FreshnessStatus.STALE:
            status = VerificationStatus.OUTDATED
            reason = "Retrieved evidence appears outdated for a current/live question."
        elif is_schedule_sq and conf_status == "unconfirmed_or_tentative":
            status = VerificationStatus.PARTIALLY_VERIFIED
            reason = "No officially confirmed upcoming fixture found; do not infer opponent or date from incomplete schedules."
        elif (
            (len(ind_groups) >= 2 and best_auth >= 0.65)
            or (len(ind_groups) >= 1 and best_auth >= 0.90)
        ) and (not sq.time_sensitive or freshness in (FreshnessStatus.FRESH, FreshnessStatus.ACCEPTABLE)):
            status = VerificationStatus.VERIFIED
            reason = (
                f"Supported by {len(ind_groups)} independent source group(s) "
                f"(top authority={best_auth:.2f}, freshness={freshness.value})."
            )
        else:
            status = VerificationStatus.PARTIALLY_VERIFIED
            missing = []
            if len(ind_groups) < 2 and best_auth < 0.90:
                missing.append("limited independent corroboration")
            if sq.time_sensitive and freshness == FreshnessStatus.UNDATED:
                missing.append("missing publication date")
            if any(e.id in outdated_contra_ids for e in matched):
                missing.append("older conflicting source present")
            reason = "Evidence found, but " + (", ".join(missing) if missing else "coverage is incomplete") + "."

        if status in (VerificationStatus.UNVERIFIED, VerificationStatus.OUTDATED):
            unverified_list.append(sq.required_fact or sq.question)

        claims.append(
            ClaimVerification(
                claim=sq.required_fact or sq.question,
                subquery=sq.question,
                subquery_id=sq.id,
                status=status,
                confirmation_status=conf_status,
                supporting_evidence_ids=[e.id for e in matched],
                contradicting_evidence_ids=contra_ids,
                sources=sorted({e.domain for e in matched if e.domain}),
                freshness_status=freshness,
                independent_source_count=len(ind_groups),
                reason=reason,
            )
        )

    # Overall status aggregation
    statuses = [c.status for c in claims]
    if any(s == VerificationStatus.CONFLICTING for s in statuses):
        overall_status = VerificationStatus.CONFLICTING
    elif all(s == VerificationStatus.VERIFIED for s in statuses):
        overall_status = VerificationStatus.VERIFIED
    elif all(s == VerificationStatus.UNVERIFIED for s in statuses):
        overall_status = VerificationStatus.UNVERIFIED
    elif all(s == VerificationStatus.OUTDATED for s in statuses):
        overall_status = VerificationStatus.OUTDATED
    else:
        overall_status = VerificationStatus.PARTIALLY_VERIFIED

    # Evidence-based reliability indicator (explicit, uncalibrated rubric — NOT LLM confidence)
    ind_total = len(_independent_groups([e for e in ranked if e.authority_score >= 0.2 and e.relevance_score >= 0.2]))
    avg_auth = round(sum(e.authority_score for e in ranked[:5]) / min(5, len(ranked)), 3)
    avg_rel = round(sum(e.relevance_score for e in ranked[:5]) / min(5, len(ranked)), 3)
    coverage = round(
        sum(1 for c in claims if c.status in (VerificationStatus.VERIFIED, VerificationStatus.PARTIALLY_VERIFIED, VerificationStatus.CONFLICTING))
        / max(1, len(claims)),
        3,
    )
    overall_fresh = _claim_freshness(ranked[:5], analysis.time_sensitivity)
    high_contra_count = sum(1 for c in contradictions if c.severity == "high")

    if overall_status == VerificationStatus.UNVERIFIED or ind_total == 0 or avg_rel < 0.15:
        confidence = ConfidenceLevel.INSUFFICIENT
    elif (
        overall_status == VerificationStatus.VERIFIED
        and high_contra_count == 0
        and ind_total >= 2
        and avg_auth >= 0.65
        and (not is_volatile or overall_fresh in (FreshnessStatus.FRESH, FreshnessStatus.ACCEPTABLE))
    ):
        confidence = ConfidenceLevel.HIGH
    elif (
        overall_status in (VerificationStatus.PARTIALLY_VERIFIED, VerificationStatus.VERIFIED, VerificationStatus.CONFLICTING)
        and ind_total >= 1
        and avg_auth >= 0.45
        and coverage >= 0.5
        and overall_fresh != FreshnessStatus.STALE
    ):
        confidence = ConfidenceLevel.MEDIUM
    else:
        confidence = ConfidenceLevel.LOW

    abstention_recommended = confidence == ConfidenceLevel.INSUFFICIENT or (
        is_volatile and overall_status == VerificationStatus.OUTDATED
    )
    abstention_reason = None
    if confidence == ConfidenceLevel.INSUFFICIENT:
        abstention_reason = "Retrieved sources do not provide sufficient relevant evidence to answer reliably."
    elif is_volatile and overall_status == VerificationStatus.OUTDATED:
        abstention_reason = "All retrieved sources appear outdated for a current/live question; verify from an official live page."

    return VerificationReport(
        overall_status=overall_status,
        confidence=confidence,
        reliability_factors={
            "source_authority": avg_auth,
            "relevance": avg_rel,
            "freshness": overall_fresh.value,
            "independent_sources": ind_total,
            "claim_coverage": coverage,
            "contradiction_count": len(contradictions),
            "high_severity_contradictions": high_contra_count,
            "note": "Deterministic evidence-based indicator (not a calibrated statistical probability).",
        },
        claims=claims,
        contradictions=contradictions,
        unverified_claims=unverified_list,
        evidence=ranked,
        sources_count=len(ranked),
        independent_groups=ind_total,
        last_checked=now_iso,
        abstention_recommended=abstention_recommended,
        abstention_reason=abstention_reason,
        provider_summary=provider_summary or [],
    )
