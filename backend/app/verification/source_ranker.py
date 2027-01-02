"""Source reliability ranking & query-relevance scoring (Stage 5A)."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from backend.app.models.schemas import EvidenceObject, IntentType, QueryAnalysis, SourceType, TimeSensitivity

_SOCIAL_NOISE_DOMAINS = (
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "facebook.com",
    "pinterest.com",
    "threads.net",
)
_SPECIALIST_DOMAINS = (
    "espncricinfo.com",
    "cricbuzz.com",
    "khelnow.com",
    "mykhel.com",
    "wisden.com",
    "sportskeeda.com",
    "tomshardware.com",
    "anandtech.com",
    "semianalysis.com",
    "arstechnica.com",
    "realpython.com",
    "peps.python.org",
)
_TIER_BASE: Dict[SourceType, Tuple[int, float]] = {
    SourceType.OFFICIAL: (1, 0.96),
    SourceType.SPORTS_OFFICIAL: (1, 0.98),
    SourceType.GOVERNMENT: (2, 0.92),
    SourceType.ACADEMIC: (2, 0.90),
    SourceType.NEWS: (3, 0.78),
    SourceType.REPOSITORY: (3, 0.80),
    SourceType.SPECIALIST: (4, 0.70),
    SourceType.ENCYCLOPEDIA: (4, 0.66),
    SourceType.COMMUNITY: (5, 0.36),
    SourceType.UNVERIFIED: (6, 0.28),
}


def compute_relevance(ev: EvidenceObject, query_text: str) -> float:
    q_terms = [t for t in re.findall(r"[a-z0-9]+", (query_text or "").lower()) if len(t) >= 2]
    if not q_terms:
        return 0.0
    hay = f"{ev.source_title} {ev.supporting_passage}".lower()
    hits = 0
    for term in q_terms:
        if re.search(rf"\b{re.escape(term)}\b", hay):
            hits += 1
        elif len(term) > 4 and term.endswith("s") and re.search(rf"\b{re.escape(term[:-1])}\b", hay):
            hits += 1
    return round(hits / len(q_terms), 3)


def rank_evidence(evidence: List[EvidenceObject], analysis: QueryAnalysis) -> List[EvidenceObject]:
    q_lower = analysis.resolved_query.lower()
    is_volatile = analysis.time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT)

    for ev in evidence:
        dom = (ev.domain or "").lower()
        # Refine specialist classification dynamically
        if ev.source_type == SourceType.UNVERIFIED and any(dom == d or dom.endswith("." + d) for d in _SPECIALIST_DOMAINS):
            ev.source_type = SourceType.SPECIALIST

        tier, score = _TIER_BASE.get(ev.source_type, (6, 0.25))

        # Penalize social/video noise unless the user explicitly asked about that platform
        if any(dom == d or dom.endswith("." + d) for d in _SOCIAL_NOISE_DOMAINS):
            if not any(d.split(".")[0] in q_lower for d in _SOCIAL_NOISE_DOMAINS if dom == d or dom.endswith("." + d)):
                tier = 6
                score = 0.08

        # Subject relevance adjustment (official is NOT automatically best for every topic!)
        if is_volatile and ev.source_type == SourceType.ENCYCLOPEDIA:
            score *= 0.72
        elif is_volatile and ev.source_type in (SourceType.SPORTS_OFFICIAL, SourceType.OFFICIAL, SourceType.NEWS):
            score = min(1.0, score * 1.05)
        if analysis.intent == IntentType.RESEARCH and ev.source_type == SourceType.ACADEMIC:
            score = min(1.0, score * 1.08)
        if analysis.intent == IntentType.GENERAL_KNOWLEDGE and ev.source_type == SourceType.ENCYCLOPEDIA:
            score = min(1.0, score * 1.15)

        ev.authority_tier = tier
        ev.authority_score = round(min(1.0, max(0.0, score)), 3)
        ev.relevance_score = compute_relevance(ev, ev.query or analysis.resolved_query)

    # Sort best authority + relevance first (freshness applied during validation pass)
    evidence.sort(
        key=lambda e: (e.relevance_score >= 0.25, e.authority_score * 0.55 + e.relevance_score * 0.45),
        reverse=True,
    )
    return evidence
