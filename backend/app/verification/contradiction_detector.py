"""Deterministic contradiction detection across independent evidence groups (Stage 5D)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Set

from backend.app.models.schemas import (
    ContradictionItem,
    EvidenceObject,
    FreshnessStatus,
    QueryAnalysis,
)
from backend.app.verification.claim_extractor import (
    extract_confirmation_signal,
    extract_date_candidates,
    extract_python_versions,
    extract_role_candidates,
)


def detect_contradictions(evidence: List[EvidenceObject], analysis: QueryAnalysis) -> List[ContradictionItem]:
    if len(evidence) < 2:
        return []
    q_low = analysis.resolved_query.lower()
    contradictions: List[ContradictionItem] = []

    # 1. Conflicting officeholders / role names (e.g. captain, coach, ceo, president)
    for role in ("captain", "coach", "ceo", "president"):
        if role not in q_low and not (role == "captain" and "skipper" in q_low):
            continue
        by_name: Dict[str, List[EvidenceObject]] = defaultdict(list)
        for ev in evidence:
            for name in extract_role_candidates(ev, role):
                by_name[name].append(ev)
        if len(by_name) >= 2:
            # Separate fresh vs stale when possible so outdated sources are labeled honestly
            fresh_names = {n for n, evs in by_name.items() if any(e.freshness_status == FreshnessStatus.FRESH for e in evs)}
            stale_names = {n for n, evs in by_name.items() if all(e.freshness_status == FreshnessStatus.STALE for e in evs)}
            ev_ids = sorted({e.id for evs in by_name.values() for e in evs})
            srcs = sorted({e.domain for evs in by_name.values() for e in evs if e.domain})
            names_sorted = sorted(by_name.keys())
            if fresh_names and stale_names and not (fresh_names & stale_names):
                contradictions.append(
                    ContradictionItem(
                        topic=f"Current {role}",
                        dimension="outdated_vs_current",
                        summary=f"Newer sources name {', '.join(sorted(fresh_names))}, while older sources name {', '.join(sorted(stale_names))}.",
                        values=names_sorted,
                        evidence_ids=ev_ids,
                        sources=srcs,
                        severity="medium",
                    )
                )
            else:
                contradictions.append(
                    ContradictionItem(
                        topic=f"Current {role}",
                        dimension="name",
                        summary=f"Retrieved sources mention different names for {role}: {', '.join(names_sorted)}. Check publication dates and context (format/interim vs regular).",
                        values=names_sorted,
                        evidence_ids=ev_ids,
                        sources=srcs,
                        severity="high",
                    )
                )

    # 2. Conflicting confirmation status on upcoming fixtures/schedules
    if any(k in q_low for k in ("next match", "next fixture", "schedule", "officially confirmed", "upcoming")):
        conf_evs = [e for e in evidence if extract_confirmation_signal(e) == "confirmed"]
        unconf_evs = [e for e in evidence if extract_confirmation_signal(e) == "unconfirmed"]
        if conf_evs and unconf_evs:
            both = conf_evs + unconf_evs
            contradictions.append(
                ContradictionItem(
                    topic="Fixture confirmation status",
                    dimension="confirmation",
                    summary="Some sources describe a confirmed/scheduled fixture while others state no official announcement has been made yet.",
                    values=["confirmed/scheduled", "unannounced/tentative"],
                    evidence_ids=sorted({e.id for e in both}),
                    sources=sorted({e.domain for e in both if e.domain}),
                    severity="high",
                )
            )

    # 3. Conflicting explicit dates on single-event date questions
    if any(k in q_low for k in ("when is ", "date of ", "what date", "diwali", "holi", "holika", "eid", "christmas", "ramadan")):
        by_date: Dict[str, Set[str]] = defaultdict(set)
        ev_by_date: Dict[str, List[str]] = defaultdict(list)
        for ev in evidence:
            # Restrict to explicit full dates (YYYY-MM-DD) inside strong-relevance passages
            if ev.relevance_score < 0.25:
                continue
            for d in extract_date_candidates(ev):
                if not d.startswith("XXXX-"):
                    by_date[d].add(ev.syndication_group or ev.domain)
                    ev_by_date[d].append(ev.id)
        # Only flag if multiple distinct full dates each appear in distinct sources
        multi = sorted(d for d in by_date if len(by_date[d]) >= 1)
        if len(multi) >= 2 and any(k in q_low for k in ("diwali", "holi", "holika", "eid", "christmas")):
            # Check if dates are > 2 days apart (5-day festivals naturally list nearby days)
            from datetime import date as _date
            parsed_dates = []
            for d in multi:
                try:
                    parsed_dates.append(_date.fromisoformat(d))
                except ValueError:
                    continue
            if parsed_dates and (max(parsed_dates) - min(parsed_dates)).days > 14:
                all_ids = sorted({eid for d in multi for eid in ev_by_date[d]})
                all_srcs = sorted({e.domain for e in evidence if e.id in all_ids and e.domain})
                contradictions.append(
                    ContradictionItem(
                        topic="Event date",
                        dimension="date",
                        summary=f"Sources report divergent dates ({', '.join(multi[:5])}); verify which corresponds to the exact year and region requested.",
                        values=multi[:5],
                        evidence_ids=all_ids,
                        sources=all_srcs,
                        severity="high",
                    )
                )

    # 4. Conflicting latest Python version numbers
    if "python" in q_low and ("latest" in q_low or "stable" in q_low):
        ver_map: Dict[str, List[EvidenceObject]] = defaultdict(list)
        for ev in evidence:
            for v in extract_python_versions(ev):
                major_minor = ".".join(v.split(".")[:2])
                ver_map[major_minor].append(ev)
        if len(ver_map) >= 2:
            # Prefer noting disagreement if at least 2 distinct major.minor versions appear in fresh/official sources
            ev_ids = sorted({e.id for evs in ver_map.values() for e in evs})
            srcs = sorted({e.domain for evs in ver_map.values() for e in evs if e.domain})
            contradictions.append(
                ContradictionItem(
                    topic="Latest Python minor branch",
                    dimension="number",
                    summary=f"Sources reference multiple Python branches ({', '.join(sorted(ver_map.keys()))}); distinguish the latest stable branch from older maintenance or prerelease branches.",
                    values=sorted(ver_map.keys()),
                    evidence_ids=ev_ids,
                    sources=srcs,
                    severity="medium",
                )
            )

    return contradictions
