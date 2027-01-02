"""Document deduplication and syndicated-content clustering."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Set

from backend.app.core.security import canonicalize_url
from backend.app.models.schemas import EvidenceObject, RetrievedDocument

_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "been",
    "will", "into", "over", "after", "before", "about", "their", "they", "which",
}


def compute_fingerprint(text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    return hashlib.sha256(norm[:2500].encode("utf-8")).hexdigest()[:16]


def _word_shingles(text: str, k: int = 5) -> Set[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 3 and w not in _STOP]
    if len(words) < k:
        return set(words)
    return {" ".join(words[i : i + k]) for i in range(0, min(len(words) - k + 1, 120))}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def deduplicate_documents(docs: List[RetrievedDocument]) -> List[RetrievedDocument]:
    seen_urls: Set[str] = set()
    seen_titles: Set[str] = set()
    out: List[RetrievedDocument] = []
    for d in docs:
        canon = canonicalize_url(d.url)
        norm_title = re.sub(r"[^a-z0-9]+", " ", (d.title or "").lower()).strip()
        if canon in seen_urls:
            continue
        if norm_title and len(norm_title) >= 20 and norm_title in seen_titles:
            continue
        seen_urls.add(canon)
        if norm_title:
            seen_titles.add(norm_title)
        out.append(d)
    return out


def assign_syndication_groups(evidence_items: List[EvidenceObject], threshold: float = 0.55) -> List[EvidenceObject]:
    """Cluster copied/syndicated wire articles so they are NOT counted as independent corroboration."""
    shingles: List[Set[str]] = [_word_shingles(f"{e.source_title} {e.supporting_passage}") for e in evidence_items]
    domain_groups: Dict[str, str] = {}
    group_reps: List[tuple] = []  # (group_id, shingle_set)
    next_gid = 1

    for idx, ev in enumerate(evidence_items):
        # Multiple pages from the exact same domain count as ONE independent source group.
        dom = (ev.domain or "").lower()
        if dom and dom in domain_groups:
            ev.syndication_group = domain_groups[dom]
            continue

        matched_group = ""
        for gid, rep_sh in group_reps:
            if jaccard_similarity(shingles[idx], rep_sh) >= threshold:
                matched_group = gid
                break

        if not matched_group:
            matched_group = f"grp-{next_gid}"
            next_gid += 1
            group_reps.append((matched_group, shingles[idx]))

        ev.syndication_group = matched_group
        if dom:
            domain_groups[dom] = matched_group
    return evidence_items
