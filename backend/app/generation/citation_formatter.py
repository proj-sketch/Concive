"""Stage 7: Post-generation claim-to-evidence & citation validator."""

from __future__ import annotations

import re
from typing import List, Set

from backend.app.core.security import canonicalize_url
from backend.app.models.schemas import CitationCheckResult, EvidenceObject, VerificationReport

_CITE_TAG_RE = re.compile(r"\[(\d{1,2})\]")
_STACKED_CITES_RE = re.compile(r"(?:\[\d{1,2}\][\s,]*){3,}")
_URL_RE = re.compile(r"https?://[^\s<>)\"']+")
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "will",
    "have", "has", "been", "not", "but", "about", "into", "over", "after", "before",
    "next", "match", "team", "current", "captain", "official", "officially", "scheduled",
    "confirmed", "announcement", "announced", "according", "based", "sources", "source",
    "evidence", "india", "indian", "t20i", "t20", "odi", "test", "cricket", "january",
    "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december",
}
_ENTITY_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b")


def _extract_claim_entities(sentence: str) -> List[str]:
    out: List[str] = []
    # Skip sentence-initial capitalized filler word unless multi-word
    trimmed = re.sub(r"^(?:\[\d+\]\s*)+", "", sentence.strip())
    for idx, m in enumerate(_ENTITY_PHRASE_RE.finditer(trimmed)):
        phrase = m.group(1).strip()
        pl = phrase.lower()
        if pl in _STOP or len(pl) < 3:
            continue
        if m.start() == 0 and " " not in phrase:
            continue
        if phrase not in out:
            out.append(phrase)
    return out


def _sentence_supported_by(sentence: str, ev: EvidenceObject) -> bool:
    hay = f"{ev.source_title} {ev.supporting_passage}".lower()
    terms = [t for t in re.findall(r"[a-z0-9]+", sentence.lower()) if len(t) >= 3 and t not in _STOP]
    if not terms:
        return True
    hits = sum(1 for t in terms if re.search(rf"\b{re.escape(t)}\b", hay))
    return hits >= 1


def _collapse_stacked(match: re.Match, max_idx: int) -> str:
    nums = [int(n) for n in re.findall(r"\d{1,2}", match.group(0)) if 1 <= int(n) <= max_idx]
    dedup = list(dict.fromkeys(nums))[:2]
    return "".join(f"[{n}]" for n in dedup)


def validate_and_clean_citations(answer: str, evidence: List[EvidenceObject]) -> CitationCheckResult:
    """Validate [n] tags, collapse noisy stacks, drop fake URLs, and flag unsupported claims/dates."""
    max_idx = len(evidence)
    allowed_urls: Set[str] = {canonicalize_url(e.source_url) for e in evidence if e.source_url}
    evidence_corpus = " ".join(
        f"{e.source_title} {e.supporting_passage} {e.published_at or ''} {e.updated_at or ''}"
        for e in evidence
    )
    evidence_corpus_low = evidence_corpus.lower()

    valid_idx: Set[int] = set()
    invalid_idx: Set[int] = set()

    def _replace_cite(match: re.Match) -> str:
        n = int(match.group(1))
        if 1 <= n <= max_idx:
            valid_idx.add(n)
            return match.group(0)
        invalid_idx.add(n)
        return ""

    cleaned = _CITE_TAG_RE.sub(_replace_cite, answer or "")

    # Collapse noisy stacked citations such as "[1] [2] [3] [4] [5] [6]" -> "[1][2]"
    collapsed = bool(_STACKED_CITES_RE.search(cleaned))
    if collapsed:
        cleaned = _STACKED_CITES_RE.sub(lambda m: _collapse_stacked(m, max_idx), cleaned)

    removed_urls: List[str] = []

    def _replace_url(match: re.Match) -> str:
        raw = match.group(0).rstrip(".,;:")
        canon = canonicalize_url(raw)
        if canon in allowed_urls:
            return match.group(0)
        removed_urls.append(raw)
        return "[unverified link removed]"

    cleaned = _URL_RE.sub(_replace_url, cleaned)
    unverified_dates = sorted({d for d in _ISO_DATE_RE.findall(cleaned) if d not in evidence_corpus})

    # Sentence-level claim-to-evidence check: flag unsupported named entities/dates and strip irrelevant [n] tags.
    unsupported_claims: List[str] = []
    out_sentences: List[str] = []
    for sent in _SENT_SPLIT_RE.split(cleaned):
        s = sent.strip()
        if not s:
            continue
        # Drop citation tags that point to sources with zero lexical overlap with this sentence.
        if evidence:
            def _check_bound(m: re.Match) -> str:
                n = int(m.group(1))
                if 1 <= n <= max_idx and _sentence_supported_by(s, evidence[n - 1]):
                    return m.group(0)
                if 1 <= n <= max_idx:
                    invalid_idx.add(n)
                return ""
            s = _CITE_TAG_RE.sub(_check_bound, s)

        missing_entities = [ent for ent in _extract_claim_entities(s) if ent.lower() not in evidence_corpus_low]
        missing_dates = [d for d in _ISO_DATE_RE.findall(s) if d not in evidence_corpus]
        if missing_entities or missing_dates:
            unsupported_claims.append(s[:220])
        out_sentences.append(re.sub(r"  +", " ", s).strip())

    # Recompute valid_idx strictly from the cleaned output
    valid_after = sorted({int(n) for n in _CITE_TAG_RE.findall(" ".join(out_sentences)) if 1 <= int(n) <= max_idx})
    cleaned_final = " ".join(out_sentences)
    cleaned_final = re.sub(r"  +", " ", cleaned_final)
    cleaned_final = re.sub(r" ([.,;:])", r"\1", cleaned_final).strip()

    return CitationCheckResult(
        valid_indices=valid_after,
        invalid_indices=sorted(invalid_idx),
        removed_urls=removed_urls,
        unverified_dates=unverified_dates,
        unsupported_claims=unsupported_claims,
        collapsed_citations=collapsed,
        cleaned_answer=cleaned_final,
    )


def format_verification_footer(report: VerificationReport) -> str:
    status_human = report.overall_status.value.replace("_", " ").capitalize()
    return (
        f"Verification: {status_human} · Reliability: {report.confidence.value} · "
        f"Sources: {report.sources_count} ({report.independent_groups} independent) · "
        f"Last checked: {report.last_checked}"
    )
