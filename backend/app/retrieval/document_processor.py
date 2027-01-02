"""Stage 4: Retrieve pages, extract passages & real dates, deduplicate, and build EvidenceObjects."""

from __future__ import annotations

import asyncio
import re
from typing import List, Optional

from backend.app.core.config import Settings
from backend.app.core.security import canonicalize_url, sanitize_untrusted_text
from backend.app.models.schemas import (
    EvidenceObject,
    QueryAnalysis,
    RetrievedDocument,
    SearchResultItem,
    utc_now_iso,
)
from backend.app.retrieval.deduplication import (
    assign_syndication_groups,
    compute_fingerprint,
    deduplicate_documents,
)
from backend.app.retrieval.extractor import extract_article_content
from backend.app.retrieval.fetcher import SafeDocumentFetcher
from backend.app.storage.cache import SQLiteCache

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def select_relevant_passages(text: str, query: str, max_passages: int = 3, max_chars: int = 750) -> List[str]:
    if not text:
        return []
    q_terms = {t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) >= 2}
    chunks = [c.strip() for c in _SENT_SPLIT_RE.split(text) if len(c.strip()) >= 35]
    if not chunks:
        return [text[:max_chars]]

    scored = []
    for idx, chunk in enumerate(chunks):
        low = chunk.lower()
        hits = sum(1 for t in q_terms if re.search(rf"\b{re.escape(t)}\b", low))
        bonus = 0.0
        if re.search(r"\b20\d{2}\b|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", low):
            bonus += 0.6
        if any(k in low for k in ("captain", "appointed", "announced", "yet to announce", "confirmed", "released", "ceo", "coach", "schedule", "fixture")):
            bonus += 0.7
        if idx < 5:
            bonus += 0.4
        score = hits * 1.5 + bonus
        scored.append((score, idx, chunk))

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    picked = sorted(scored[: max_passages * 2], key=lambda x: x[1])
    out: List[str] = []
    used = 0
    seen = set()
    for _, _, ch in picked:
        key = ch[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        if used + len(ch) > max_chars and out:
            break
        out.append(ch[:max_chars])
        used += len(ch)
        if len(out) >= max_passages:
            break
    return out or [text[:max_chars]]


class DocumentProcessor:
    def __init__(self, settings: Settings, cache: Optional[SQLiteCache] = None, fetcher: Optional[SafeDocumentFetcher] = None):
        self.settings = settings
        self.fetcher = fetcher or SafeDocumentFetcher(settings, cache=cache)

    async def process_results(
        self,
        results: List[SearchResultItem],
        analysis: QueryAnalysis,
        fetch_pages: bool = True,
        max_fetch: int = 3,
        max_evidence: int = 10,
        use_blood_browser: bool = False,
    ) -> List[EvidenceObject]:
        if not results:
            return []

        to_fetch_idx = set(range(min(len(results), max_fetch))) if (fetch_pages and max_fetch > 0) else set()

        async def _build_doc(idx: int, item: SearchResultItem) -> RetrievedDocument:
            snippet_clean, snip_flagged = sanitize_untrusted_text(item.snippet or "", max_chars=900)
            extracted_text = snippet_clean
            published_at = item.published_at
            updated_at = item.updated_at
            fetch_status = "snippet_only"
            flagged = snip_flagged

            if idx in to_fetch_idx:
                outcome = await self.fetcher.fetch_document(item.url, use_blood_browser=use_blood_browser)
                if outcome.content_format == "markdown" and outcome.content:
                    if len(outcome.content) >= 80:
                        extracted_text = outcome.content
                        fetch_status = outcome.status
                    flagged = flagged or outcome.injection_flagged
                elif outcome.content_format == "html" and outcome.content:
                    page_txt, page_pub, page_upd, _, page_flag = extract_article_content(
                        outcome.content, max_chars=self.settings.max_extracted_chars
                    )
                    if len(page_txt) >= 120:
                        extracted_text = page_txt
                        fetch_status = outcome.status
                    # Never overwrite real provider date with empty; fill only when missing.
                    published_at = published_at or page_pub
                    updated_at = updated_at or page_upd
                    flagged = flagged or page_flag
                elif outcome.status == "blocked_robots":
                    fetch_status = "blocked_robots"

            query_for_passages = item.query or analysis.resolved_query
            passages = select_relevant_passages(extracted_text, query_for_passages, max_passages=3, max_chars=750)
            return RetrievedDocument(
                url=item.url,
                canonical_url=canonicalize_url(item.url),
                domain=item.domain,
                title=item.title,
                provider=item.provider,
                source_type=item.source_type,
                published_at=published_at,
                updated_at=updated_at,
                retrieved_at=item.retrieved_at or utc_now_iso(),
                extracted_text=extracted_text,
                relevant_passages=passages,
                query=query_for_passages,
                subquery_id=item.subquery_id,
                content_fingerprint=compute_fingerprint(extracted_text),
                fetch_status=fetch_status,
                injection_flagged=flagged,
            )

        docs = list(await asyncio.gather(*[_build_doc(i, r) for i, r in enumerate(results)]))
        docs = deduplicate_documents(docs)

        evidence: List[EvidenceObject] = []
        for idx, doc in enumerate(docs[:max_evidence], start=1):
            passage = " ".join(doc.relevant_passages).strip()[:760]
            if not passage:
                continue
            evidence.append(
                EvidenceObject(
                    id=f"E{idx}",
                    claim=doc.title,
                    source_title=doc.title,
                    source_url=doc.url,
                    domain=doc.domain,
                    published_at=doc.published_at,
                    updated_at=doc.updated_at,
                    retrieved_at=doc.retrieved_at,
                    supporting_passage=passage,
                    source_type=doc.source_type,
                    query=doc.query,
                    subquery_id=doc.subquery_id,
                    provider=doc.provider,
                    content_fingerprint=doc.content_fingerprint,
                    extraction_mode=doc.fetch_status,
                    injection_flagged=doc.injection_flagged,
                )
            )
        return assign_syndication_groups(evidence)
