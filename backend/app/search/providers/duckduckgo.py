"""Free DuckDuckGo provider via the maintained `ddgs` library (+ Instant Answer fallback)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import List, Optional

import httpx

from backend.app.core.config import Settings
from backend.app.core.security import safe_domain
from backend.app.models.schemas import SearchResultItem, SourceType, TimeSensitivity, utc_now_iso
from backend.app.search.providers.base import SearchProvider
from backend.app.storage.database import Database

try:
    from ddgs import DDGS  # type: ignore
    DDGS_AVAILABLE = True
except Exception:
    DDGS = None
    DDGS_AVAILABLE = False


def _normalize_iso_date(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.replace(microsecond=0).isoformat()
    except Exception:
        return s[:32] if any(ch.isdigit() for ch in s) else None


def _classify_domain_type(domain: str) -> SourceType:
    d = domain.lower()
    if d.endswith((".gov", ".gov.in", ".nic.in", ".edu", ".ac.in", ".ac.uk")):
        return SourceType.GOVERNMENT
    if d in ("icc-cricket.com", "bcci.tv", "espncricinfo.com", "fifa.com", "olympics.com"):
        return SourceType.SPORTS_OFFICIAL if d in ("icc-cricket.com", "bcci.tv", "fifa.com", "olympics.com") else SourceType.SPECIALIST
    if d in ("python.org", "docs.python.org", "nvidia.com", "nvidianews.nvidia.com", "developer.nvidia.com", "pytorch.org", "huggingface.co", "github.com"):
        return SourceType.OFFICIAL
    if d.endswith("wikipedia.org") or d.endswith("wikidata.org"):
        return SourceType.ENCYCLOPEDIA
    if d in ("arxiv.org", "nature.com", "science.org", "acm.org", "ieee.org"):
        return SourceType.ACADEMIC
    if d in ("reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "aljazeera.com", "thehindu.com", "indianexpress.com", "hindustantimes.com", "ndtv.com", "cnbc.com", "techcrunch.com", "theverge.com", "arstechnica.com"):
        return SourceType.NEWS
    if d in ("reddit.com", "stackoverflow.com", "news.ycombinator.com", "quora.com", "x.com", "twitter.com", "instagram.com", "youtube.com", "facebook.com"):
        return SourceType.COMMUNITY
    return SourceType.UNVERIFIED


class DuckDuckGoProvider(SearchProvider):
    name = "duckduckgo"
    requires_api_key = False
    notes = "Free web & news search via ddgs package (fallback: DDG Instant Answer API)"

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        super().__init__(settings, db)
        if not DDGS_AVAILABLE:
            self.notes = "ddgs package unavailable; using DDG Instant Answer API only"

    def _run_ddgs_sync(self, query: str, limit: int, time_sensitivity: TimeSensitivity) -> List[dict]:
        rows: List[dict] = []
        timelimit = "m" if time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT) else ("y" if time_sensitivity == TimeSensitivity.RECENT else None)
        with DDGS() as client:
            if time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT):
                try:
                    news_hits = list(client.news(query, max_results=max(2, limit), timelimit=timelimit) or [])
                    for h in news_hits:
                        rows.append({
                            "title": h.get("title") or "",
                            "url": h.get("url") or h.get("href") or "",
                            "snippet": h.get("body") or "",
                            "published_at": _normalize_iso_date(h.get("date")),
                            "kind": "news",
                        })
                except Exception:
                    pass
            try:
                text_hits = list(client.text(query, max_results=max(2, limit), timelimit=timelimit) or [])
                for h in text_hits:
                    rows.append({
                        "title": h.get("title") or "",
                        "url": h.get("href") or h.get("url") or "",
                        "snippet": h.get("body") or "",
                        "published_at": _normalize_iso_date(h.get("date")),
                        "kind": "web",
                    })
            except Exception:
                pass
        return rows

    async def _instant_fallback(self, query: str, limit: int, subquery_id: Optional[str]) -> List[SearchResultItem]:
        async with httpx.AsyncClient(timeout=5.0, headers={"User-Agent": self.settings.user_agent}) as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            )
            resp.raise_for_status()
            data = resp.json()
        items: List[SearchResultItem] = []
        abs_text = (data.get("AbstractText") or "").strip()
        abs_url = (data.get("AbstractURL") or "").strip()
        if abs_text and abs_url:
            dom = safe_domain(abs_url)
            items.append(
                SearchResultItem(
                    title=(data.get("Heading") or query).strip(),
                    url=abs_url,
                    domain=dom,
                    snippet=abs_text[:700],
                    published_at=None,
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=_classify_domain_type(dom),
                    query=query,
                    subquery_id=subquery_id,
                )
            )
        for topic in data.get("RelatedTopics") or []:
            if len(items) >= limit:
                break
            if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                u = str(topic["FirstURL"])
                dom = safe_domain(u)
                txt = str(topic["Text"]).strip()
                items.append(
                    SearchResultItem(
                        title=txt[:90],
                        url=u,
                        domain=dom,
                        snippet=txt[:500],
                        published_at=None,
                        retrieved_at=utc_now_iso(),
                        provider=self.name,
                        source_type=_classify_domain_type(dom),
                        query=query,
                        subquery_id=subquery_id,
                    )
                )
        return items[:limit]

    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        if DDGS_AVAILABLE:
            raw_rows = await asyncio.to_thread(self._run_ddgs_sync, query, limit, time_sensitivity)
            out: List[SearchResultItem] = []
            seen = set()
            for r in raw_rows:
                u = (r.get("url") or "").strip()
                t = (r.get("title") or "").strip()
                if not u or not t or u in seen:
                    continue
                seen.add(u)
                dom = safe_domain(u)
                st = _classify_domain_type(dom)
                if r.get("kind") == "news" and st == SourceType.UNVERIFIED:
                    st = SourceType.NEWS
                out.append(
                    SearchResultItem(
                        title=t,
                        url=u,
                        domain=dom,
                        snippet=(r.get("snippet") or "").strip()[:750],
                        published_at=r.get("published_at"),
                        retrieved_at=utc_now_iso(),
                        provider=self.name,
                        source_type=st,
                        query=query,
                        subquery_id=subquery_id,
                    )
                )
                if len(out) >= limit:
                    break
            if out:
                return out
        return await self._instant_fallback(query, limit, subquery_id)
