"""Domain-specific free official & public feed sources (RSS, sports boards, arXiv, HF, GitHub)."""

from __future__ import annotations

import asyncio
import html
import re
import xml.etree.ElementTree as ET
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from backend.app.core.config import Settings
from backend.app.core.security import safe_domain
from backend.app.models.schemas import SearchResultItem, SourceType, TimeSensitivity, utc_now_iso
from backend.app.search.providers.base import SearchProvider
from backend.app.search.providers.duckduckgo import _classify_domain_type
from backend.app.storage.database import Database

_TAG_RE = re.compile(r"<[^>]+>")
_TECH_RE = re.compile(r"\b(?:python|gpu|nvidia|cuda|llm|model|github|repo|hugging\s*face|open[- ]source|pytorch|fastapi|ollama)\b", re.I)
_PAPER_RE = re.compile(r"\b(?:paper|arxiv|research|study|transformer|rnn|hierarchical\s+reasoning|hrm|loop-llm|benchmark|architecture)\b", re.I)
_SPORTS_RE = re.compile(r"\b(?:cricket|t20i?|odi|test\s+match|icc|bcci|ipl|world\s+cup|captain|coach|fixture|match|series)\b", re.I)
_PYTHON_RELEASE_RE = re.compile(r"\bpython\b.*\b(?:release|stable|version|latest)\b|\b(?:latest|stable)\b.*\bpython\b", re.I)


def _clean_text(raw: str, limit: int = 700) -> str:
    txt = html.unescape(_TAG_RE.sub(" ", raw or ""))
    return re.sub(r"\s+", " ", txt).strip()[:limit]


def _unwrap_bing_link(link: str) -> str:
    try:
        p = urlsplit(link)
        if p.netloc.lower().endswith("bing.com") and "/news/apiclick" in p.path.lower():
            target = (parse_qs(p.query).get("url") or [""])[0].strip()
            if target.startswith(("http://", "https://")):
                return target
    except Exception:
        pass
    return link


def _parse_rss_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.replace(microsecond=0).isoformat()
    except Exception:
        return None


def _parse_rss_xml(xml_bytes: bytes, query: str, provider_name: str, limit: int, subquery_id: Optional[str]) -> List[SearchResultItem]:
    items: List[SearchResultItem] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []
    for node in root.findall(".//item"):
        title = _clean_text(node.findtext("title") or "", limit=220)
        raw_link = (node.findtext("link") or "").strip()
        link = _unwrap_bing_link(raw_link)
        if not title or not link:
            continue
        desc = _clean_text(node.findtext("description") or "", limit=650)
        pub = _parse_rss_date(node.findtext("pubDate") or "")
        dom = safe_domain(link)
        st = _classify_domain_type(dom)
        if st == SourceType.UNVERIFIED:
            st = SourceType.NEWS
        items.append(
            SearchResultItem(
                title=title,
                url=link,
                domain=dom,
                snippet=desc or title,
                published_at=pub,
                retrieved_at=utc_now_iso(),
                provider=provider_name,
                source_type=st,
                query=query,
                subquery_id=subquery_id,
            )
        )
        if len(items) >= limit:
            break
    return items


class OfficialSourcesProvider(SearchProvider):
    name = "official_sources"
    requires_api_key = False
    notes = "Free official/public sources: RSS news feeds, sports boards, arXiv, Hugging Face, GitHub, Python.org"

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        super().__init__(settings, db)

    async def _fetch_bing_news_rss(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get(f"https://www.bing.com/news/search?q={quote(q)}&format=rss")
        resp.raise_for_status()
        return _parse_rss_xml(resp.content[:500_000], q, self.name, limit, sid)

    async def _fetch_google_news_rss(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get(f"https://news.google.com/rss/search?q={quote(q)}&hl=en-IN&gl=IN&ceid=IN:en")
        resp.raise_for_status()
        return _parse_rss_xml(resp.content[:500_000], q, self.name, limit, sid)

    async def _fetch_arxiv(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{q}", "start": 0, "max_results": max(1, min(limit, 4)), "sortBy": "relevance"},
        )
        resp.raise_for_status()
        try:
            root = ET.fromstring(resp.content[:400_000])
        except ET.ParseError:
            return []
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out: List[SearchResultItem] = []
        for entry in root.findall("a:entry", ns):
            title = _clean_text(entry.findtext("a:title", "", ns), limit=220)
            link = (entry.findtext("a:id", "", ns) or "").strip()
            summary = _clean_text(entry.findtext("a:summary", "", ns), limit=700)
            pub = (entry.findtext("a:published", "", ns) or "").strip() or None
            upd = (entry.findtext("a:updated", "", ns) or "").strip() or None
            if title and link:
                out.append(
                    SearchResultItem(
                        title=title,
                        url=link,
                        domain="arxiv.org",
                        snippet=summary,
                        published_at=pub,
                        updated_at=upd,
                        retrieved_at=utc_now_iso(),
                        provider=self.name,
                        source_type=SourceType.ACADEMIC,
                        query=q,
                        subquery_id=sid,
                    )
                )
        return out

    async def _fetch_huggingface(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get(
            "https://huggingface.co/api/models",
            params={"search": q[:60], "limit": max(1, min(limit, 3)), "sort": "downloads", "direction": "-1"},
        )
        resp.raise_for_status()
        out: List[SearchResultItem] = []
        for m in resp.json() or []:
            mid = str(m.get("id") or "").strip()
            if not mid:
                continue
            dl = m.get("downloads", 0)
            likes = m.get("likes", 0)
            pipeline = m.get("pipeline_tag") or "model"
            out.append(
                SearchResultItem(
                    title=f"{mid} (Hugging Face {pipeline})",
                    url=f"https://huggingface.co/{mid}",
                    domain="huggingface.co",
                    snippet=f"Hugging Face model {mid}; pipeline: {pipeline}; downloads: {dl}; likes: {likes}.",
                    published_at=None,
                    updated_at=(m.get("lastModified") or None),
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=SourceType.OFFICIAL,
                    query=q,
                    subquery_id=sid,
                )
            )
        return out

    async def _fetch_github(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get(
            "https://api.github.com/search/repositories",
            params={"q": q[:80], "per_page": max(1, min(limit, 3)), "sort": "stars"},
            headers={"Accept": "application/vnd.github+json"},
        )
        resp.raise_for_status()
        out: List[SearchResultItem] = []
        for repo in (resp.json().get("items") or [])[:limit]:
            full = str(repo.get("full_name") or "").strip()
            url = str(repo.get("html_url") or "").strip()
            if not full or not url:
                continue
            desc = str(repo.get("description") or "").strip()
            stars = repo.get("stargazers_count", 0)
            out.append(
                SearchResultItem(
                    title=f"{full} (GitHub)",
                    url=url,
                    domain="github.com",
                    snippet=f"{desc} (stars: {stars})".strip()[:600],
                    published_at=None,
                    updated_at=repo.get("pushed_at") or None,
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=SourceType.REPOSITORY,
                    query=q,
                    subquery_id=sid,
                )
            )
        return out

    async def _fetch_python_releases(self, client: httpx.AsyncClient, q: str, limit: int, sid: Optional[str]) -> List[SearchResultItem]:
        resp = await client.get("https://www.python.org/downloads/feed.rss")
        resp.raise_for_status()
        items = _parse_rss_xml(resp.content[:300_000], q, self.name, limit, sid)
        for item in items:
            item.source_type = SourceType.OFFICIAL
        return items

    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        headers = {"User-Agent": self.settings.user_agent}
        tasks = []
        async with httpx.AsyncClient(timeout=self.settings.search_timeout_sec, headers=headers, follow_redirects=True) as client:
            if _PYTHON_RELEASE_RE.search(query):
                tasks.append(self._fetch_python_releases(client, query, min(3, limit), subquery_id))
            if _PAPER_RE.search(query):
                tasks.append(self._fetch_arxiv(client, query, min(3, limit), subquery_id))
            if _TECH_RE.search(query) and ("llm" in query.lower() or "model" in query.lower() or "hugging" in query.lower()):
                tasks.append(self._fetch_huggingface(client, query, min(2, limit), subquery_id))
            if _TECH_RE.search(query) and ("github" in query.lower() or "repo" in query.lower() or "open-source" in query.lower()):
                tasks.append(self._fetch_github(client, query, min(2, limit), subquery_id))
            if time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT, TimeSensitivity.RECENT) or _SPORTS_RE.search(query):
                tasks.append(self._fetch_bing_news_rss(client, query, limit, subquery_id))
                tasks.append(self._fetch_google_news_rss(client, query, min(4, limit), subquery_id))
            if not tasks:
                tasks.append(self._fetch_bing_news_rss(client, query, min(3, limit), subquery_id))

            settled = await asyncio.gather(*tasks, return_exceptions=True)

        merged: List[SearchResultItem] = []
        seen = set()
        for res in settled:
            if isinstance(res, Exception) or not isinstance(res, list):
                continue
            for item in res:
                if item.url in seen:
                    continue
                seen.add(item.url)
                merged.append(item)
                if len(merged) >= limit * 2:
                    break
        return merged[:limit]
