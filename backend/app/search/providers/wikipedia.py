"""Free Wikipedia MediaWiki API provider (search + clean intro extracts)."""

from __future__ import annotations

import re
from typing import List, Optional

import httpx

from backend.app.core.config import Settings
from backend.app.models.schemas import SearchResultItem, SourceType, TimeSensitivity, utc_now_iso
from backend.app.search.providers.base import SearchProvider
from backend.app.storage.database import Database

_TAG_RE = re.compile(r"<[^>]+>")


class WikipediaProvider(SearchProvider):
    name = "wikipedia"
    requires_api_key = False
    notes = "Free MediaWiki search & extracts API (best for established facts)"

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        super().__init__(settings, db)

    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        api_url = "https://en.wikipedia.org/w/api.php"
        headers = {"User-Agent": self.settings.user_agent}
        async with httpx.AsyncClient(timeout=self.settings.search_timeout_sec, headers=headers) as client:
            resp = await client.get(
                api_url,
                params={
                    "action": "query",
                    "list": "search",
                    "format": "json",
                    "srlimit": max(1, min(limit, 5)),
                    "srsearch": query,
                },
            )
            resp.raise_for_status()
            search_hits = (resp.json().get("query") or {}).get("search") or []
            if not search_hits:
                return []

            page_ids = [str(h["pageid"]) for h in search_hits if h.get("pageid")]
            extracts: dict = {}
            if page_ids:
                ext_resp = await client.get(
                    api_url,
                    params={
                        "action": "query",
                        "prop": "extracts|info",
                        "exintro": "1",
                        "explaintext": "1",
                        "exchars": "900",
                        "inprop": "url",
                        "format": "json",
                        "pageids": "|".join(page_ids[:4]),
                    },
                )
                if ext_resp.status_code == 200:
                    extracts = (ext_resp.json().get("query") or {}).get("pages") or {}

        items: List[SearchResultItem] = []
        for h in search_hits[:limit]:
            pid = str(h.get("pageid") or "")
            title = str(h.get("title") or "").strip()
            if not pid or not title:
                continue
            page = extracts.get(pid) or {}
            url = str(page.get("fullurl") or f"https://en.wikipedia.org/?curid={pid}")
            extract = str(page.get("extract") or "").strip()
            snippet = extract if len(extract) >= 40 else _TAG_RE.sub(" ", str(h.get("snippet") or "")).strip()
            snippet = re.sub(r"\s+", " ", snippet)[:850]
            touched = str(page.get("touched") or "").strip() or None
            items.append(
                SearchResultItem(
                    title=title,
                    url=url,
                    domain="en.wikipedia.org",
                    snippet=snippet,
                    # Wikipedia revision timestamp is updated_at, never fabricated as publication date
                    published_at=None,
                    updated_at=touched,
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=SourceType.ENCYCLOPEDIA,
                    query=query,
                    subquery_id=subquery_id,
                )
            )
        return items
