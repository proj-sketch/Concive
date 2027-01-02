"""Optional self-hosted SearXNG metasearch provider (enabled only when SEARXNG_URL is set)."""

from __future__ import annotations

from typing import List, Optional

import httpx

from backend.app.core.config import Settings
from backend.app.core.security import safe_domain
from backend.app.models.schemas import SearchResultItem, TimeSensitivity, utc_now_iso
from backend.app.search.providers.base import SearchProvider
from backend.app.search.providers.duckduckgo import _classify_domain_type, _normalize_iso_date
from backend.app.storage.database import Database


class SearXNGProvider(SearchProvider):
    name = "searxng"
    requires_api_key = False
    notes = "Optional self-hosted metasearch; set SEARXNG_URL to enable"

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        super().__init__(settings, db)

    def is_configured(self) -> bool:
        return bool(self.settings.searxng_url)

    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        params = {"q": query, "format": "json"}
        if time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT):
            params["time_range"] = "month"
        elif time_sensitivity == TimeSensitivity.RECENT:
            params["time_range"] = "year"
        async with httpx.AsyncClient(
            timeout=self.settings.search_timeout_sec,
            headers={"User-Agent": self.settings.user_agent},
        ) as client:
            resp = await client.get(f"{self.settings.searxng_url}/search", params=params)
            resp.raise_for_status()
            data = resp.json()
        items: List[SearchResultItem] = []
        for hit in data.get("results") or []:
            u = str(hit.get("url") or "").strip()
            t = str(hit.get("title") or "").strip()
            if not u or not t:
                continue
            dom = safe_domain(u)
            items.append(
                SearchResultItem(
                    title=t,
                    url=u,
                    domain=dom,
                    snippet=str(hit.get("content") or "").strip()[:750],
                    published_at=_normalize_iso_date(hit.get("publishedDate")),
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=_classify_domain_type(dom),
                    query=query,
                    subquery_id=subquery_id,
                )
            )
            if len(items) >= limit:
                break
        return items
