"""Free Wikidata entity search & structured claims API (no API key)."""

from __future__ import annotations

from typing import Dict, List, Optional

import httpx

from backend.app.core.config import Settings
from backend.app.models.schemas import SearchResultItem, SourceType, TimeSensitivity, utc_now_iso
from backend.app.search.providers.base import SearchProvider
from backend.app.storage.database import Database

# Useful public properties for lightweight structured summaries (no SPARQL load on RAM)
_INTERESTING_PROPS: Dict[str, str] = {
    "P169": "CEO",
    "P112": "Founder",
    "P35": "Head of state",
    "P6": "Head of government",
    "P856": "Official website",
    "P571": "Inception",
    "P577": "Publication date",
    "P348": "Software version",
}


class WikidataProvider(SearchProvider):
    name = "wikidata"
    requires_api_key = False
    notes = "Free Wikidata entity API for structured facts & official website links"

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        super().__init__(settings, db)

    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        api_url = "https://www.wikidata.org/w/api.php"
        headers = {"User-Agent": self.settings.user_agent}
        async with httpx.AsyncClient(timeout=self.settings.search_timeout_sec, headers=headers) as client:
            resp = await client.get(
                api_url,
                params={
                    "action": "wbsearchentities",
                    "search": query[:100],
                    "language": "en",
                    "format": "json",
                    "limit": max(1, min(limit, 3)),
                },
            )
            resp.raise_for_status()
            hits = resp.json().get("search") or []
            if not hits:
                return []

            ids = [h["id"] for h in hits if h.get("id")]
            entities: dict = {}
            if ids:
                ent_resp = await client.get(
                    api_url,
                    params={
                        "action": "wbgetentities",
                        "ids": "|".join(ids[:3]),
                        "props": "labels|descriptions|claims",
                        "languages": "en",
                        "format": "json",
                    },
                )
                if ent_resp.status_code == 200:
                    entities = ent_resp.json().get("entities") or {}

        items: List[SearchResultItem] = []
        for h in hits[:limit]:
            qid = h.get("id")
            if not qid:
                continue
            ent = entities.get(qid) or {}
            label = str(((ent.get("labels") or {}).get("en") or {}).get("value") or h.get("label") or qid)
            desc = str(((ent.get("descriptions") or {}).get("en") or {}).get("value") or h.get("description") or "")
            claims = ent.get("claims") or {}
            facts: List[str] = []
            for prop, prop_name in _INTERESTING_PROPS.items():
                stmts = claims.get(prop) or []
                if not stmts:
                    continue
                dataval = ((stmts[0].get("mainsnak") or {}).get("datavalue") or {})
                val = dataval.get("value")
                if isinstance(val, str):
                    facts.append(f"{prop_name}: {val}")
                elif isinstance(val, dict) and val.get("time"):
                    facts.append(f"{prop_name}: {str(val['time']).lstrip('+').split('T')[0]}")
            summary = desc
            if facts:
                summary = f"{desc}. " + "; ".join(facts) if desc else "; ".join(facts)
            if not summary:
                continue
            modified = str(ent.get("modified") or "").strip() or None
            items.append(
                SearchResultItem(
                    title=f"{label} (Wikidata {qid})",
                    url=f"https://www.wikidata.org/wiki/{qid}",
                    domain="wikidata.org",
                    snippet=summary[:700],
                    published_at=None,
                    updated_at=modified,
                    retrieved_at=utc_now_iso(),
                    provider=self.name,
                    source_type=SourceType.ENCYCLOPEDIA,
                    query=query,
                    subquery_id=subquery_id,
                    extra={"qid": qid, "facts": facts},
                )
            )
        return items
