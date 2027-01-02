"""Stage 3: Search orchestrator — routing, caching, fallback, health checks, and deduplication."""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional, Tuple

from backend.app.core.config import Settings
from backend.app.core.security import canonicalize_url
from backend.app.models.schemas import (
    ProviderHealth,
    QueryAnalysis,
    SearchResultItem,
    SubQuery,
    TimeSensitivity,
)
from backend.app.search.providers.base import SearchProvider
from backend.app.search.providers.duckduckgo import DuckDuckGoProvider
from backend.app.search.providers.official_sources import OfficialSourcesProvider
from backend.app.search.providers.searxng import SearXNGProvider
from backend.app.search.providers.wikidata import WikidataProvider
from backend.app.search.providers.wikipedia import WikipediaProvider
from backend.app.storage.cache import SQLiteCache
from backend.app.storage.database import Database


def _ttl_for_sensitivity(ts: TimeSensitivity, settings: Settings) -> int:
    if ts == TimeSensitivity.LIVE:
        return min(120, settings.search_cache_ttl_sec)
    if ts == TimeSensitivity.CURRENT:
        return settings.search_cache_ttl_sec
    if ts == TimeSensitivity.RECENT:
        return max(settings.search_cache_ttl_sec, 1800)
    return settings.static_cache_ttl_sec


class SearchOrchestrator:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        cache: SQLiteCache,
        providers: Optional[List[SearchProvider]] = None,
    ):
        self.settings = settings
        self.db = db
        self.cache = cache
        if providers is not None:
            self.providers: Dict[str, SearchProvider] = {p.name: p for p in providers}
        else:
            default_list: List[SearchProvider] = [
                DuckDuckGoProvider(settings, db),
                OfficialSourcesProvider(settings, db),
                WikipediaProvider(settings, db),
                WikidataProvider(settings, db),
                SearXNGProvider(settings, db),
            ]
            self.providers = {p.name: p for p in default_list}

    def get_provider_health(self) -> List[ProviderHealth]:
        return [p.get_health() for p in self.providers.values()]

    def _ordered_providers(self, hints: List[str]) -> List[SearchProvider]:
        ordered: List[SearchProvider] = []
        # Always consider configured SearXNG first if the user self-hosts it
        if "searxng" in self.providers and self.providers["searxng"].is_available():
            ordered.append(self.providers["searxng"])
        for name in hints:
            p = self.providers.get(name)
            if p and p not in ordered and p.is_available():
                ordered.append(p)
        for p in self.providers.values():
            if p not in ordered and p.is_available():
                ordered.append(p)
        return ordered

    async def search_subquery(
        self,
        subquery: SubQuery,
        provider_hints: List[str],
        time_sensitivity: TimeSensitivity,
        max_results: int = 5,
    ) -> Tuple[List[SearchResultItem], List[Dict]]:
        cache_key = f"{subquery.search_query.lower()}|{time_sensitivity.value}|{max_results}|{','.join(sorted(provider_hints))}"
        cached = self.cache.get("search", cache_key)
        if isinstance(cached, list):
            return [SearchResultItem.model_validate(item) for item in cached], [
                {"provider": "sqlite_cache", "query": subquery.search_query, "count": len(cached), "cached": True}
            ]

        ordered = self._ordered_providers(provider_hints)
        # Bound provider fan-out to protect 8 GB RAM / rate limits; keep fallback list ready
        primary_batch = ordered[: min(3, len(ordered))]
        fallback_batch = ordered[min(3, len(ordered)) :]
        sem = asyncio.Semaphore(max(1, self.settings.max_provider_concurrency))

        summary: List[Dict] = []
        collected: List[SearchResultItem] = []
        seen_urls = set()

        async def _call(p: SearchProvider) -> Tuple[str, List[SearchResultItem]]:
            async with sem:
                hits = await p.safe_search(
                    subquery.search_query,
                    limit=max_results,
                    time_sensitivity=time_sensitivity,
                    subquery_id=subquery.id,
                )
                return p.name, hits

        for batch in (primary_batch, fallback_batch):
            if not batch:
                continue
            batch_res = await asyncio.gather(*[_call(p) for p in batch], return_exceptions=True)
            for item in batch_res:
                if isinstance(item, Exception):
                    continue
                pname, hits = item
                summary.append({"provider": pname, "query": subquery.search_query, "count": len(hits), "cached": False})
                for h in hits:
                    canon = canonicalize_url(h.url)
                    if canon in seen_urls:
                        continue
                    seen_urls.add(canon)
                    collected.append(h)
            if len(collected) >= max_results:
                break

        final = collected[: max_results * 2]
        if final:
            ttl = _ttl_for_sensitivity(time_sensitivity, self.settings)
            self.cache.set("search", cache_key, [r.model_dump() for r in final], ttl_sec=ttl)
        return final, summary

    async def orchestrate(
        self,
        analysis: QueryAnalysis,
        max_results: int = 6,
    ) -> Tuple[List[SearchResultItem], List[Dict]]:
        subqueries = analysis.subqueries or [
            SubQuery(
                id="sq1",
                question=analysis.resolved_query,
                search_query=analysis.resolved_query[:120],
                time_sensitive=analysis.time_sensitivity != TimeSensitivity.STATIC,
            )
        ]
        per_sq_limit = max(3, max_results)
        results_all: List[SearchResultItem] = []
        provider_summary: List[Dict] = []
        seen = set()

        # Run subqueries sequentially when >2 to stay polite on rate limits and RAM
        if len(subqueries) <= 2:
            batch = await asyncio.gather(
                *[
                    self.search_subquery(sq, analysis.provider_hints, analysis.time_sensitivity, max_results=per_sq_limit)
                    for sq in subqueries
                ]
            )
        else:
            batch = []
            for sq in subqueries:
                batch.append(
                    await self.search_subquery(sq, analysis.provider_hints, analysis.time_sensitivity, max_results=per_sq_limit)
                )

        # Interleave across subqueries so every part of a multi-part question gets represented
        per_sq_lists = [b[0] for b in batch]
        for _, summ in batch:
            provider_summary.extend(summ)

        round_i = 0
        cap = max(max_results, len(subqueries) * 3)
        while len(results_all) < cap:
            progressed = False
            for sq_items in per_sq_lists:
                if round_i < len(sq_items):
                    cand = sq_items[round_i]
                    canon = canonicalize_url(cand.url)
                    if canon not in seen:
                        seen.add(canon)
                        results_all.append(cand)
                        progressed = True
                        if len(results_all) >= cap:
                            break
            if not progressed:
                break
            round_i += 1
        return results_all, provider_summary
