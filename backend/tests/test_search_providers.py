"""Tests for Stage 3: Search orchestrator, fallback, deduplication, health tracking, and SQLite cache."""

import pytest

from backend.app.core.config import Settings
from backend.app.core.query_processor import analyze_query_deterministic
from backend.app.models.schemas import SearchResultItem, SourceType, TimeSensitivity
from backend.app.search.orchestrator import SearchOrchestrator
from backend.app.search.providers.base import SearchProvider
from backend.app.storage.cache import SQLiteCache
from backend.app.storage.database import Database


class _FailingProvider(SearchProvider):
    name = "failing_one"

    async def _search(self, query, limit, time_sensitivity, subquery_id):
        raise RuntimeError("upstream unavailable")


class _StubProvider(SearchProvider):
    def __init__(self, settings, db, name, items):
        self.name = name
        self._items = items
        self.calls = 0
        super().__init__(settings, db)

    async def _search(self, query, limit, time_sensitivity, subquery_id):
        self.calls += 1
        return [it.model_copy(update={"subquery_id": subquery_id, "query": query}) for it in self._items[:limit]]


@pytest.mark.asyncio
async def test_orchestrator_fallback_dedup_and_caching(tmp_path):
    settings = Settings(
        sqlite_path=tmp_path / "rag.db",
        provider_retries=0,
        provider_min_interval_sec=0.0,
        provider_cooldown_sec=30.0,
    )
    db = Database(settings.sqlite_path)
    cache = SQLiteCache(db)

    p_fail = _FailingProvider(settings, db)
    p_good = _StubProvider(
        settings,
        db,
        "good_web",
        [
            SearchResultItem(
                title="Python Releases",
                url="https://www.python.org/downloads/?utm_source=test",
                domain="python.org",
                snippet="Latest stable Python release info.",
                provider="good_web",
                source_type=SourceType.OFFICIAL,
            ),
            SearchResultItem(
                title="Python Releases Duplicate",
                url="https://python.org/downloads",
                domain="python.org",
                snippet="Duplicate URL with tracking removed.",
                provider="good_web",
                source_type=SourceType.OFFICIAL,
            ),
        ],
    )
    orch = SearchOrchestrator(settings, db, cache, providers=[p_fail, p_good])
    analysis = analyze_query_deterministic("What is the latest stable Python release?")
    analysis.provider_hints = ["failing_one", "good_web"]

    hits, summary = await orch.orchestrate(analysis, max_results=5)
    assert len(hits) == 1
    assert p_good.calls >= 1

    # Second call hits SQLite cache without invoking provider again
    calls_before = p_good.calls
    hits2, summary2 = await orch.orchestrate(analysis, max_results=5)
    assert len(hits2) == 1
    assert p_good.calls == calls_before
    assert any(s.get("cached") for s in summary2)

    # Repeated failures trip circuit-breaker health flag
    await p_fail.safe_search("test", 2, TimeSensitivity.STATIC)
    await p_fail.safe_search("test", 2, TimeSensitivity.STATIC)
    health = {h.name: h for h in orch.get_provider_health()}
    assert health["failing_one"].healthy is False
    assert health["good_web"].healthy is True
