"""Abstract search provider with rate limiting, retries, timeouts, and health tracking."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import List, Optional

from backend.app.core.config import Settings
from backend.app.models.schemas import ProviderHealth, SearchResultItem, TimeSensitivity, utc_now_iso
from backend.app.storage.database import Database


class SearchProvider(ABC):
    name: str = "base"
    requires_api_key: bool = False
    notes: str = ""

    def __init__(self, settings: Settings, db: Optional[Database] = None):
        self.settings = settings
        self.db = db
        self._rate_lock = asyncio.Lock()
        self._last_call_ts = 0.0
        self._health = ProviderHealth(
            name=self.name,
            enabled=self.is_configured(),
            configured=self.is_configured(),
            healthy=self.is_configured(),
            requires_api_key=self.requires_api_key,
            notes=self.notes,
        )

    def is_configured(self) -> bool:
        return True

    def is_available(self) -> bool:
        if not self.is_configured():
            return False
        if self._health.cooldown_until and time.time() < self._health.cooldown_until:
            return False
        return True

    def get_health(self) -> ProviderHealth:
        self._health.configured = self.is_configured()
        self._health.enabled = self._health.configured
        if self._health.cooldown_until and time.time() >= self._health.cooldown_until:
            self._health.cooldown_until = None
            self._health.healthy = self._health.configured
        return self._health.model_copy()

    def _record_success(self, latency_ms: float) -> None:
        self._health.healthy = True
        self._health.consecutive_failures = 0
        self._health.cooldown_until = None
        self._health.last_checked = utc_now_iso()
        self._health.last_latency_ms = round(latency_ms, 1)
        self._health.last_error = None
        self._persist_health()

    def _record_failure(self, err: str, latency_ms: float) -> None:
        self._health.consecutive_failures += 1
        self._health.last_checked = utc_now_iso()
        self._health.last_latency_ms = round(latency_ms, 1)
        self._health.last_error = err[:240]
        if self._health.consecutive_failures >= 3:
            self._health.healthy = False
            self._health.cooldown_until = time.time() + self.settings.provider_cooldown_sec
        self._persist_health()

    def _persist_health(self) -> None:
        if self.db is None:
            return
        try:
            self.db.execute(
                """
                INSERT INTO provider_health(name, healthy, consecutive_failures, cooldown_until, last_checked, last_latency_ms, last_error)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                  healthy = excluded.healthy,
                  consecutive_failures = excluded.consecutive_failures,
                  cooldown_until = excluded.cooldown_until,
                  last_checked = excluded.last_checked,
                  last_latency_ms = excluded.last_latency_ms,
                  last_error = excluded.last_error
                """,
                (
                    self.name,
                    1 if self._health.healthy else 0,
                    self._health.consecutive_failures,
                    self._health.cooldown_until,
                    self._health.last_checked,
                    self._health.last_latency_ms,
                    self._health.last_error,
                ),
            )
        except Exception:
            pass

    async def _respect_rate_limit(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            wait = self.settings.provider_min_interval_sec - (now - self._last_call_ts)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call_ts = time.monotonic()

    async def safe_search(
        self,
        query: str,
        limit: int = 5,
        time_sensitivity: TimeSensitivity = TimeSensitivity.STATIC,
        subquery_id: Optional[str] = None,
    ) -> List[SearchResultItem]:
        if not self.is_available():
            return []
        attempts = max(1, 1 + self.settings.provider_retries)
        last_err = ""
        started = time.monotonic()
        for attempt in range(attempts):
            await self._respect_rate_limit()
            try:
                results = await asyncio.wait_for(
                    self._search(query, limit=limit, time_sensitivity=time_sensitivity, subquery_id=subquery_id),
                    timeout=self.settings.search_timeout_sec,
                )
                latency_ms = (time.monotonic() - started) * 1000.0
                self._record_success(latency_ms)
                return results[:limit]
            except asyncio.TimeoutError:
                last_err = f"timeout after {self.settings.search_timeout_sec}s"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < attempts:
                await asyncio.sleep(0.35 * (attempt + 1))
        latency_ms = (time.monotonic() - started) * 1000.0
        self._record_failure(last_err, latency_ms)
        return []

    @abstractmethod
    async def _search(
        self,
        query: str,
        limit: int,
        time_sensitivity: TimeSensitivity,
        subquery_id: Optional[str],
    ) -> List[SearchResultItem]:
        raise NotImplementedError
