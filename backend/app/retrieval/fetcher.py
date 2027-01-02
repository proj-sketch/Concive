"""Async SSRF-safe document fetcher (HTTPX static-first + optional Blood Browser JS fallback)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from backend.app.core.config import Settings
from backend.app.core.security import canonicalize_url, validate_public_url
from backend.app.retrieval.blood_browser import BloodBrowserProvider, looks_like_js_shell
from backend.app.storage.cache import SQLiteCache

_SKIP_FETCH_DOMAINS = (
    "news.google.com",
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "facebook.com",
    "x.com",
    "twitter.com",
    "linkedin.com",
    "en.wikipedia.org",
    "wikidata.org",
    "arxiv.org",
    "huggingface.co",
    "github.com",
)


def _should_skip_html_fetch(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return any(host == d or host.endswith("." + d) for d in _SKIP_FETCH_DOMAINS)


@dataclass
class FetchOutcome:
    content: str
    content_format: str  # "html", "markdown", or "none"
    status: str          # "fetched_httpx", "blood_browser_markdown", "blocked_robots", "skipped", "failed"
    injection_flagged: bool = False
    fallback_used: bool = False


class SafeDocumentFetcher:
    def __init__(
        self,
        settings: Settings,
        cache: Optional[SQLiteCache] = None,
        blood_browser: Optional[BloodBrowserProvider] = None,
    ):
        self.settings = settings
        self.cache = cache
        self.blood_browser = blood_browser or BloodBrowserProvider(settings)
        self._sem = asyncio.Semaphore(max(1, settings.max_fetch_concurrency))
        self._robots_mem: Dict[str, Optional[RobotFileParser]] = {}

    async def _is_allowed_by_robots(self, client: httpx.AsyncClient, url: str) -> bool:
        parsed = urlsplit(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        robots_url = f"{origin}/robots.txt"
        raw_txt: Optional[str] = None

        if self.cache is not None:
            cached = self.cache.get("robots", origin)
            if isinstance(cached, dict) and "text" in cached:
                raw_txt = cached["text"]

        if raw_txt is None:
            ok, _ = validate_public_url(robots_url, allow_http=True)
            if not ok:
                return False
            try:
                resp = await client.get(robots_url, timeout=3.0, follow_redirects=False)
                if resp.status_code == 200 and "text" in (resp.headers.get("content-type") or "").lower():
                    raw_txt = resp.text[:40_000]
                else:
                    raw_txt = ""
            except Exception:
                raw_txt = ""
            if self.cache is not None:
                self.cache.set("robots", origin, {"text": raw_txt}, ttl_sec=21_600)

        if not raw_txt:
            return True
        rp = RobotFileParser()
        rp.parse(raw_txt.splitlines())
        return rp.can_fetch(self.settings.user_agent, url)

    async def fetch_html(self, url: str, check_robots: bool = True, respect_skip_list: bool = True) -> Tuple[str, str]:
        """Return (html_text, status) where status is 'fetched', 'skipped', 'blocked_robots', or 'failed'."""
        if respect_skip_list and _should_skip_html_fetch(url):
            return "", "skipped"

        canon = canonicalize_url(url)
        if self.cache is not None:
            cached = self.cache.get("doc_html", canon)
            if isinstance(cached, dict) and cached.get("html"):
                return cached["html"], "fetched"

        ok, _ = validate_public_url(url, allow_http=True)
        if not ok:
            return "", "failed"

        async with self._sem:
            headers = {"User-Agent": self.settings.user_agent, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8"}
            timeout = httpx.Timeout(self.settings.fetch_timeout_sec, connect=4.0)
            current = url
            try:
                async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=False) as client:
                    if check_robots and not await self._is_allowed_by_robots(client, current):
                        return "", "blocked_robots"

                    for _ in range(4):
                        ok_hop, _ = validate_public_url(current, allow_http=True)
                        if not ok_hop:
                            return "", "failed"
                        async with client.stream("GET", current) as resp:
                            if resp.status_code in (301, 302, 303, 307, 308):
                                loc = resp.headers.get("location")
                                if not loc:
                                    return "", "failed"
                                current = urljoin(current, loc)
                                continue
                            if resp.status_code != 200:
                                return "", "failed"
                            ctype = (resp.headers.get("content-type") or "").lower()
                            if ctype and not any(k in ctype for k in ("text/html", "application/xhtml", "text/plain")):
                                return "", "failed"
                            chunks: List[bytes] = []
                            total = 0
                            async for chunk in resp.aiter_bytes(chunk_size=16_384):
                                total += len(chunk)
                                chunks.append(chunk)
                                if total >= self.settings.max_document_bytes:
                                    break
                            raw = b"".join(chunks)
                            enc = resp.encoding or "utf-8"
                            text = raw.decode(enc, errors="replace")
                            if self.cache is not None and len(text) >= 120:
                                self.cache.set("doc_html", canon, {"html": text[: self.settings.max_document_bytes]}, ttl_sec=self.settings.doc_cache_ttl_sec)
                            return text, "fetched"
                return "", "failed"
            except Exception:
                return "", "failed"

    async def fetch_document(
        self,
        url: str,
        use_blood_browser: bool = False,
        check_robots: bool = True,
        respect_skip_list: bool = True,
    ) -> FetchOutcome:
        """Static-first retrieval: HTTPX first, optional Blood Browser only on JS shell or failure."""
        if respect_skip_list and _should_skip_html_fetch(url):
            return FetchOutcome("", "none", "skipped")

        html_text, http_status = await self.fetch_html(
            url, check_robots=check_robots, respect_skip_list=False
        )
        if http_status == "blocked_robots":
            # Respect robots.txt strictly — do not bypass using a headless browser.
            return FetchOutcome("", "none", "blocked_robots")

        needs_js = (http_status != "fetched") or looks_like_js_shell(html_text)
        can_use_bb = bool(
            (use_blood_browser or self.settings.blood_browser_enabled)
            and self.blood_browser.is_available()
        )

        if needs_js and can_use_bb:
            md_text, bb_status, flagged = await self.blood_browser.fetch_page(
                url,
                subcommand="markdown",
                main_only=True,
                max_chars=self.settings.max_extracted_chars,
            )
            if bb_status == "ok" and md_text:
                return FetchOutcome(
                    content=md_text,
                    content_format="markdown",
                    status="blood_browser_markdown",
                    injection_flagged=flagged,
                    fallback_used=(http_status != "fetched"),
                )
            # Graceful fallback to whatever static HTTPX retrieved (if any).
            if html_text:
                return FetchOutcome(
                    content=html_text,
                    content_format="html",
                    status="fetched_httpx",
                    fallback_used=True,
                )
            return FetchOutcome("", "none", "failed")

        if html_text and http_status == "fetched":
            return FetchOutcome(content=html_text, content_format="html", status="fetched_httpx")
        return FetchOutcome("", "none", "failed")
