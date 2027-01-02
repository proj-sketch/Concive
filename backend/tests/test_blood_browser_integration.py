"""REAL Blood Browser integration tests (NOT mocked).

Skipped honestly when no real `blood-browser` binary is installed on this host.
Never fakes JS-rendering verification.
"""

from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.retrieval.blood_browser import BloodBrowserProvider, find_blood_browser_binary

_REAL_BINARY = find_blood_browser_binary()


@pytest.mark.asyncio
@pytest.mark.skipif(not _REAL_BINARY, reason="Real blood-browser binary is not installed on this machine")
async def test_real_blood_browser_static_page(tmp_path):
    provider = BloodBrowserProvider(Settings(sqlite_path=tmp_path / "rag.db", blood_browser_enabled=True))
    txt, status, _ = await provider.fetch_page("https://example.com", subcommand="markdown")
    assert status == "ok"
    assert "Example Domain" in txt


@pytest.mark.asyncio
@pytest.mark.skipif(not _REAL_BINARY, reason="Real blood-browser binary is not installed on this machine")
async def test_real_blood_browser_js_rendered_page(tmp_path):
    provider = BloodBrowserProvider(Settings(sqlite_path=tmp_path / "rag.db", blood_browser_enabled=True))
    txt, status, _ = await provider.fetch_page("https://quotes.toscrape.com/js/", subcommand="markdown")
    assert status == "ok"
    assert len(txt) >= 100
