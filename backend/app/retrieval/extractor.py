"""Lightweight HTML text & real-date extraction (Trafilatura optional -> BS4 -> stdlib)."""

from __future__ import annotations

import html as html_lib
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Optional, Tuple

from backend.app.core.security import sanitize_untrusted_text

try:
    from bs4 import BeautifulSoup  # type: ignore
    BS4_AVAILABLE = True
except Exception:
    BeautifulSoup = None
    BS4_AVAILABLE = False

try:
    import trafilatura  # type: ignore
    TRAFILATURA_AVAILABLE = True
except Exception:
    trafilatura = None
    TRAFILATURA_AVAILABLE = False

_NOISE_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe", "button"}
_NOISE_CLASS_RE = re.compile(r"\b(?:cookie|consent|banner|breadcrumb|sidebar|menu|navbar|footer|header|share|social|comment|newsletter|promo|ad[-_]?slot|modal)\b", re.I)


def _normalize_date(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s or len(s) < 8:
        return None
    # Accept ISO 8601 dates/timestamps only if parseable — never fabricate!
    iso_try = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_try)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt.year < 1995 or dt.year > 2035:
            return None
        return dt.replace(microsecond=0).isoformat()
    except Exception:
        pass
    m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", s)
    if m:
        return f"{m.group(1)}T00:00:00+00:00"
    return None


def _extract_dates_from_jsonld(raw_json: str) -> Tuple[Optional[str], Optional[str]]:
    pub: Optional[str] = None
    upd: Optional[str] = None
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None, None
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            if not pub and cur.get("datePublished"):
                pub = _normalize_date(str(cur["datePublished"]))
            if not upd and cur.get("dateModified"):
                upd = _normalize_date(str(cur["dateModified"]))
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return pub, upd


class _FallbackHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._capture = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in _NOISE_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in ("p", "li", "article", "h1", "h2", "h3", "td"):
            self._capture = True

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in _NOISE_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in ("p", "li", "article", "h1", "h2", "h3", "td"):
            if self._capture:
                self.parts.append("\n")
            self._capture = False

    def handle_data(self, data):
        if self._skip_depth == 0 and self._capture:
            txt = data.strip()
            if txt:
                self.parts.append(txt + " ")


def extract_article_content(
    raw_html: str,
    max_chars: int = 12_000,
) -> Tuple[str, Optional[str], Optional[str], str, bool]:
    """Return (clean_text, published_at, updated_at, extractor_used, injection_flagged)."""
    if not raw_html:
        return "", None, None, "none", False

    published_at: Optional[str] = None
    updated_at: Optional[str] = None
    text = ""
    extractor = "stdlib"

    if BS4_AVAILABLE:
        soup = BeautifulSoup(raw_html, "html.parser")
        # 1. Extract real dates from JSON-LD, meta tags, and <time datetime="">
        for sc in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
            p, u = _extract_dates_from_jsonld(sc.string or sc.get_text() or "")
            published_at = published_at or p
            updated_at = updated_at or u

        for prop, kind in (
            ("article:published_time", "pub"),
            ("og:published_time", "pub"),
            ("publish-date", "pub"),
            ("pubdate", "pub"),
            ("date", "pub"),
            ("dc.date.issued", "pub"),
            ("article:modified_time", "upd"),
            ("og:updated_time", "upd"),
            ("last-modified", "upd"),
        ):
            tag = soup.find("meta", attrs={"property": re.compile(f"^{re.escape(prop)}$", re.I)}) or soup.find(
                "meta", attrs={"name": re.compile(f"^{re.escape(prop)}$", re.I)}
            )
            if tag and tag.get("content"):
                norm = _normalize_date(tag.get("content"))
                if norm:
                    if kind == "pub" and not published_at:
                        published_at = norm
                    elif kind == "upd" and not updated_at:
                        updated_at = norm

        if not published_at:
            t_tag = soup.find("time", attrs={"datetime": True})
            if t_tag:
                published_at = _normalize_date(t_tag.get("datetime"))

        # 2. Try Trafilatura if installed; otherwise extract clean semantic blocks with BS4
        if TRAFILATURA_AVAILABLE:
            try:
                tf_txt = trafilatura.extract(raw_html, include_comments=False, include_tables=True) or ""
                if len(tf_txt.strip()) >= 120:
                    text = tf_txt.strip()
                    extractor = "trafilatura"
            except Exception:
                pass

        if not text:
            for tag in soup.find_all(list(_NOISE_TAGS)):
                tag.decompose()
            for tag in list(soup.find_all(True)):
                if tag.attrs is None:
                    continue
                cls = " ".join(tag.get("class") or [])
                tid = str(tag.get("id") or "")
                if _NOISE_CLASS_RE.search(f"{cls} {tid}") and tag.name not in ("html", "body", "main", "article"):
                    tag.decompose()
            root = soup.find("article") or soup.find("main") or soup.body or soup
            blocks = []
            for el in root.find_all(["h1", "h2", "h3", "p", "li", "td"]):
                txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
                if len(txt) >= 30:
                    blocks.append(txt)
            text = "\n".join(blocks)
            if len(text) < 80:
                text = re.sub(r"\s+", " ", root.get_text(" ", strip=True))
            extractor = "beautifulsoup4"
    else:
        parser = _FallbackHTMLParser()
        try:
            parser.feed(raw_html)
        except Exception:
            pass
        text = html_lib.unescape("".join(parser.parts))
        extractor = "stdlib"

    clean_text, flagged = sanitize_untrusted_text(text, max_chars=max_chars)
    return clean_text, published_at, updated_at, extractor, flagged
