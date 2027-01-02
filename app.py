"""
Concive by Ramanujan server (zero external dependencies).

Serves the web dashboard at http://localhost:8000 and proxies streaming chat
requests to your local Ollama instance at http://localhost:11434.

Usage:
    python app.py
"""

import html
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional, Tuple
from urllib.parse import parse_qs, quote, urlsplit

try:
    import tinyasr  # type: ignore

    TINYASR_AVAILABLE = True
except ImportError:
    tinyasr = None
    TINYASR_AVAILABLE = False

try:
    from faster_whisper import WhisperModel  # type: ignore

    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    FASTER_WHISPER_AVAILABLE = False

HOST = "127.0.0.1"
PORT = 8000
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "lfm2.5-thinking:latest"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ENV_FILE_PATH = os.path.join(BASE_DIR, ".env")
GROQ_API_BASE = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "groq:openai/gpt-oss-120b"
GROQ_TITLE_MODEL = "qwen/qwen3.8-27b"
GROQ_CLOUD_MODELS = [
    "groq:openai/gpt-oss-120b",
    "groq:qwen/qwen3.8-27b",
]

MAX_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MiB
MAX_MESSAGES = 500
MAX_MODEL_LEN = 200
TITLE_NUM_PREDICT = 64
TINYASR_DEFAULT_MODEL = "hi-mr-ur"
TINYASR_DEFAULT_LANGUAGE = "hi"

ALLOWED_ROLES = {"system", "user", "assistant"}
ALLOWED_MODES = {"chat", "deep-work"}
ALLOWED_SPEED_MODES = {"Turbo", "Balanced", "Careful"}
ALLOWED_WEB_MODES = {"auto", "on", "off"}

EFFORT_PROFILES = {
    "Low": {
        "temperature": 0.25,
        "groq_max_tokens": 1024,
        "ollama_num_predict": 512,
        "ollama_num_ctx": 2048,
        "gpt_oss_reasoning": "low",
        "ollama_think_level": "low",
        "max_queries": 0,
        "max_results": 0,
        "fetch_pages": 0,
        "summary": "Fast · direct",
        "depth_instruction": "Respond directly and concisely.",
    },
    "Medium": {
        "temperature": 0.35,
        "groq_max_tokens": 2048,
        "ollama_num_predict": 1536,
        "ollama_num_ctx": 4096,
        "gpt_oss_reasoning": "medium",
        "ollama_think_level": "medium",
        "max_queries": 1,
        "max_results": 3,
        "fetch_pages": 1,
        "summary": "Balanced · up to 3 sources",
        "depth_instruction": "Provide a clear, well-structured answer with appropriate detail.",
    },
    "High": {
        "temperature": 0.40,
        "groq_max_tokens": 4096,
        "ollama_num_predict": 2048,
        "ollama_num_ctx": 6144,
        "gpt_oss_reasoning": "high",
        "ollama_think_level": "high",
        "max_queries": 2,
        "max_results": 5,
        "fetch_pages": 2,
        "summary": "Thorough · up to 5 sources",
        "depth_instruction": "Provide a thorough, structured explanation with clear reasoning and concrete examples.",
    },
    "Extra": {
        "temperature": 0.40,
        "groq_max_tokens": 6144,
        "ollama_num_predict": 3072,
        "ollama_num_ctx": 8192,
        "gpt_oss_reasoning": "high",
        "ollama_think_level": "high",
        "max_queries": 3,
        "max_results": 7,
        "fetch_pages": 3,
        "summary": "Deep · up to 7 sources",
        "depth_instruction": "Provide deep, methodical analysis covering architecture, mechanisms, edge cases, and trade-offs with concrete examples.",
    },
    "Max": {
        "temperature": 0.35,
        "groq_max_tokens": 8192,
        "ollama_num_predict": 4096,
        "ollama_num_ctx": 8192,
        "gpt_oss_reasoning": "high",
        "ollama_think_level": "high",
        "max_queries": 4,
        "max_results": 9,
        "fetch_pages": 4,
        "summary": "Maximum · up to 9 sources",
        "depth_instruction": "Provide a comprehensive, rigorous answer with step-by-step reasoning, comparisons, practical guidance, alternatives, and explicit caveats where uncertain.",
    },
}

EFFORT_OPTIONS_MAP = {
    name: {
        "temperature": cfg["temperature"],
        "num_predict": cfg["ollama_num_predict"],
        "num_ctx": cfg["ollama_num_ctx"],
        "groq_max_tokens": cfg["groq_max_tokens"],
        "reasoning_effort": cfg["gpt_oss_reasoning"],
    }
    for name, cfg in EFFORT_PROFILES.items()
}

EFFORT_SEARCH_CONFIG = {
    name: {
        "max_queries": cfg["max_queries"],
        "max_results": cfg["max_results"],
        "fetch_pages": cfg["fetch_pages"],
        "summary": cfg["summary"],
    }
    for name, cfg in EFFORT_PROFILES.items()
}

GROQ_MODEL_META = {
    "groq:openai/gpt-oss-120b": {
        "provider": "groq",
        "thinking_mode": "effort",
        "thinking_values": ["low", "medium", "high"],
        "thinking_default": "medium",
        "supports_web_tool": True,
    },
    "groq:qwen/qwen3.8-27b": {
        "provider": "groq",
        "thinking_mode": "toggle",
        "thinking_values": ["none", "default"],
        "thinking_default": "default",
        "supports_web_tool": False,
    },
}

_PURE_LOCAL_TASK_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+)?"
    r"(?:write|implement|code|refactor|debug|fix|optimize|convert|translate|rewrite|paraphrase|"
    r"summarize|proofread|explain\s+how\s+(?:a|an|the)?\s*(?:binary search|quicksort|mergesort|"
    r"recursion|hash ?map|linked list|stack|queue|bfs|dfs|transformer|attention|backprop|"
    r"gradient descent|tcp|http|dns|oauth|rest|sql|joins?|closures?|promises?|async)|"
    r"solve|calculate|derive|prove|evaluate|simplify|factor)\b",
    re.I,
)
_EXPLICIT_SEARCH_RE = re.compile(
    r"\b(?:search\s+(?:the\s+web|online|on\s+(?:the\s+)?(?:web|internet|google)|for|about)|"
    r"look\s+up|google\s+(?:this|it|that|for)?|browse\s+(?:the\s+web|online)|"
    r"web\s+search|find\s+sources|verify\s+online|check\s+online|cite\s+sources)\b|https?://",
    re.I,
)
_VOLATILE_FACT_RE = re.compile(
    r"\b(?:current|currently|latest|today|today's|tomorrow|yesterday|tonight|right now|live|"
    r"score|scores|standings|points\s+table|top\s+of\s+the\s+table|upcoming|"
    r"next\s+(?:match|game|series|tour|fixture|season|episode|movie|film|release|iphone|android|update|election|world\s+cup|olympics?|ipl|test|odi|t20i?|cricket)|"
    r"fixtures?|schedule|captain|vice[- ]captain|skipper|head\s+coach|coach|manager|"
    r"president|prime\s+minister|chief\s+minister|governor|chancellor|chairman|chairperson|mayor|senator|ambassador|minister|"
    r"ceo|cfo|cto|richest|tallest|largest|price|stock|market\s+cap|weather|forecast|breaking|news|"
    r"released?|release\s+date|coming\s+out|out\s+now|launch(?:es|ed|ing)?|"
    r"new\s+(?:gpt|claude|gemini|llama|qwen|iphone|android|model|version)|"
    r"who\s+won|won\s+the|when\s+does\b.{1,40}\bstart|world\s+cup|ipl|olympics?|oscars?|grammys?|nobel|"
    r"this\s+week|this\s+month|this\s+year|this\s+season|202[5-9]|203[0-5]|"
    r"diwali|holi|holika|eid|christmas|ramadan|navratri|dussehra|election|winner)\b",
    re.I,
)
_LOW_SIGNAL_SOCIAL_DOMAINS = (
    "instagram.com",
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "facebook.com",
    "pinterest.com",
    "threads.net",
)
_NOVEL_ENTITY_CUE_RE = re.compile(
    r"\b(?:hrm|hierarchical reasoning|loop-llm|looped transformer|paper|arxiv|benchmark|"
    r"sota|release notes|changelog|cve-\d+|version \d+\.\d+|api docs?|pricing)\b",
    re.I,
)

SEARCH_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Concive/1.0"
_GREETING_RE = re.compile(r"^(hi|hey|hello|yo|thanks|thank you|ok|okay|bye|good morning|good evening|good night)[!.?]*$", re.I)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|can you|could you|would you|tell me|give me|find out|search for|look up|i want to know|do you know)\s+)+",
    re.I,
)
_SPLIT_CLAUSE_RE = re.compile(
    r"[?;]+|\s+\balso\b\s+|\s+\band\b\s+(?=(?:when|where|who|what|which|how|why|is|are|was|were|will|does|do|did|can|could|with|whom)\b)",
    re.I,
)
_STOP_WORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "at", "by", "from", "with", "about",
    "is", "are", "was", "were", "be", "been", "being", "am", "will", "would", "shall", "should",
    "can", "could", "may", "might", "do", "does", "did", "have", "has", "had",
    "who", "what", "when", "where", "which", "whom", "whose", "why", "how",
    "me", "my", "you", "your", "us", "our", "we", "they", "them", "their", "it", "its",
    "this", "that", "these", "those", "there", "here", "and", "or", "but", "if", "then",
    "also", "just", "very", "please", "tell", "give", "show", "know", "say",
    "current", "currently", "right", "now",
}
_TIME_SENSITIVE_RE = re.compile(
    r"\b(?:current|currently|latest|today|tomorrow|yesterday|tonight|now|next|upcoming|schedule|"
    r"news|score|scores|live|standing|standings|captain|president|prime minister|ceo|price|stock|"
    r"weather|release|recent|recently|this week|this month|this year|who is|when is|when will|"
    r"202[5-9]|203[0-5])\b",
    re.I,
)
_TECH_QUERY_RE = re.compile(
    r"\b(?:python|javascript|typescript|rust|golang|go|java|cpp|c\+\+|linux|docker|kubernetes|"
    r"github|git|api|llm|ollama|model|ai|openai|claude|gemini|framework|database|sql|postgres|"
    r"algorithm|software|browser|react|vue|node|npm|compiler|benchmark|startup|cloud|server|http|"
    r"css|html|code|coding|programming|library|package|release notes|vuln|cve)\b",
    re.I,
)
_WIKI_CURID_RE = re.compile(r"^https://en\.wikipedia\.org/\?curid=(\d+)")


_BOILERPLATE_RE = re.compile(
    r"(?:whatsapp channel|listen to this article|subscribe to|all rights reserved|"
    r"cookie policy|follow us on|catch all the business news|sign up for|download the app|"
    r"economic times prime|privacy policy|terms of service)",
    re.I,
)
_DATE_MENTION_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.I,
)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._block_tag = None
        self._block_buf = []
        self.blocks = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "nav", "footer", "header", "aside"):
            self._skip_depth += 1
        elif tag in ("p", "li") and self._skip_depth == 0:
            self._block_tag = tag
            self._block_buf = []

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "nav", "footer", "header", "aside") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag == self._block_tag and self._block_buf is not None:
            txt = re.sub(r"\s+", " ", " ".join(self._block_buf)).strip()
            if len(txt) >= 25 and not _BOILERPLATE_RE.search(txt):
                self.blocks.append(txt)
            self._block_tag = None
            self._block_buf = []

    def handle_data(self, data):
        if self._skip_depth == 0:
            txt = data.strip()
            if txt:
                self.parts.append(txt)
                if self._block_tag:
                    self._block_buf.append(txt)

    def get_text(self, limit: int = 1000, query_terms: Optional[list] = None) -> str:
        if self.blocks:
            if query_terms:
                scored = []
                for idx, blk in enumerate(self.blocks):
                    bl = blk.lower()
                    hits = sum(1 for t in query_terms if t in bl)
                    if hits == 0:
                        continue
                    date_bonus = 1 if _DATE_MENTION_RE.search(blk) else 0
                    scored.append((hits + date_bonus, -idx, idx, blk))
                if scored:
                    scored.sort(reverse=True)
                    chosen = sorted(scored[:6], key=lambda item: item[2])
                    return re.sub(r"\s+", " ", " ".join(item[3] for item in chosen)).strip()[:limit]
                return ""
            return re.sub(r"\s+", " ", " ".join(self.blocks)).strip()[:limit]
        return re.sub(r"\s+", " ", " ".join(self.parts)).strip()[:limit]


def _strip_tags(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(cleaned)).strip()


def _domain_of(url: str) -> str:
    try:
        host = urlsplit(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def _collapse_repeated_words(text: str) -> str:
    tokens = text.split()
    out = []
    for tok in tokens:
        if out and tok.lower() == out[-1].lower():
            continue
        out.append(tok)
    return " ".join(out)


def _extract_keywords(text: str) -> list:
    cleaned = _FILLER_PREFIX_RE.sub("", text.strip())
    cleaned = re.sub(r"[^\w\s'.+-]", " ", cleaned)
    cleaned = _collapse_repeated_words(cleaned)
    words = []
    seen = set()
    for raw in cleaned.split():
        norm = raw.strip("'.+-").lower()
        if not norm or len(norm) < 2 or norm in _STOP_WORDS:
            continue
        # Deduplicate repeated nouns inside a single query (e.g., "cricket ... cricket")
        if norm in seen:
            continue
        seen.add(norm)
        words.append(norm)
    return words


def is_time_sensitive_query(prompt: str) -> bool:
    return bool(_TIME_SENSITIVE_RE.search(prompt or ""))


_CLOCK_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|can you|could you|would you|tell me|give me|do you know)\s+)+",
    re.I,
)
_CLOCK_QUESTION_RE = re.compile(
    r"^(?:(?:what\s+is|what's|whats|what|which)\s+)?(?:the\s+)?",
    re.I,
)
_CLOCK_ONLY_RE = re.compile(
    r"^(?:"
    r"(?:todays|today|current|local|this)\s+(?:date|day|time|month|year)(?:\s+and\s+(?:date|day|time))?(?:\s+(?:today|now|right now|currently|please))?"
    r"|(?:date|day|time|month|year)(?:\s+and\s+(?:date|day|time))?(?:\s+of\s+the\s+week)?(?:\s+(?:is\s+it|is\s+today|it\s+is|today|now|right\s+now|currently))+"
    r"|(?:date|day|time)(?:\s+and\s+(?:date|day|time))?"
    r")$",
    re.I,
)


def is_clock_only_query(prompt: str) -> bool:
    """Return True for pure local-clock questions (date, day, time, month, year)."""
    clean = re.sub(r"\s+", " ", (prompt or "").strip()).strip(" ?!.,;:")
    if not clean:
        return False
    clean = _CLOCK_PREFIX_RE.sub("", clean).strip()
    clean = _CLOCK_QUESTION_RE.sub("", clean).strip()
    clean = re.sub(r"\bthe\s+", "", clean, flags=re.I)
    clean = clean.replace("'", "").replace("\u2019", "")
    clean = re.sub(r"\s+", " ", clean).strip(" ?!.,;:")
    return bool(_CLOCK_ONLY_RE.match(clean))


def format_local_clock_context(now: Optional[datetime] = None) -> str:
    """Format the machine's current local date, time, and timezone for grounding."""
    local_now = now or datetime.now().astimezone()
    if local_now.tzinfo is None:
        local_now = local_now.astimezone()
    tz_label = local_now.strftime("%Z").strip()
    offset = local_now.strftime("%z")
    offset_fmt = f"UTC{offset[:3]}:{offset[3:]}" if offset and len(offset) == 5 else ""
    tz_display = f"{tz_label} ({offset_fmt})" if tz_label and offset_fmt else (offset_fmt or tz_label)
    ts = local_now.strftime("%A, %B %d, %Y at %I:%M %p")
    if tz_display:
        ts = f"{ts} {tz_display}"
    return (
        f"Current local date and time: {ts}. "
        "Answer directly and concisely using this exact local clock. "
        "Do not claim an outdated knowledge cutoff."
    )


def _is_tech_query(prompt: str) -> bool:
    return bool(_TECH_QUERY_RE.search(prompt or ""))


def build_search_queries(prompt: str, max_queries: int = 2) -> list:
    """Turn a conversational (possibly multi-part) prompt into focused keyword queries."""
    raw = re.sub(r"\s+", " ", (prompt or "").strip())
    if not raw:
        return []
    raw = _collapse_repeated_words(raw)
    raw = _FILLER_PREFIX_RE.sub("", raw).strip()

    limit = max(1, min(int(max_queries or 1), 4))
    clauses = [c.strip() for c in _SPLIT_CLAUSE_RE.split(raw) if c.strip()]
    queries = []
    anchor_words = []
    seen_queries = set()

    for clause in clauses:
        kws = _extract_keywords(clause)
        if not kws:
            continue
        # Prefer dropping generic trailing words if query is long
        if not anchor_words:
            # Keep salient entity words (excluding "next", "match", "date", etc.) as anchors for follow-up clauses
            generic = {"next", "latest", "match", "date", "time", "venue", "schedule", "opponent", "captain", "team"}
            anchor_words = [w for w in kws if w not in generic][:4] or kws[:3]
        elif len(kws) <= 3 and not any(a in kws for a in anchor_words):
            # If the follow-up clause specifies its own year (e.g. "and in 2027"), drop bare years from inherited anchors.
            clause_has_year = any(re.match(r"^(?:19|20)\d{2}$", w) for w in kws)
            inherited = [w for w in anchor_words if not (clause_has_year and re.match(r"^(?:19|20)\d{2}$", w))]
            kws = inherited + [w for w in kws if w not in inherited]
        elif len(kws) >= 2 and anchor_words and not any(a in kws for a in anchor_words[:2]):
            clause_has_year = any(re.match(r"^(?:19|20)\d{2}$", w) for w in kws)
            inherited = [w for w in anchor_words[:2] if not (clause_has_year and re.match(r"^(?:19|20)\d{2}$", w))]
            kws = inherited + kws

        q = " ".join(kws[:8]).strip()
        if q and q not in seen_queries:
            seen_queries.add(q)
            queries.append(q)
        if len(queries) >= limit:
            break

    if not queries:
        fallback = " ".join(_extract_keywords(raw)[:8]) or raw[:120]
        queries = [fallback]

    return queries[:limit]


def should_auto_search(prompt: str, effort: str) -> bool:
    cfg = EFFORT_SEARCH_CONFIG.get(effort) or EFFORT_SEARCH_CONFIG["Low"]
    if cfg["max_results"] <= 0:
        return False
    clean = (prompt or "").strip()
    if len(clean) < 4 or _GREETING_RE.match(clean):
        return False
    if is_clock_only_query(clean):
        return False
    words = clean.split()
    if len(words) <= 2 and "?" not in clean and effort == "Medium":
        return False
    return True


def _parse_pubdate(raw_date: str) -> Tuple[str, float]:
    raw_date = (raw_date or "").strip()
    if not raw_date:
        return "", 0.0
    try:
        dt = parsedate_to_datetime(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.strftime("%b %d, %Y"), dt.timestamp()
    except Exception:
        return "", 0.0


def _unwrap_rss_link(link: str) -> str:
    """Extract the real destination URL from Bing News RSS redirect links."""
    try:
        parsed = urlsplit(link)
        if parsed.netloc.lower().endswith("bing.com") and "/news/apiclick" in parsed.path.lower():
            target = (parse_qs(parsed.query).get("url") or [""])[0].strip()
            if target.startswith(("http://", "https://")):
                return target
    except Exception:
        pass
    return link


def _parse_rss_items(xml_bytes: bytes, source_name: str, limit: int = 5) -> list:
    results = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return results

    for item in root.findall(".//item"):
        if len(results) >= limit:
            break
        title = _strip_tags(item.findtext("title") or "")
        raw_link = (item.findtext("link") or "").strip()
        if not title or not raw_link or not raw_link.startswith(("http://", "https://")):
            continue
        link = _unwrap_rss_link(raw_link)
        desc = _strip_tags(item.findtext("description") or "")
        pub_raw = item.findtext("pubDate") or ""
        published, pub_ts = _parse_pubdate(pub_raw)
        source_el = item.find("source")
        publisher = _strip_tags(source_el.text or "") if source_el is not None and source_el.text else ""
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -(len(publisher) + 3)].strip()
        if desc and desc.lower() == title.lower():
            desc = ""
        # Remove duplicated "Title Publisher" boilerplate Google News puts inside description
        if publisher and desc.endswith(publisher):
            desc = desc[: -len(publisher)].strip()
        domain = publisher or _domain_of(link)
        snippet = desc[:420] if desc else title
        results.append(
            {
                "title": title,
                "url": link,
                "domain": domain,
                "snippet": snippet,
                "published": published,
                "source": source_name,
                "_pub_ts": pub_ts,
            }
        )
    return results


def _search_google_news_rss(query: str, limit: int = 5) -> list:
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=6) as resp:
        xml_bytes = resp.read(500_000)
    return _parse_rss_items(xml_bytes, "google_news", limit=limit)


def _search_bing_news_rss(query: str, limit: int = 5) -> list:
    url = f"https://www.bing.com/news/search?q={quote(query)}&format=rss"
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=6) as resp:
        xml_bytes = resp.read(500_000)
    return _parse_rss_items(xml_bytes, "bing_news", limit=limit)


def _search_bing_web_rss(query: str, limit: int = 5) -> list:
    url = f"https://www.bing.com/search?q={quote(query)}&format=rss"
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=6) as resp:
        xml_bytes = resp.read(500_000)
    items = _parse_rss_items(xml_bytes, "bing_web", limit=limit)
    # Bing Web RSS pubDate reflects crawl time, not article publication date.
    for item in items:
        item["published"] = ""
        item["_pub_ts"] = 0.0
    return items


def _search_wikipedia(query: str, limit: int = 4) -> list:
    url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
        f"&srlimit={max(1, min(limit, 8))}&srsearch={quote(query)}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    for hit in (data.get("query") or {}).get("search") or []:
        title = (hit.get("title") or "").strip()
        page_id = hit.get("pageid")
        if not title or not page_id:
            continue
        link = f"https://en.wikipedia.org/?curid={page_id}"
        results.append(
            {
                "title": title,
                "url": link,
                "domain": "en.wikipedia.org",
                "snippet": _strip_tags(hit.get("snippet") or "")[:360],
                "published": "",
                "source": "wikipedia",
                "_pub_ts": 0.0,
            }
        )
    return results


def _search_ddg_instant(query: str, limit: int = 3) -> list:
    url = f"https://api.duckduckgo.com/?format=json&no_html=1&skip_disambig=1&q={quote(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    abstract = (data.get("AbstractText") or "").strip()
    abstract_url = (data.get("AbstractURL") or "").strip()
    if abstract and abstract_url:
        results.append(
            {
                "title": (data.get("Heading") or query).strip(),
                "url": abstract_url,
                "domain": _domain_of(abstract_url),
                "snippet": abstract[:420],
                "published": "",
                "source": "duckduckgo",
                "_pub_ts": 0.0,
            }
        )
    for topic in data.get("RelatedTopics") or []:
        if len(results) >= limit:
            break
        if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
            link = str(topic["FirstURL"])
            text = _strip_tags(topic["Text"])
            title = text.split(" - ", 1)[0][:90]
            results.append(
                {
                    "title": title,
                    "url": link,
                    "domain": _domain_of(link),
                    "snippet": text[:360],
                    "published": "",
                    "source": "duckduckgo",
                    "_pub_ts": 0.0,
                }
            )
    return results[:limit]


def _search_hacker_news(query: str, limit: int = 4) -> list:
    url = f"https://hn.algolia.com/api/v1/search?hitsPerPage={max(1, min(limit, 8))}&query={quote(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    for hit in data.get("hits") or []:
        link = (hit.get("url") or "").strip()
        title = (hit.get("title") or "").strip()
        if not link or not title or not link.startswith(("http://", "https://")):
            continue
        results.append(
            {
                "title": title,
                "url": link,
                "domain": _domain_of(link),
                "snippet": _strip_tags(hit.get("story_text") or "")[:300] or f"Discussed on Hacker News ({hit.get('points', 0)} pts).",
                "published": "",
                "source": "hn",
                "_pub_ts": 0.0,
            }
        )
    return results


_EXPLICIT_URL_RE = re.compile(r"https://[^\s<>\"')]+", re.I)
_SENSITIVE_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "HOME",
    "COMSPEC",
    "PATHEXT",
    "SYSTEMDRIVE",
)


def find_blood_browser_binary() -> str:
    override = (os.environ.get("BLOOD_BROWSER_PATH") or _read_dotenv_value("BLOOD_BROWSER_PATH")).strip()
    if override and os.path.isfile(override):
        return override
    on_path = shutil.which("blood-browser")
    if on_path:
        return on_path
    local_app = os.environ.get("LOCALAPPDATA") or ""
    if local_app:
        win_default = os.path.join(local_app, "Programs", "Blood Browser", "blood-browser.exe")
        if os.path.isfile(win_default):
            return win_default
    return ""


def is_blood_browser_env_enabled() -> bool:
    raw = (os.environ.get("BLOOD_BROWSER_ENABLED") or _read_dotenv_value("BLOOD_BROWSER_ENABLED")).strip().lower()
    return raw in ("1", "true", "yes", "on")


def build_blood_browser_status() -> dict:
    binary = find_blood_browser_binary()
    return {
        "installed": bool(binary),
        "enabled_by_env": is_blood_browser_env_enabled(),
        "path": binary,
    }


def _sanitized_subprocess_env() -> dict:
    env = {k: os.environ[k] for k in _SENSITIVE_ENV_ALLOWLIST if k in os.environ}
    env["BLOOD_BROWSER_NO_UPDATE_NOTIFIER"] = "1"
    return env


def _is_ip_public(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_safe_public_https_url(url: str) -> bool:
    try:
        parsed = urlsplit((url or "").strip())
    except Exception:
        return False
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower().rstrip(".")
    if not host or host in ("localhost", "ip6-localhost") or host.endswith(".local"):
        return False
    # Reject bare literal private/loopback IPs without DNS lookup.
    try:
        ipaddress.ip_address(host)
        return _is_ip_public(host)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return False
    if not infos:
        return False
    return all(_is_ip_public(info[4][0]) for info in infos)


def _fetch_page_markdown_blood_browser(url: str, limit: int = 1200, timeout: int = 8) -> str:
    binary = find_blood_browser_binary()
    if not binary or not _is_safe_public_https_url(url):
        return ""
    try:
        proc = subprocess.run(
            [binary, "markdown", url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            shell=False,
            env=_sanitized_subprocess_env(),
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    if proc.returncode != 0:
        return ""
    raw = (proc.stdout or "").strip()
    if not raw:
        return ""
    # Collapse excessive blank lines while keeping Markdown structure intact.
    cleaned = re.sub(r"\n{3,}", "\n\n", raw).strip()
    return cleaned[:limit]


def _extract_explicit_urls(prompt: str, max_urls: int = 2) -> list:
    found = []
    seen = set()
    for match in _EXPLICIT_URL_RE.findall(prompt or ""):
        cleaned = match.rstrip(".,;:!?]")
        if cleaned and cleaned not in seen and _is_safe_public_https_url(cleaned):
            seen.add(cleaned)
            found.append(cleaned)
        if len(found) >= max_urls:
            break
    return found


def _fetch_page_excerpt(
    url: str,
    limit: int = 1000,
    query_terms: Optional[list] = None,
    use_blood_browser: bool = False,
) -> str:
    if not url.startswith("https://"):
        return ""
    if "news.google.com/rss/articles/" in url:
        return ""
    wiki_match = _WIKI_CURID_RE.match(url)
    if wiki_match:
        page_id = wiki_match.group(1)
        api_url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
            f"&explaintext=1&exintro=1&pageids={page_id}&format=json"
        )
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": SEARCH_USER_AGENT})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            page = ((data.get("query") or {}).get("pages") or {}).get(page_id) or {}
            extract = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
            return extract[:limit]
        except Exception:
            return ""
    if use_blood_browser:
        md = _fetch_page_markdown_blood_browser(url, limit=limit)
        if md and len(md) >= 80:
            return md
    try:
        if not _is_safe_public_https_url(url):
            return ""
        req = urllib.request.Request(url, headers={"User-Agent": SEARCH_USER_AGENT})
        with urllib.request.urlopen(req, timeout=4) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" not in ctype:
                return ""
            raw = resp.read(200_000).decode("utf-8", errors="replace")
        parser = _TextExtractor()
        parser.feed(raw)
        return parser.get_text(limit=limit, query_terms=query_terms)
    except Exception:
        return ""


def _query_overlap(item: dict, query_terms: list) -> float:
    if not query_terms:
        return 0.0
    hay = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
    hits = 0
    for term in query_terms:
        if re.search(rf"\b{re.escape(term)}\b", hay):
            hits += 1
        elif len(term) > 4 and term.endswith("s") and re.search(rf"\b{re.escape(term[:-1])}\b", hay):
            hits += 1
    return hits / len(query_terms)


def _score_search_item(item: dict, query_terms: list, time_sensitive: bool, now_ts: float) -> float:
    overlap = _query_overlap(item, query_terms)
    item["_overlap"] = overlap

    score = overlap * 10.0
    pub_ts = float(item.get("_pub_ts") or 0.0)
    src = item.get("source") or ""
    title_clean = (item.get("title") or "").strip()
    snip_clean = (item.get("snippet") or "").strip()
    has_real_snippet = bool(snip_clean) and snip_clean.lower() != title_clean.lower() and len(snip_clean) >= 40

    # Reward results that contain real answer text; demote headline-only entries.
    if has_real_snippet:
        score += 3.5
    else:
        score -= 2.5

    if src == "bing_web" and overlap >= 0.75:
        score += 4.5
    elif time_sensitive:
        if src == "bing_news":
            score += 3.0
        elif src == "google_news":
            score += 1.5
        elif src == "wikipedia":
            score -= 2.0
    else:
        if src in ("duckduckgo", "wikipedia"):
            score += 2.0

    if pub_ts > 0:
        age_days = max(0.0, (now_ts - pub_ts) / 86400.0)
        if age_days <= 30:
            score += 3.0 if time_sensitive else 1.0
        elif age_days <= 180:
            score += 2.0 if time_sensitive else 0.7
        elif age_days <= 365:
            score += 0.8

    # Demote low-signal social/video pages on factual queries unless the user asked about them.
    dom = (item.get("domain") or "").lower()
    if dom.startswith("www."):
        dom = dom[4:]
    elif dom.startswith("m."):
        dom = dom[2:]
    is_social = any(dom == d or dom.endswith("." + d) for d in _LOW_SIGNAL_SOCIAL_DOMAINS)
    if is_social and not any(d.split(".")[0] in query_terms for d in _LOW_SIGNAL_SOCIAL_DOMAINS if dom == d or dom.endswith("." + d)):
        score -= 5.5

    # Slight boost when the title itself matches multiple terms
    title_l = title_clean.lower()
    score += sum(0.8 for term in query_terms if term in title_l or (len(term) > 4 and term[:-1] in title_l))
    return score


def _clean_public_source(item: dict) -> dict:
    return {
        "title": item.get("title") or "",
        "url": item.get("url") or "",
        "domain": item.get("domain") or "",
        "snippet": item.get("snippet") or "",
        "published": item.get("published") or "",
        "source": item.get("source") or "",
    }


def _clean_tavily_snippet(raw: str, limit: int = 900, title: str = "") -> str:
    txt = _strip_tags(str(raw or ""))
    # Drop leading markdown heading hashes/noise so answer sentences fit inside the snippet budget.
    txt = re.sub(r"(?:^|\s)#{1,6}\s+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    clean_title = re.sub(r"\s+", " ", str(title or "")).strip()
    if clean_title and len(txt) > len(clean_title) + 20 and txt.lower().startswith(clean_title.lower()):
        txt = txt[len(clean_title):].lstrip(" -–—:|•·")
    return txt[:limit]


def _tavily_post(payload: dict) -> list:
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": SEARCH_USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    for item in data.get("results") or []:
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        snippet = _clean_tavily_snippet(item.get("content") or "", limit=900, title=title)
        if not url or not title:
            continue
        pub_raw = str(item.get("published_date") or "").strip()
        published, pub_ts = _parse_pubdate(pub_raw)
        if not published and pub_raw:
            published = pub_raw[:24]
        results.append(
            {
                "title": title,
                "url": url,
                "domain": _domain_of(url),
                "snippet": snippet or title,
                "published": published,
                "source": "tavily",
                "_pub_ts": pub_ts,
                "_tavily_score": float(item.get("score") or 0.0),
            }
        )
    return results


def _search_tavily(
    query: str,
    limit: int = 5,
    time_sensitive: bool = False,
    advanced: bool = False,
) -> list:
    api_key = get_tavily_api_key()
    if not api_key:
        return []
    base = {
        "api_key": api_key,
        "query": query,
        "max_results": max(1, min(limit, 10)),
        "search_depth": "advanced" if advanced else "basic",
        "include_answer": False,
    }
    if time_sensitive:
        has_explicit_old_year = bool(re.search(r"\b202[0-6]\b", query or ""))
        # Prefer fresh news with real published_date timestamps first, widening if thin.
        primary = dict(base, topic="news", time_range="year" if has_explicit_old_year else "month")
        results = _tavily_post(primary)
        if len(results) < 2 and not has_explicit_old_year:
            wider = _tavily_post(dict(base, topic="news", time_range="year"))
            seen = {r["url"] for r in results}
            for item in wider:
                if item["url"] not in seen:
                    results.append(item)
                    seen.add(item["url"])
        if len(results) < 2:
            general = _tavily_post(base)
            seen = {r["url"] for r in results}
            for item in general:
                if item["url"] not in seen:
                    results.append(item)
                    seen.add(item["url"])
        return results[:max(1, min(limit, 10))]
    return _tavily_post(base)


def _search_brave(query: str, limit: int = 5) -> list:
    api_key = get_brave_api_key()
    if not api_key:
        return []
    url = f"https://api.search.brave.com/res/v1/web/search?q={quote(query)}&count={max(1, min(limit, 10))}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
            "User-Agent": SEARCH_USER_AGENT,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=7) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results = []
    for item in ((data.get("web") or {}).get("results") or []):
        link = str(item.get("url") or "").strip()
        title = _strip_tags(str(item.get("title") or ""))
        snippet = _strip_tags(str(item.get("description") or ""))[:600]
        if not link or not title:
            continue
        results.append(
            {
                "title": title,
                "url": link,
                "domain": _domain_of(link),
                "snippet": snippet or title,
                "published": str(item.get("page_age") or item.get("age") or "").strip(),
                "source": "brave",
                "_pub_ts": 0.0,
            }
        )
    return results


def _is_headline_only(item: dict) -> bool:
    title = re.sub(r"[^a-z0-9]+", " ", (item.get("title") or "").lower()).strip()
    snip = re.sub(r"[^a-z0-9]+", " ", (item.get("snippet") or "").lower()).strip()
    if not snip or len(snip) < 45:
        return True
    if title and (snip == title or snip.startswith(title) and len(snip) <= len(title) + 25):
        return True
    return False


def active_search_provider() -> str:
    if get_tavily_api_key():
        return "tavily"
    if get_brave_api_key():
        return "brave"
    return "stdlib"


def build_search_status() -> dict:
    tav = get_tavily_api_key()
    brave = get_brave_api_key()
    return {
        "active_provider": active_search_provider(),
        "tavily_configured": bool(tav),
        "tavily_key_hint": mask_api_key(tav),
        "brave_configured": bool(brave),
        "brave_key_hint": mask_api_key(brave),
    }


def _call_groq_router(prompt: str, max_queries: int) -> Optional[dict]:
    """Use fast Groq qwen/qwen3.8-27b to decide search need, grounding strictness, and crisp sub-queries."""
    api_key = get_groq_api_key()
    if not api_key:
        return None
    today = datetime.now().strftime("%B %d, %Y")
    sys_prompt = (
        f"Today is {today}. You are a search query router for an AI assistant. "
        "Decide whether the user's message needs live web search.\n"
        "- Set needs_search=false for coding tasks, debugging, math, rewriting, translation, creative writing, "
        "and established textbook concepts (e.g. binary search, transformer attention, SQL joins).\n"
        "- Set needs_search=true for current/volatile facts (news, prices, scores, schedules, future festival dates, officeholders), "
        "explicit web lookup requests, recent/specific papers or obscure named technologies.\n"
        "- Set strict_grounding=true ONLY for volatile real-world facts (dates, scores, prices, schedules, current holders). "
        "Set strict_grounding=false for research, explanations, comparisons, and architectures.\n"
        f"- When needs_search=true, emit 1 to {max_queries} crisp search-engine keyword queries (no filler words).\n"
        'Respond with ONLY a valid JSON object: {"needs_search":bool,"strict_grounding":bool,"queries":[str]}'
    )
    body = {
        "model": GROQ_TITLE_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt[:1000]},
        ],
        "temperature": 0.0,
        "max_tokens": 180,
        "reasoning_effort": "none",
        "stream": False,
    }
    req = urllib.request.Request(
        f"{GROQ_API_BASE}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": SEARCH_USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = ((((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("needs_search"), bool):
            return None
        raw_queries = parsed.get("queries")
        queries = [
            re.sub(r"\s+", " ", str(q)).strip()[:140]
            for q in (raw_queries if isinstance(raw_queries, list) else [])
            if str(q).strip()
        ][:max_queries]
        return {
            "needs_search": parsed["needs_search"],
            "strict_grounding": bool(parsed.get("strict_grounding", False)),
            "queries": queries,
            "router": "groq",
        }
    except Exception:
        return None


def classify_search_intent(
    prompt: str,
    web_mode: str,
    model: str,
    effort: str,
    use_groq_router: bool = False,
) -> dict:
    """Decide if/how web search should run before generation."""
    clean = re.sub(r"\s+", " ", (prompt or "").strip())
    if not clean or len(clean) < 4 or _GREETING_RE.match(clean):
        return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "greeting", "router": "heuristic"}
    if is_clock_only_query(clean):
        return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "clock_only", "router": "heuristic"}
    if web_mode == "off":
        return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "web_off", "router": "heuristic"}

    cfg = EFFORT_PROFILES.get(effort) or EFFORT_PROFILES["Medium"]
    max_queries = max(1, cfg["max_queries"] or 2)
    explicit = bool(_EXPLICIT_SEARCH_RE.search(clean))
    volatile = bool(_VOLATILE_FACT_RE.search(clean))
    novel = bool(_NOVEL_ENTITY_CUE_RE.search(clean))
    pure_local = bool(_PURE_LOCAL_TASK_RE.match(clean)) and not explicit and not volatile and not novel

    if web_mode == "on":
        # User explicitly asked for web search even on Low effort.
        allow_llm_router = bool(get_groq_api_key()) and (is_groq_model(model) or use_groq_router)
        if allow_llm_router:
            routed = _call_groq_router(clean, max_queries=max_queries)
            if routed and routed.get("queries"):
                return {
                    "needs_search": True,
                    "strict_grounding": bool(volatile or routed.get("strict_grounding")),
                    "queries": routed["queries"],
                    "reason": "web_on",
                    "router": "groq",
                }
        return {
            "needs_search": True,
            "strict_grounding": volatile,
            "queries": build_search_queries(clean, max_queries=max_queries),
            "reason": "web_on",
            "router": "heuristic",
        }

    # web_mode == "auto"
    if cfg["max_results"] <= 0 and not explicit:
        return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "low_effort", "router": "heuristic"}
    if pure_local:
        return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "local_task", "router": "heuristic"}

    allow_llm_router = bool(get_groq_api_key()) and (is_groq_model(model) or use_groq_router)
    if allow_llm_router:
        routed = _call_groq_router(clean, max_queries=max_queries)
        if routed is not None:
            if not routed["needs_search"] and not explicit:
                return {
                    "needs_search": False,
                    "strict_grounding": False,
                    "queries": [],
                    "reason": "router_skipped",
                    "router": "groq",
                }
            queries = routed.get("queries") or build_search_queries(clean, max_queries=max_queries)
            return {
                "needs_search": True,
                "strict_grounding": bool(routed.get("strict_grounding") or volatile),
                "queries": queries,
                "reason": "router_search",
                "router": "groq",
            }

    # Strict deterministic auto-search fallback (never fires on generic concepts/coding)
    if explicit or volatile or novel:
        return {
            "needs_search": True,
            "strict_grounding": volatile,
            "queries": build_search_queries(clean, max_queries=max_queries),
            "reason": "volatile" if volatile else ("explicit" if explicit else "novel_entity"),
            "router": "heuristic",
        }
    return {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "not_needed", "router": "heuristic"}


def _search_provider_tasks(qi: int, q: str, max_results: int, time_sensitive: bool, tech_query: bool, max_queries: int) -> list:
    q_limit = max(4, max_results)
    if get_tavily_api_key():
        use_adv = max_queries >= 2
        return [(qi, lambda query=q, lim=q_limit, ts=time_sensitive, adv=use_adv: _search_tavily(query, limit=lim, time_sensitive=ts, advanced=adv))]
    if get_brave_api_key():
        return [(qi, lambda query=q, lim=q_limit: _search_brave(query, limit=lim))]
    tasks = [
        (qi, lambda query=q, lim=q_limit: _search_bing_web_rss(query, limit=lim)),
        (qi, lambda query=q, lim=q_limit: _search_bing_news_rss(query, limit=lim)),
        (qi, lambda query=q, lim=q_limit: _search_google_news_rss(query, limit=lim)),
    ]
    if qi == 0:
        tasks.append((qi, lambda query=q, lim=min(3, max_results): _search_ddg_instant(query, limit=lim)))
    if not time_sensitive or qi == 0:
        tasks.append((qi, lambda query=q, lim=min(4, max_results): _search_wikipedia(query, limit=lim)))
    if tech_query and max_queries >= 2 and qi == 0:
        tasks.append((qi, lambda query=q, lim=min(4, max_results): _search_hacker_news(query, limit=lim)))
    return tasks


def run_effort_search(
    prompt: str,
    effort: str,
    queries_override: Optional[list] = None,
    strict_grounding: Optional[bool] = None,
    allow_drop_weak: bool = False,
    use_blood_browser: bool = False,
) -> list:
    cfg = EFFORT_SEARCH_CONFIG.get(effort) or EFFORT_SEARCH_CONFIG["Medium"]
    # When user forced Web: On at Low effort, run at least a quick 3-result lookup.
    max_results = cfg["max_results"] if cfg["max_results"] > 0 else (3 if queries_override else 0)
    if max_results <= 0:
        return []

    time_sensitive = is_time_sensitive_query(prompt) if strict_grounding is None else bool(strict_grounding)
    tech_query = _is_tech_query(prompt)
    effective_max_queries = min(max(1, cfg["max_queries"] or 1), 4)
    queries = (
        [q for q in queries_override if isinstance(q, str) and q.strip()][:effective_max_queries]
        if queries_override
        else build_search_queries(prompt, max_queries=effective_max_queries)
    )
    if not queries:
        return []

    using_dedicated = bool(get_tavily_api_key() or get_brave_api_key())
    per_query_buckets: list = [[] for _ in queries]
    tasks = []
    for qi, q in enumerate(queries):
        tasks.extend(_search_provider_tasks(qi, q, max_results, time_sensitive, tech_query, effective_max_queries))

    now_ts = time.time()
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks)))) as pool:
        futures = [(qi, pool.submit(fn)) for qi, fn in tasks]
        for qi, fut in futures:
            try:
                items = fut.result(timeout=7) or []
            except Exception:
                continue
            q_terms = [t for t in re.findall(r"[a-z0-9]+", queries[qi].lower()) if len(t) >= 2]
            for item in items:
                item["_score"] = _score_search_item(item, q_terms, time_sensitive, now_ts)
                if not using_dedicated:
                    if item.get("source") == "bing_web" and len(q_terms) >= 2 and item.get("_overlap", 0.0) < 0.75:
                        continue
                    if item.get("source") == "wikipedia" and len(q_terms) >= 2 and item.get("_overlap", 0.0) < 0.5:
                        continue
                    if len(q_terms) >= 3 and item.get("_overlap", 0.0) < 0.4:
                        continue
                    if len(q_terms) >= 2 and item.get("_overlap", 0.0) <= 0.0:
                        continue
                elif len(q_terms) >= 2 and item.get("_overlap", 0.0) < 0.25:
                    continue
                item["_q_terms"] = q_terms
                per_query_buckets[qi].append(item)

    for qi in range(len(per_query_buckets)):
        per_query_buckets[qi].sort(key=lambda r: (r.get("_score", 0.0), r.get("_pub_ts", 0.0)), reverse=True)

    seen_urls = set()
    seen_titles = set()
    collected = []
    round_idx = 0
    while len(collected) < max_results:
        added_this_round = False
        for qi, bucket in enumerate(per_query_buckets):
            while bucket:
                candidate = bucket.pop(0)
                u = (candidate.get("url") or "").strip()
                norm_title = re.sub(r"[^a-z0-9]+", " ", (candidate.get("title") or "").lower()).strip()
                if not u or u in seen_urls or (norm_title and norm_title in seen_titles):
                    continue
                if collected and time_sensitive and candidate.get("_score", 0.0) < 2.5:
                    continue
                seen_urls.add(u)
                if norm_title:
                    seen_titles.add(norm_title)
                collected.append(candidate)
                added_this_round = True
                break
            if len(collected) >= max_results:
                break
        if not added_this_round:
            break
        round_idx += 1
        if round_idx > max_results + 2:
            break

    fetch_count = cfg["fetch_pages"]
    # Preserve clean LLM-extracted snippets from Tavily/Brave instead of overwriting them with raw HTML nav chrome.
    fetch_candidates = [
        idx for idx, r in enumerate(collected)
        if (r.get("url") or "").startswith("https://")
        and "news.google.com/rss/articles/" not in (r.get("url") or "")
        and (use_blood_browser or "www.msn.com/" not in (r.get("url") or ""))
        and (
            use_blood_browser
            or r.get("source") not in ("tavily", "brave")
            or _is_headline_only(r)
        )
    ][:fetch_count]
    if fetch_candidates:
        with ThreadPoolExecutor(max_workers=len(fetch_candidates)) as pool:
            excerpts = list(
                pool.map(
                    lambda idx: _fetch_page_excerpt(
                        collected[idx]["url"],
                        limit=1200 if use_blood_browser else 1000,
                        query_terms=collected[idx].get("_q_terms"),
                        use_blood_browser=use_blood_browser,
                    ),
                    fetch_candidates,
                )
            )
        for idx, excerpt in zip(fetch_candidates, excerpts):
            if excerpt and len(excerpt) >= 80:
                collected[idx]["snippet"] = excerpt[:900 if use_blood_browser else 650]

    # On non-volatile conceptual/research auto-searches, drop all results if every hit is headline-only
    # so weak headlines never override model knowledge.
    if allow_drop_weak and not time_sensitive and collected:
        rich = [r for r in collected if not _is_headline_only(r)]
        if not rich:
            return []
        collected = rich

    return [_clean_public_source(r) for r in collected[:max_results]]


def format_sources_context(
    sources: list,
    strict_grounding: bool = True,
    effort: str = "Medium",
    max_snippet_chars: int = 850,
    compact: bool = False,
) -> str:
    if not sources:
        return ""
    today = datetime.now().strftime("%B %d, %Y")
    profile = EFFORT_PROFILES.get(effort) or EFFORT_PROFILES["Medium"]
    if strict_grounding:
        if compact:
            lines = [
                f"Today: {today}. Answer directly using the results below. Cite with [1] tags after referenced sentences.",
                "Do NOT list sources one by one, and do NOT confuse an article date with an event date. Note briefly if a detail is missing.",
            ]
        else:
            lines = [
                f"Today's date is {today}.",
                "Answer the user's question directly in natural prose using the web search results below.",
                "Do NOT list or narrate sources one by one (never write \"[1] states...\" or \"[2] confirms...\") and do NOT write labels like \"[Answer]:\".",
                "Place citation tags like [1] after referenced sentences so the UI can show source links at the bottom.",
                "Never confuse an \"Article posted\" date with the date of an event, holiday, release, or match.",
                "Prefer results whose snippet explicitly states the answer; prefer the newest dated source when facts conflict.",
                "If a requested live detail is missing from the results, say so briefly in one plain sentence.",
            ]
    else:
        if compact:
            lines = [
                f"Today: {today}. {profile['depth_instruction']}",
                "Use relevant results below to supplement and verify your answer; ignore weak/off-topic hits. Cite with [1] tags where used.",
            ]
        else:
            lines = [
                f"Today's date is {today}.",
                profile["depth_instruction"],
                "Use the web search results below where relevant to supplement and verify your answer.",
                "Ignore any result that is off-topic or lacks detail, and do NOT restrict your answer to snippets alone.",
                "Do NOT list or narrate sources one by one (never write \"[1] states...\") and do NOT write labels like \"[Answer]:\".",
                "Place citation tags like [1] only on sentences that draw on a specific source above.",
            ]
    lines.extend(["", "Web search results:"])
    snip_limit = max(200, int(max_snippet_chars or 850))
    for i, s in enumerate(sources, start=1):
        meta_parts = []
        if s.get("domain"):
            meta_parts.append(s["domain"])
        if s.get("published"):
            meta_parts.append(f"Article posted: {s['published']}")
        meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
        snip = (s.get("snippet") or "").strip()[:snip_limit]
        lines.append(f"[{i}] {s['title']}{meta}: {snip}")
    return "\n".join(lines)


def inject_context_into_last_user(messages: list, context: str, strict_grounding: bool = True) -> list:
    """Attach grounding context directly to the final user turn without mutating inputs."""
    if not context:
        return list(messages)
    out = [dict(m) for m in messages]
    tail = (
        "Write the final answer directly in natural prose with [1] tags on referenced facts (no source-by-source audit)."
        if strict_grounding
        else "Write a complete, helpful answer directly, citing [1] tags where you used a source above."
    )
    for idx in range(len(out) - 1, -1, -1):
        if out[idx].get("role") == "user":
            original = out[idx].get("content") or ""
            out[idx]["content"] = f"{context}\n\nUser question: {original}\n\n{tail}"
            return out
    return [{"role": "system", "content": context}] + out

DEEP_WORK_SYSTEM_PROMPT = (
    "You are operating in Deep work mode. Approach the request methodically: "
    "state key assumptions, provide structured step-by-step reasoning and concrete "
    "solutions, call out edge cases or trade-offs, and include verification steps."
)

_capabilities_lock = threading.Lock()
_capabilities_cache: dict = {}

_asr_lock = threading.Lock()
_asr_models: dict = {}
_whisper_lock = threading.Lock()
_whisper_models: dict = {}
_asr_streams_lock = threading.Lock()
_asr_streams: dict = {}

MAX_PCM_CHUNK_BYTES = 64000  # 2 seconds at 16 kHz mono s16le
TINYASR_MAX_PUSH_BYTES = 32000  # TinyASR accepts up to 1 second per push
ASR_STREAM_TTL_SECONDS = 120
MAX_ASR_STREAMS = 4


def get_asr_model(model_id: str = TINYASR_DEFAULT_MODEL):
    if not TINYASR_AVAILABLE:
        raise RuntimeError("TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr")
    with _asr_lock:
        if model_id not in _asr_models:
            _asr_models[model_id] = tinyasr.Model(model_id, threads=4)
        return _asr_models[model_id]


def get_whisper_model(model_size: str = "base"):
    if not FASTER_WHISPER_AVAILABLE:
        raise RuntimeError("faster-whisper is not installed. Run: pip install faster-whisper")
    with _whisper_lock:
        if model_size not in _whisper_models:
            _whisper_models[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
        return _whisper_models[model_size]


def join_tinyasr_words(words) -> str:
    parts = []
    for w in words or ():
        txt = getattr(w, "text", "") or ""
        if not txt:
            continue
        if parts and not getattr(w, "join", False):
            parts.append(" ")
        parts.append(txt)
    return "".join(parts)


def format_stream_events(events) -> Tuple[str, Optional[str]]:
    committed_parts = []
    partial_text: Optional[str] = None
    for ev in events or ():
        ev_name = type(ev).__name__
        if ev_name == "Commit":
            text = join_tinyasr_words(getattr(ev, "words", ()))
            if text:
                committed_parts.append(text)
            partial_text = ""
        elif ev_name == "Partial":
            words = tuple(getattr(ev, "open", ())) + tuple(getattr(ev, "tail", ()))
            partial_text = join_tinyasr_words(words).strip()
    committed = " ".join(p.strip() for p in committed_parts if p.strip())
    return committed, partial_text


def cleanup_stale_asr_streams() -> None:
    now = time.monotonic()
    stale = []
    with _asr_streams_lock:
        for sid, entry in list(_asr_streams.items()):
            if now - entry["updated_at"] > ASR_STREAM_TTL_SECONDS:
                stale.append(_asr_streams.pop(sid))
    for entry in stale:
        try:
            entry["stream"].close()
        except Exception:
            pass


def build_asr_status() -> dict:
    return {
        "available": TINYASR_AVAILABLE or FASTER_WHISPER_AVAILABLE,
        "engine": "tinyasr" if TINYASR_AVAILABLE else ("faster_whisper" if FASTER_WHISPER_AVAILABLE else ""),
        "streaming": TINYASR_AVAILABLE,
        "default_model": TINYASR_DEFAULT_MODEL,
        "default_language": TINYASR_DEFAULT_LANGUAGE,
        "engines": {
            "tinyasr": {
                "available": TINYASR_AVAILABLE,
                "streaming": True,
                "label": "TinyASR (Real-Time)",
            },
            "faster_whisper": {
                "available": FASTER_WHISPER_AVAILABLE,
                "streaming": False,
                "label": "faster-whisper (Accurate)",
            },
        },
    }


def audio_suffix_for_content_type(content_type: str) -> str:
    ct = (content_type or "").lower()
    if "webm" in ct:
        return ".webm"
    if "ogg" in ct:
        return ".ogg"
    if "wav" in ct:
        return ".wav"
    if "mp4" in ct or "m4a" in ct:
        return ".m4a"
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    return ".webm"


def clean_generated_title(raw_text: str, max_words: int) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "", flags=re.IGNORECASE)
    text = re.sub(r"<think>[\s\S]*$", "", text, flags=re.IGNORECASE)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else ""
    title = re.sub(r"^(title\s*[:\-]\s*)", "", title, flags=re.IGNORECASE)
    title = re.sub(r"[*_`#\"'“”‘’]+", "", title)
    title = re.sub(r"[.?!,:;]+$", "", title).strip()
    words = title.split()
    if len(words) > max_words:
        words = words[:max_words]
    title = " ".join(words).strip()
    if title and title == title.lower():
        title = title[0].upper() + title[1:]
    return title


def parse_content_length(header_value: Optional[str], max_bytes: int = MAX_BODY_BYTES) -> Tuple[Optional[int], Optional[Tuple[int, str]]]:
    if header_value is None:
        return None, (400, "Missing Content-Length header")
    raw = str(header_value).strip()
    if not raw.isdigit():
        return None, (400, "Invalid Content-Length header")
    length = int(raw)
    if length <= 0:
        return None, (400, "Request body must not be empty")
    if length > max_bytes:
        return None, (413, f"Request body exceeds maximum size of {max_bytes} bytes")
    return length, None


def validate_model_name(raw_model: Any) -> Tuple[Optional[str], Optional[str]]:
    if raw_model is None or raw_model == "":
        return DEFAULT_MODEL, None
    if not isinstance(raw_model, str):
        return None, "model must be a string"
    model = raw_model.strip()
    if not model:
        return DEFAULT_MODEL, None
    if len(model) > MAX_MODEL_LEN:
        return None, f"model name must be at most {MAX_MODEL_LEN} characters"
    return model, None


def validate_chat_payload(payload: Any) -> Tuple[Optional[dict], Optional[str]]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object"

    model, model_err = validate_model_name(payload.get("model"))
    if model_err:
        return None, model_err

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None, "messages must be a non-empty list"
    if len(messages) > MAX_MESSAGES:
        return None, f"messages cannot exceed {MAX_MESSAGES} items"

    cleaned_messages = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            return None, f"messages[{idx}] must be an object"
        role = msg.get("role")
        content = msg.get("content")
        if not isinstance(role, str) or role not in ALLOWED_ROLES:
            return None, f"messages[{idx}].role must be one of: assistant, system, user"
        if not isinstance(content, str):
            return None, f"messages[{idx}].content must be a string"
        cleaned_messages.append({"role": role, "content": content})

    mode = payload.get("mode", "chat")
    if not isinstance(mode, str) or mode not in ALLOWED_MODES:
        return None, "mode must be 'chat' or 'deep-work'"

    effort = payload.get("effort", "Medium")
    if not isinstance(effort, str) or effort not in EFFORT_OPTIONS_MAP:
        return None, f"effort must be one of: {', '.join(EFFORT_OPTIONS_MAP.keys())}"

    speed_mode = payload.get("speed_mode")
    if speed_mode is not None:
        if not isinstance(speed_mode, str) or speed_mode not in ALLOWED_SPEED_MODES:
            return None, f"speed_mode must be one of: {', '.join(sorted(ALLOWED_SPEED_MODES))}"

    think = payload.get("think")
    if think is not None and not isinstance(think, bool):
        return None, "think must be a boolean"

    web_mode = payload.get("web_mode", "auto")
    if not isinstance(web_mode, str) or web_mode not in ALLOWED_WEB_MODES:
        return None, "web_mode must be 'auto', 'on', or 'off'"

    use_groq_router = payload.get("use_groq_router", False)
    if not isinstance(use_groq_router, bool):
        return None, "use_groq_router must be a boolean"

    use_blood_browser = payload.get("use_blood_browser", False)
    if not isinstance(use_blood_browser, bool):
        return None, "use_blood_browser must be a boolean"

    return {
        "model": model,
        "messages": cleaned_messages,
        "mode": mode,
        "effort": effort,
        "speed_mode": speed_mode,
        "think": think,
        "web_mode": web_mode,
        "use_groq_router": use_groq_router,
        "use_blood_browser": use_blood_browser,
    }, None


def validate_title_payload(payload: Any) -> Tuple[Optional[dict], Optional[str]]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object"
    model, model_err = validate_model_name(payload.get("model"))
    if model_err:
        return None, model_err
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "prompt must be a non-empty string"
    return {"model": model, "prompt": prompt.strip()}, None


def _resolve_ollama_think_value(model_name: str, effort: str, think: Optional[bool], meta: Optional[dict]) -> Tuple[Any, str]:
    """Return (ollama_think_field_or_None, human_label)."""
    lower = (model_name or "").lower()
    if "lfm2.5-thinking" in lower:
        # lfm2.5-thinking leaks raw <think> tags when think=false; leave unset.
        return None, "always"
    mode = (meta or {}).get("thinking_mode")
    values = (meta or {}).get("thinking_values") or []
    profile = EFFORT_PROFILES.get(effort) or EFFORT_PROFILES["Medium"]

    if mode == "effort":
        level_values = [v for v in values if isinstance(v, str) and v in ("low", "medium", "high")]
        if think is False:
            if False in values:
                return False, "off"
            if "low" in level_values:
                return "low", "low"
            return None, "default"
        target = profile["ollama_think_level"]
        if target in level_values:
            return target, target
        if level_values:
            return level_values[-1], level_values[-1]
        return None, "default"

    if mode == "toggle":
        if think is None:
            return None, "default"
        return bool(think), ("on" if think else "off")

    if mode == "always":
        return None, "always"

    if mode == "none":
        return None, "none"

    # Unknown metadata fallback (e.g. direct unit test without /api/show cache)
    if think is not None:
        return bool(think), ("on" if think else "off")
    return None, "default"


def _append_depth_instruction(messages: list, effort: str, mode: str) -> list:
    if mode == "deep-work":
        return [{"role": "system", "content": DEEP_WORK_SYSTEM_PROMPT}] + list(messages)
    profile = EFFORT_PROFILES.get(effort) or EFFORT_PROFILES["Medium"]
    instruction = (profile.get("depth_instruction") or "").strip()
    if not instruction or effort == "Low":
        return list(messages)
    return [{"role": "system", "content": instruction}] + list(messages)


def build_ollama_chat_request(validated: dict, model_meta: Optional[dict] = None) -> dict:
    profile = EFFORT_PROFILES[validated["effort"]]
    options = {
        "temperature": profile["temperature"],
        "num_predict": profile["ollama_num_predict"],
        "num_ctx": profile["ollama_num_ctx"],
    }
    speed_mode = validated.get("speed_mode")
    if validated["mode"] == "deep-work" and speed_mode:
        if speed_mode == "Turbo":
            options["temperature"] = min(options["temperature"], 0.25)
            options["num_predict"] = min(options["num_predict"], 1536)
        elif speed_mode == "Careful":
            options["temperature"] = max(0.1, round(options["temperature"] - 0.15, 2))
            options["num_predict"] = min(6144, options["num_predict"] + 1024)

    messages = _append_depth_instruction(validated["messages"], validated["effort"], validated["mode"])

    req: dict = {
        "model": validated["model"],
        "messages": messages,
        "stream": True,
        "options": options,
    }
    think_val, _ = _resolve_ollama_think_value(
        validated["model"],
        validated["effort"],
        validated.get("think"),
        model_meta,
    )
    if think_val is not None:
        req["think"] = think_val
    return req


def build_title_request(model: str, prompt: str) -> Tuple[dict, int]:
    is_very_long = len(prompt) >= 180 or len(prompt.split()) >= 35
    max_words = 4 if is_very_long else 3
    word_rule = "3 to 4 words" if is_very_long else "2 to 3 words"
    system_msg = (
        "Generate a concise chat title based on what the user is asking. "
        f"Reply with ONLY {word_rule} (strict maximum {max_words} words). "
        "No quotes, no punctuation, no markdown, no explanation."
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": TITLE_NUM_PREDICT,
        },
    }
    return body, max_words


CHAT_ROUTE_RE = re.compile(r"^/chat/([A-Za-z0-9_-]{1,64})/?$")


def is_index_route(raw_path: str) -> bool:
    path = urlsplit(raw_path).path
    return path in ("/", "/index.html") or bool(CHAT_ROUTE_RE.match(path))


_model_meta_cache: dict = {}


def _derive_ollama_model_meta(model_name: str, caps_list: list, thinking_obj: Any) -> dict:
    lower = (model_name or "").lower()
    if "lfm2.5-thinking" in lower:
        return {
            "provider": "ollama",
            "thinking_mode": "always",
            "thinking_values": [True],
            "thinking_default": True,
            "supports_web_tool": False,
        }
    if isinstance(thinking_obj, dict):
        values = thinking_obj.get("values")
        if isinstance(values, list):
            str_levels = [v for v in values if isinstance(v, str) and v in ("low", "medium", "high")]
            if str_levels:
                return {
                    "provider": "ollama",
                    "thinking_mode": "effort",
                    "thinking_values": values,
                    "thinking_default": thinking_obj.get("default"),
                    "supports_web_tool": False,
                }
            if True in values and False in values:
                return {
                    "provider": "ollama",
                    "thinking_mode": "toggle",
                    "thinking_values": values,
                    "thinking_default": thinking_obj.get("default"),
                    "supports_web_tool": False,
                }
            if values == [False]:
                return {
                    "provider": "ollama",
                    "thinking_mode": "none",
                    "thinking_values": [False],
                    "thinking_default": False,
                    "supports_web_tool": False,
                }
            if True in values and False not in values:
                return {
                    "provider": "ollama",
                    "thinking_mode": "always",
                    "thinking_values": values,
                    "thinking_default": True,
                    "supports_web_tool": False,
                }
    if "thinking" in caps_list:
        return {
            "provider": "ollama",
            "thinking_mode": "toggle",
            "thinking_values": [True, False],
            "thinking_default": False,
            "supports_web_tool": False,
        }
    return {
        "provider": "ollama",
        "thinking_mode": "none",
        "thinking_values": [False],
        "thinking_default": False,
        "supports_web_tool": False,
    }


def fetch_model_details(model_name: str) -> Tuple[list, dict]:
    if model_name in GROQ_MODEL_META:
        return ["thinking"], dict(GROQ_MODEL_META[model_name])
    with _capabilities_lock:
        if model_name in _capabilities_cache and model_name in _model_meta_cache:
            return _capabilities_cache[model_name], _model_meta_cache[model_name]
    caps_list = []
    thinking_obj = None
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/show",
            data=json.dumps({"name": model_name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        caps = data.get("capabilities")
        caps_list = [c for c in caps if isinstance(c, str)] if isinstance(caps, list) else []
        thinking_obj = data.get("thinking")
    except Exception:
        caps_list = []
        thinking_obj = None
    meta = _derive_ollama_model_meta(model_name, caps_list, thinking_obj)
    with _capabilities_lock:
        _capabilities_cache[model_name] = caps_list
        _model_meta_cache[model_name] = meta
    return caps_list, meta


def fetch_model_capabilities(model_name: str) -> list:
    caps, _ = fetch_model_details(model_name)
    return caps


def fetch_all_capabilities(models: list) -> dict:
    if not models:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(models))) as pool:
        results = list(pool.map(fetch_model_capabilities, models))
    return dict(zip(models, results))


def fetch_all_model_meta(models: list) -> dict:
    meta_map = {k: dict(v) for k, v in GROQ_MODEL_META.items()}
    if not models:
        return meta_map
    with ThreadPoolExecutor(max_workers=min(8, len(models))) as pool:
        details = list(pool.map(fetch_model_details, models))
    for name, (_, meta) in zip(models, details):
        meta_map[name] = meta
    return meta_map


def _read_dotenv_value(name: str, path: str = ENV_FILE_PATH) -> str:
    try:
        if not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


def _write_dotenv_value(name: str, value: str, path: str = ENV_FILE_PATH) -> None:
    lines = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
        except Exception:
            lines = []
    out = []
    replaced = False
    clean = (value or "").strip()
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == name:
                if clean and not replaced:
                    out.append(f"{name}={clean}")
                    replaced = True
                continue
        out.append(raw)
    if clean and not replaced:
        out.append(f"{name}={clean}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + ("\n" if out else ""))


def mask_api_key(key: str) -> str:
    clean = (key or "").strip()
    if not clean:
        return ""
    if len(clean) <= 10:
        return clean[:2] + "…" + clean[-2:]
    return f"{clean[:6]}…{clean[-4:]}"


def get_groq_api_key() -> str:
    env_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if env_key:
        return env_key
    return _read_dotenv_value("GROQ_API_KEY")


def save_groq_api_key(api_key: str) -> None:
    _write_dotenv_value("GROQ_API_KEY", (api_key or "").strip())


def get_tavily_api_key() -> str:
    return (os.environ.get("TAVILY_API_KEY") or "").strip() or _read_dotenv_value("TAVILY_API_KEY")


def save_tavily_api_key(api_key: str) -> None:
    _write_dotenv_value("TAVILY_API_KEY", (api_key or "").strip())


def get_brave_api_key() -> str:
    return (os.environ.get("BRAVE_SEARCH_API_KEY") or "").strip() or _read_dotenv_value("BRAVE_SEARCH_API_KEY")


def save_brave_api_key(api_key: str) -> None:
    _write_dotenv_value("BRAVE_SEARCH_API_KEY", (api_key or "").strip())


def is_groq_model(model_name: str) -> bool:
    return (model_name or "").strip().lower().startswith("groq:")


def strip_groq_prefix(model_name: str) -> str:
    clean = (model_name or "").strip()
    return clean[5:] if clean.lower().startswith("groq:") else clean


def build_cloud_status() -> dict:
    groq_key = get_groq_api_key()
    groq_ok = bool(groq_key)
    return {
        "groq_configured": groq_ok,
        "groq_key_hint": mask_api_key(groq_key),
        "models": list(GROQ_CLOUD_MODELS) if groq_ok else [],
        "default_model": GROQ_DEFAULT_MODEL if groq_ok else "",
    }


def _resolve_groq_reasoning_effort(model_id: str, effort: str, think: Optional[bool]) -> str:
    profile = EFFORT_PROFILES.get(effort) or EFFORT_PROFILES["Medium"]
    lower = (model_id or "").lower()
    if "gpt-oss" in lower:
        # gpt-oss models support low | medium | high (never "none")
        return profile["gpt_oss_reasoning"]
    if "qwen3" in lower:
        # qwen3 models support "default" (think on) or "none" (think off)
        if think is False:
            return "none"
        if think is True:
            return "default"
        return "none" if effort == "Low" else "default"
    return profile["gpt_oss_reasoning"]


def build_groq_request(validated: dict) -> dict:
    profile = EFFORT_PROFILES[validated["effort"]]
    speed_mode = validated.get("speed_mode")
    temp = profile["temperature"]
    max_tokens = profile["groq_max_tokens"]
    if validated["mode"] == "deep-work" and speed_mode:
        if speed_mode == "Turbo":
            temp = min(temp, 0.25)
            max_tokens = min(max_tokens, 2048)
        elif speed_mode == "Careful":
            temp = max(0.1, round(temp - 0.15, 2))
            max_tokens = min(8192, max_tokens + 1024)

    model_id = strip_groq_prefix(validated["model"])
    reasoning_effort = _resolve_groq_reasoning_effort(model_id, validated["effort"], validated.get("think"))
    messages = _append_depth_instruction(
        [dict(m) for m in validated["messages"]],
        validated["effort"],
        validated["mode"],
    )

    body: dict = {
        "model": model_id,
        "messages": messages,
        "stream": True,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
        "reasoning_format": "parsed",
    }
    return body


def parse_groq_sse_event(obj: dict) -> Tuple[str, str, int]:
    """Extract (content_text, reasoning_text, output_tokens) from one Groq SSE JSON chunk."""
    content_parts = []
    reasoning_parts = []
    for choice in obj.get("choices") or []:
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str) and delta["content"]:
            content_parts.append(delta["content"])
        reasoning_val = delta.get("reasoning") or delta.get("reasoning_content")
        if isinstance(reasoning_val, str) and reasoning_val:
            reasoning_parts.append(reasoning_val)
    usage = obj.get("usage") or ((obj.get("x_groq") or {}).get("usage")) or {}
    out_tok = usage.get("completion_tokens") or 0
    try:
        out_tok = int(out_tok)
    except (TypeError, ValueError):
        out_tok = 0
    return "".join(content_parts), "".join(reasoning_parts), out_tok


def _format_groq_http_error(code: int, err_body: str) -> str:
    msg = err_body
    try:
        parsed = json.loads(err_body)
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            msg = parsed["error"].get("message") or err_body
    except Exception:
        pass
    if code == 429:
        return f"Groq rate limit / quota exceeded (429): {msg}"
    if code == 404:
        return f"Groq model not available (404): {msg}"
    if code in (401, 403):
        return f"Groq API key error ({code}): {msg}"
    return f"Groq API error ({code}): {msg}"


def iter_ndjson_lines(upstream) -> Any:
    """Yield complete NDJSON byte lines, including a final line missing trailing newline."""
    remainder = b""
    for chunk in upstream:
        if not chunk:
            continue
        remainder += chunk
        while b"\n" in remainder:
            line, remainder = remainder.split(b"\n", 1)
            if line.strip():
                yield line + b"\n"
    if remainder.strip():
        yield remainder.strip() + b"\n"


class ChatbotHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[server] {self.address_string()} - {format % args}")

    def send_json(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def read_json_object(self) -> Tuple[Optional[dict], Optional[Tuple[int, str]]]:
        length, err = parse_content_length(self.headers.get("Content-Length"))
        if err:
            return None, err
        raw_body = self.rfile.read(length)
        if len(raw_body) != length:
            return None, (400, "Incomplete request body")
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except UnicodeDecodeError:
            return None, (400, "Request body must be valid UTF-8")
        except json.JSONDecodeError as exc:
            return None, (400, f"Invalid JSON body: {exc.msg}")
        if not isinstance(payload, dict):
            return None, (400, "Request body must be a JSON object")
        return payload, None

    def do_GET(self):
        route_path = urlsplit(self.path).path
        if is_index_route(route_path):
            index_path = os.path.join(BASE_DIR, "index.html")
            try:
                with open(index_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except FileNotFoundError:
                self.send_json(404, {"error": "index.html not found"})
            return

        if route_path == "/api/status":
            try:
                req = urllib.request.Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                models = [
                    m["name"]
                    for m in data.get("models", [])
                    if isinstance(m, dict) and isinstance(m.get("name"), str)
                ]
                selected = DEFAULT_MODEL if DEFAULT_MODEL in models else (models[0] if models else "")
                capabilities = fetch_all_capabilities(models)
                model_meta = fetch_all_model_meta(models)
                self.send_json(
                    200,
                    {
                        "connected": True,
                        "ollama_url": OLLAMA_BASE_URL,
                        "models": models,
                        "default_model": selected,
                        "model_capabilities": capabilities,
                        "model_meta": model_meta,
                        "effort_options": EFFORT_OPTIONS_MAP,
                        "effort_search": EFFORT_SEARCH_CONFIG,
                        "cloud": build_cloud_status(),
                        "search": build_search_status(),
                        "blood_browser": build_blood_browser_status(),
                        "asr": build_asr_status(),
                    },
                )
            except Exception as exc:
                self.send_json(
                    200,
                    {
                        "connected": False,
                        "ollama_url": OLLAMA_BASE_URL,
                        "models": [],
                        "default_model": DEFAULT_MODEL,
                        "model_capabilities": {},
                        "model_meta": fetch_all_model_meta([]),
                        "effort_options": EFFORT_OPTIONS_MAP,
                        "effort_search": EFFORT_SEARCH_CONFIG,
                        "cloud": build_cloud_status(),
                        "search": build_search_status(),
                        "blood_browser": build_blood_browser_status(),
                        "asr": build_asr_status(),
                        "error": str(exc),
                    },
                )
            return

        self.send_json(404, {"error": "Not found"})

    def handle_title(self, payload: dict) -> None:
        validated, err = validate_title_payload(payload)
        if err:
            self.send_json(400, {"error": err})
            return

        if is_groq_model(validated["model"]):
            api_key = get_groq_api_key()
            if not api_key:
                self.send_json(400, {"error": "Groq API key is not configured."})
                return
            is_very_long = len(validated["prompt"]) >= 180 or len(validated["prompt"].split()) >= 35
            max_words = 4 if is_very_long else 3
            word_rule = "3 to 4 words" if is_very_long else "2 to 3 words"
            groq_body = {
                "model": GROQ_TITLE_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Generate a concise chat title based on what the user is asking. "
                            f"Reply with ONLY {word_rule} (strict maximum {max_words} words). "
                            "No quotes, no punctuation, no markdown, no explanation."
                        ),
                    },
                    {"role": "user", "content": validated["prompt"][:1000]},
                ],
                "temperature": 0.2,
                "max_tokens": 64,
                "stream": False,
            }
            req = urllib.request.Request(
                f"{GROQ_API_BASE}/chat/completions",
                data=json.dumps(groq_body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": SEARCH_USER_AGENT,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as upstream:
                    data = json.loads(upstream.read().decode("utf-8"))
                raw_content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
                title = clean_generated_title(raw_content, max_words)
                self.send_json(200, {"title": title or "", "max_words": max_words, "num_predict": 64})
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                self.send_json(exc.code, {"error": _format_groq_http_error(exc.code, err_body)})
            except Exception as exc:
                self.send_json(502, {"error": f"Groq title generation failed: {exc}"})
            return

        request_body, max_words = build_title_request(validated["model"], validated["prompt"])
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as upstream:
                data = json.loads(upstream.read().decode("utf-8"))
            raw_content = (data.get("message") or {}).get("content", "")
            title = clean_generated_title(raw_content, max_words)
            self.send_json(200, {"title": title or "", "max_words": max_words, "num_predict": TITLE_NUM_PREDICT})
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except Exception as exc:
            self.send_json(502, {"error": f"Title generation failed: {exc}"})

    def stream_upstream_response(self, upstream) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            for line in iter_ndjson_lines(upstream):
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            # Headers are already sent: emit an NDJSON error record instead of a second HTTP response.
            err_line = (json.dumps({"error": f"Upstream stream error: {exc}", "done": True}) + "\n").encode("utf-8")
            try:
                self.wfile.write(err_line)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def handle_transcribe_stream_start(self) -> None:
        if not TINYASR_AVAILABLE:
            self.send_json(503, {"error": "TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr"})
            return
        cleanup_stale_asr_streams()
        payload = {}
        if self.headers.get("Content-Length"):
            parsed, err = self.read_json_object()
            if err:
                self.send_json(err[0], {"error": err[1]})
                return
            payload = parsed
        model_id = str(payload.get("model") or TINYASR_DEFAULT_MODEL).strip() or TINYASR_DEFAULT_MODEL
        language_raw = payload.get("lang", TINYASR_DEFAULT_LANGUAGE)
        if language_raw is None or (isinstance(language_raw, str) and not language_raw.strip()):
            language = None
        else:
            language = str(language_raw).strip()
        try:
            asr_model = get_asr_model(model_id)
            stream = asr_model.stream(language=language)
        except Exception as exc:
            self.send_json(500, {"error": f"Failed to start TinyASR stream: {exc}"})
            return

        evicted = None
        session_id = uuid.uuid4().hex[:12]
        with _asr_streams_lock:
            if len(_asr_streams) >= MAX_ASR_STREAMS:
                oldest_id = min(_asr_streams, key=lambda k: _asr_streams[k]["updated_at"])
                evicted = _asr_streams.pop(oldest_id)
            _asr_streams[session_id] = {
                "stream": stream,
                "lock": threading.Lock(),
                "updated_at": time.monotonic(),
                "model": model_id,
            }
        if evicted:
            try:
                evicted["stream"].close()
            except Exception:
                pass
        self.send_json(200, {"session_id": session_id, "engine": "tinyasr", "model": model_id})

    def handle_transcribe_stream_push(self, query_string: str) -> None:
        params = parse_qs(query_string or "")
        session_id = (params.get("session", [""])[0] or "").strip()
        if not session_id:
            self.send_json(400, {"error": "Missing session parameter"})
            return
        length, err = parse_content_length(self.headers.get("Content-Length"), max_bytes=MAX_PCM_CHUNK_BYTES)
        if err:
            self.send_json(err[0], {"error": err[1]})
            return
        if length % 2 != 0:
            self.send_json(400, {"error": "PCM audio length must be an even number of bytes (16-bit s16le)"})
            return
        pcm = self.rfile.read(length)
        if len(pcm) != length:
            self.send_json(400, {"error": "Incomplete PCM audio body"})
            return
        with _asr_streams_lock:
            entry = _asr_streams.get(session_id)
        if not entry:
            self.send_json(404, {"error": "ASR stream session not found"})
            return
        try:
            all_events = []
            with entry["lock"]:
                entry["updated_at"] = time.monotonic()
                for offset in range(0, len(pcm), TINYASR_MAX_PUSH_BYTES):
                    chunk = pcm[offset:offset + TINYASR_MAX_PUSH_BYTES]
                    all_events.extend(entry["stream"].push(chunk))
            committed, partial = format_stream_events(all_events)
            self.send_json(200, {"committed": committed, "partial": partial})
        except Exception as exc:
            self.send_json(500, {"error": f"Stream push failed: {exc}"})

    def handle_transcribe_stream_finish(self, query_string: str, cancel: bool = False) -> None:
        params = parse_qs(query_string or "")
        session_id = (params.get("session", [""])[0] or "").strip()
        with _asr_streams_lock:
            entry = _asr_streams.pop(session_id, None) if session_id else None
        if not entry:
            self.send_json(200, {"committed": "", "partial": ""})
            return
        try:
            with entry["lock"]:
                if cancel:
                    entry["stream"].close()
                    self.send_json(200, {"committed": "", "partial": ""})
                else:
                    events = entry["stream"].finish()
                    committed, partial = format_stream_events(events)
                    self.send_json(200, {"committed": committed, "partial": partial})
        except Exception as exc:
            self.send_json(500, {"error": f"Stream finish failed: {exc}"})

    def handle_transcribe(self, query_string: str) -> None:
        params = parse_qs(query_string or "")
        engine = (params.get("engine", ["tinyasr"])[0] or "tinyasr").strip().lower()
        if engine == "faster_whisper":
            if not FASTER_WHISPER_AVAILABLE:
                self.send_json(503, {"error": "faster-whisper is not installed. Run: pip install faster-whisper"})
                return
        elif not TINYASR_AVAILABLE:
            self.send_json(
                503,
                {"error": "TinyASR is not installed. Run: pip install --only-binary=:all: tinyasr"},
            )
            return

        length, err = parse_content_length(self.headers.get("Content-Length"), max_bytes=MAX_AUDIO_BYTES)
        if err:
            status_code, msg = err
            self.send_json(status_code, {"error": msg})
            return

        audio_bytes = self.rfile.read(length)
        if len(audio_bytes) != length:
            self.send_json(400, {"error": "Incomplete audio body"})
            return

        model_id = (params.get("model", [TINYASR_DEFAULT_MODEL])[0] or TINYASR_DEFAULT_MODEL).strip()
        language = (params.get("lang", [TINYASR_DEFAULT_LANGUAGE])[0] or "").strip() or None
        suffix = audio_suffix_for_content_type(self.headers.get("Content-Type", ""))

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            if engine == "faster_whisper":
                wm = get_whisper_model("base")
                segments, _ = wm.transcribe(tmp_path, language=language)
                text = " ".join((seg.text or "").strip() for seg in segments).strip()
                self.send_json(200, {"text": text, "engine": "faster_whisper", "model": "base"})
            else:
                asr_model = get_asr_model(model_id)
                result = asr_model.transcribe(tmp_path, language=language)
                text = (getattr(result, "text", "") or "").strip()
                self.send_json(200, {"text": text, "engine": "tinyasr", "model": model_id})
        except Exception as exc:
            self.send_json(500, {"error": f"Transcription failed: {exc}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def do_POST(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/api/transcribe/stream/start":
            self.handle_transcribe_stream_start()
            return
        if parsed.path == "/api/transcribe/stream/push":
            self.handle_transcribe_stream_push(parsed.query)
            return
        if parsed.path == "/api/transcribe/stream/finish":
            self.handle_transcribe_stream_finish(parsed.query, cancel=False)
            return
        if parsed.path == "/api/transcribe/stream/cancel":
            self.handle_transcribe_stream_finish(parsed.query, cancel=True)
            return
        if parsed.path == "/api/transcribe":
            self.handle_transcribe(parsed.query)
            return

        if parsed.path not in ("/api/chat", "/api/title", "/api/cloud/config"):
            self.send_json(404, {"error": "Not found"})
            return

        payload, body_err = self.read_json_object()
        if body_err:
            status_code, msg = body_err
            self.send_json(status_code, {"error": msg})
            return

        if parsed.path == "/api/cloud/config":
            provider = str(payload.get("provider") or "groq").strip().lower()
            save_map = {
                "groq": save_groq_api_key,
                "tavily": save_tavily_api_key,
                "brave": save_brave_api_key,
            }
            if provider not in save_map:
                self.send_json(400, {"error": "provider must be 'groq', 'tavily', or 'brave'"})
                return
            save_fn = save_map[provider]
            if payload.get("clear") is True:
                save_fn("")
                self.send_json(200, {"cloud": build_cloud_status(), "search": build_search_status()})
                return
            api_key = payload.get("api_key")
            if not isinstance(api_key, str) or not api_key.strip():
                self.send_json(400, {"error": "api_key must be a non-empty string"})
                return
            if len(api_key.strip()) > 300:
                self.send_json(400, {"error": "api_key is too long"})
                return
            save_fn(api_key.strip())
            self.send_json(200, {"cloud": build_cloud_status(), "search": build_search_status()})
            return

        if parsed.path == "/api/title":
            self.handle_title(payload)
            return

        validated, val_err = validate_chat_payload(payload)
        if val_err:
            self.send_json(400, {"error": val_err})
            return

        effort = validated["effort"]
        web_mode = validated["web_mode"]
        use_groq_router = validated["use_groq_router"]
        use_blood_browser = bool(
            (validated.get("use_blood_browser") or is_blood_browser_env_enabled())
            and find_blood_browser_binary()
        )
        last_user = next(
            (m["content"] for m in reversed(validated["messages"]) if m["role"] == "user"),
            "",
        )
        clock_query = is_clock_only_query(last_user)
        if clock_query:
            validated = dict(validated)
            validated["messages"] = [
                {"role": "system", "content": format_local_clock_context()}
            ] + list(validated["messages"])

        def emit_ndjson(obj: dict) -> bool:
            line = (json.dumps(obj) + "\n").encode("utf-8")
            try:
                self.wfile.write(line)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return False

        # Resolve model metadata once for both Ollama and Groq capability-aware routing.
        model_meta = (
            dict(GROQ_MODEL_META[validated["model"]])
            if validated["model"] in GROQ_MODEL_META
            else (
                {"provider": "groq", "thinking_mode": "toggle", "thinking_values": ["none", "default"]}
                if is_groq_model(validated["model"])
                else fetch_model_details(validated["model"])[1]
            )
        )
        if is_groq_model(validated["model"]):
            reasoning_label = _resolve_groq_reasoning_effort(
                strip_groq_prefix(validated["model"]), effort, validated.get("think")
            )
        else:
            _, reasoning_label = _resolve_ollama_think_value(
                validated["model"], effort, validated.get("think"), model_meta
            )

        # Always stream NDJSON immediately so the UI receives search decision + reasoning metadata live.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        headers_sent = True

        intent = (
            {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "clock_only", "router": "heuristic"}
            if clock_query
            else classify_search_intent(last_user, web_mode, validated["model"], effort, use_groq_router=use_groq_router)
        )
        search_provider = active_search_provider()
        search_decision = f"Skipped ({intent['reason']})"
        sources: list = []
        is_local_model = not is_groq_model(validated["model"])
        ctx_snippet_limit = 520 if is_local_model else 850

        # Read explicitly pasted HTTPS URLs directly when web access is allowed.
        pasted_urls = _extract_explicit_urls(last_user, max_urls=2) if web_mode != "off" else []
        if pasted_urls:
            if not emit_ndjson({"status": f"Reading {len(pasted_urls)} pasted URL{'s' if len(pasted_urls) != 1 else ''}{' (Blood Browser)' if use_blood_browser else ''}…"}):
                return
            url_limit = 4000 if effort in ("High", "Extra", "Max") else 1800
            for purl in pasted_urls:
                excerpt = _fetch_page_excerpt(purl, limit=url_limit, use_blood_browser=use_blood_browser)
                if excerpt:
                    sources.append(
                        {
                            "title": _domain_of(purl) or purl,
                            "url": purl,
                            "domain": _domain_of(purl),
                            "snippet": excerpt,
                            "published": "",
                            "source": "blood_browser" if use_blood_browser else "url_fetch",
                        }
                    )
            if sources:
                search_decision = "URL read (Blood Browser)" if use_blood_browser else "URL read"
                if not emit_ndjson({"sources": sources, "status": f"Read {len(sources)} URL{'s' if len(sources) != 1 else ''}, thinking…"}):
                    return
                validated = dict(validated)
                validated["messages"] = inject_context_into_last_user(
                    validated["messages"],
                    format_sources_context(
                        sources,
                        strict_grounding=False,
                        effort=effort,
                        max_snippet_chars=url_limit if not is_local_model else min(url_limit, 1200),
                        compact=is_local_model,
                    ),
                    strict_grounding=False,
                )
            else:
                intent = {"needs_search": False, "strict_grounding": False, "queries": [], "reason": "url_unreadable", "router": "heuristic"}
        elif intent["needs_search"]:
            planned = intent.get("queries") or build_search_queries(last_user, max_queries=2)
            strict_flag = bool(intent.get("strict_grounding"))
            if not emit_ndjson({"status": f"Searching web ({len(planned)} quer{'y' if len(planned) == 1 else 'ies'}, {effort})…", "effort": effort}):
                return
            sources = run_effort_search(
                last_user,
                effort,
                queries_override=planned,
                strict_grounding=strict_flag,
                allow_drop_weak=(web_mode == "auto"),
                use_blood_browser=use_blood_browser,
            )
            # Bounded 2nd pass on Extra/Max when initial search came back thin and Groq router is enabled.
            if (
                effort in ("Extra", "Max")
                and len(sources) < 2
                and bool(get_groq_api_key())
                and (is_groq_model(validated["model"]) or use_groq_router)
            ):
                if not emit_ndjson({"status": "Refining search query…"}):
                    return
                retry_routed = _call_groq_router(
                    f"Initial search found few results for: {last_user}\nSuggest broader search terms.",
                    max_queries=2,
                )
                retry_qs = [q for q in (retry_routed or {}).get("queries", []) if q not in planned]
                if retry_qs:
                    more = run_effort_search(
                        last_user,
                        effort,
                        queries_override=retry_qs,
                        strict_grounding=strict_flag,
                        allow_drop_weak=(web_mode == "auto"),
                        use_blood_browser=use_blood_browser,
                    )
                    seen_u = {s.get("url") for s in sources}
                    for item in more:
                        if item.get("url") not in seen_u:
                            sources.append(item)
                            seen_u.add(item.get("url"))

            if sources:
                search_decision = "Strict grounded" if strict_flag else "Augmented"
                if not emit_ndjson({"sources": sources, "status": f"{search_decision} ({len(sources)} source{'s' if len(sources) != 1 else ''}), thinking…"}):
                    return
                validated = dict(validated)
                validated["messages"] = inject_context_into_last_user(
                    validated["messages"],
                    format_sources_context(
                        sources,
                        strict_grounding=strict_flag,
                        effort=effort,
                        max_snippet_chars=ctx_snippet_limit,
                        compact=is_local_model,
                    ),
                    strict_grounding=strict_flag,
                )
            else:
                search_decision = "Skipped (no reliable results)"
                if not emit_ndjson({"status": "No reliable web results, answering directly…"}):
                    return
        else:
            if not emit_ndjson({"status": "Thinking…" if reasoning_label not in ("off", "none") else "Generating…"}):
                return

        if not emit_ndjson({
            "meta": {
                "effort": effort,
                "web_mode": web_mode,
                "search_decision": search_decision,
                "search_provider": search_provider if sources else "none",
                "router": intent.get("router", "heuristic"),
                "reasoning_effort": reasoning_label,
            }
        }):
            return

        if is_groq_model(validated["model"]):
            api_key = get_groq_api_key()
            if not api_key:
                emit_ndjson({"error": "Groq API key is not configured. Add it in Server & Settings.", "done": True})
                return

            groq_payload = json.dumps(build_groq_request(validated)).encode("utf-8")
            req = urllib.request.Request(
                f"{GROQ_API_BASE}/chat/completions",
                data=groq_payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": SEARCH_USER_AGENT,
                },
                method="POST",
            )
            started_ns = time.monotonic_ns()
            total_out_tokens = 0
            finish_reason = None
            try:
                with urllib.request.urlopen(req, timeout=180) as upstream:
                    for raw_line in upstream:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        for ch in obj.get("choices") or []:
                            if ch.get("finish_reason"):
                                finish_reason = ch["finish_reason"]
                        text_chunk, reasoning_chunk, out_tok = parse_groq_sse_event(obj)
                        if out_tok > total_out_tokens:
                            total_out_tokens = out_tok
                        if text_chunk or reasoning_chunk:
                            msg_obj: dict = {}
                            if text_chunk:
                                msg_obj["content"] = text_chunk
                            if reasoning_chunk:
                                msg_obj["thinking"] = reasoning_chunk
                            if not emit_ndjson({"message": msg_obj, "done": False}):
                                return
                    elapsed_ns = max(1, time.monotonic_ns() - started_ns)
                    done_pkt: dict = {"done": True, "eval_count": total_out_tokens, "eval_duration": elapsed_ns}
                    if finish_reason:
                        done_pkt["done_reason"] = finish_reason
                    emit_ndjson(done_pkt)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")
                emit_ndjson({"error": _format_groq_http_error(exc.code, err_body), "done": True})
            except Exception as exc:
                emit_ndjson({"error": f"Could not reach Groq API. Details: {exc}", "done": True})
            return

        ollama_payload = json.dumps(build_ollama_chat_request(validated, model_meta=model_meta)).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=ollama_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=300) as upstream:
                for line in iter_ndjson_lines(upstream):
                    try:
                        self.wfile.write(line)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            emit_ndjson({"error": f"Ollama error: {err_body}", "done": True})
        except Exception as exc:
            msg = f"Could not reach Ollama at {OLLAMA_BASE_URL}. Make sure Ollama is running. Details: {exc}"
            emit_ndjson({"error": msg, "done": True})


def main():
    server = ThreadingHTTPServer((HOST, PORT), ChatbotHandler)
    url = f"http://{HOST}:{PORT}"
    print("=" * 56)
    print("  Concive by Ramanujan")
    print(f"  Dashboard URL : {url}")
    print(f"  Ollama API    : {OLLAMA_BASE_URL}")
    print("  Press Ctrl+C to stop.")
    print("=" * 56)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
