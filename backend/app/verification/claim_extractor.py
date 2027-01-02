"""Deterministic fact/slot extractor for claim-level verification & contradiction checks."""

from __future__ import annotations

import re
from typing import Dict, List, Set

from backend.app.models.schemas import EvidenceObject

_ROLE_PATTERNS: Dict[str, List[re.Pattern]] = {
    "captain": [
        re.compile(r"(?:\b(?:t20i?|odi|test|india(?:n)?|team)\s+){0,3}\bcaptain(?:\s+is|\s*[:|]\s*|\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"),
        re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+(?:is|serves\s+as|was\s+appointed|leads\s+India\s+as|will\s+captain)\s+(?:the\s+|India(?:'s)?\s+)?(?:current\s+|new\s+|regular\s+)?(?:t20i?\s+|odi\s+|test\s+)?captain"),
        re.compile(r"\|?\s*T20I?\s*\|\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s*\|", re.I),
        re.compile(r"skipper\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})", re.I),
    ],
    "coach": [
        re.compile(r"(?:head\s+)?coach(?:\s+is|\s*[:|]\s*|\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"),
        re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+(?:is|serves\s+as|was\s+appointed|became)\s+(?:the\s+)?(?:current\s+)?(?:head\s+)?coach"),
    ],
    "ceo": [
        re.compile(r"\bCEO(?:\s+is|\s*[:|]\s*|\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"),
        re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+(?:is|serves\s+as|became)\s+(?:the\s+)?(?:current\s+)?CEO\b"),
    ],
    "president": [
        re.compile(r"\bpresident(?:\s+is|\s*[:|]\s*|\s+)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"),
        re.compile(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\s+(?:is|serves\s+as)\s+(?:the\s+)?(?:current\s+)?president\b"),
    ],
}

_NAME_STOPWORDS = {
    "India", "Indian", "Cricket", "Team", "Board", "Control", "T20", "News", "Latest",
    "Current", "Former", "Skipper", "Captain", "Coach", "Head", "Regular", "Series",
    "World", "Cup", "Sri", "Lanka", "West", "Indies", "South", "Africa", "New", "Zealand",
    "Match", "Schedule", "Dates", "Official", "BCCI", "ICC", "December", "January",
}

_DATE_EXTRACT_RE = re.compile(
    r"\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s+20\d{2})?|"
    r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:\s+20\d{2})?)\b",
    re.I,
)
_VERSION_RE = re.compile(r"\bPython\s+(3\.\d{1,2}(?:\.\d{1,2})?)\b", re.I)
_UNCONFIRMED_RE = re.compile(
    r"\b(?:yet\s+to\s+announce|not\s+(?:yet\s+)?(?:officially\s+)?(?:announced|confirmed)|"
    r"no\s+(?:officially\s+)?(?:announced|confirmed)|tbd|to\s+be\s+announced|awaiting\s+confirmation|"
    r"unconfirmed|likely|expected\s+to|tentative|possible)\b",
    re.I,
)
_CONFIRMED_FIXTURE_RE = re.compile(
    r"\b(?:officially\s+confirmed|confirmed\s+schedule|will\s+play\s+(?:against|vs\.?)|scheduled\s+(?:for|to\s+begin\s+on))\b",
    re.I,
)


def _valid_person_name(cand: str) -> bool:
    parts = cand.strip().split()
    if len(parts) < 2 or len(parts) > 3:
        return False
    if any(p in _NAME_STOPWORDS or len(p) < 2 for p in parts):
        return False
    if any(not p[0].isupper() for p in parts):
        return False
    return True


def normalize_event_date(raw: str) -> str:
    months = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
        "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }
    s = re.sub(r"[,]+", " ", raw.strip())
    m1 = re.match(r"^([A-Za-z]+)\s+(\d{1,2})(?:\s+(20\d{2}))?$", s)
    if m1 and m1.group(1)[:3].lower() in months:
        mo = months[m1.group(1)[:3].lower()]
        dy = m1.group(2).zfill(2)
        yr = m1.group(3) or "XXXX"
        return f"{yr}-{mo}-{dy}"
    m2 = re.match(r"^(\d{1,2})\s+([A-Za-z]+)(?:\s+(20\d{2}))?$", s)
    if m2 and m2.group(2)[:3].lower() in months:
        dy = m2.group(1).zfill(2)
        mo = months[m2.group(2)[:3].lower()]
        yr = m2.group(3) or "XXXX"
        return f"{yr}-{mo}-{dy}"
    return s.lower()


def extract_role_candidates(ev: EvidenceObject, role: str) -> Set[str]:
    text = f"{ev.source_title}. {ev.supporting_passage}"
    out: Set[str] = set()
    for pat in _ROLE_PATTERNS.get(role, []):
        for m in pat.finditer(text):
            name = re.sub(r"\s+", " ", m.group(1)).strip()
            if _valid_person_name(name):
                out.add(name)
    return out


def extract_date_candidates(ev: EvidenceObject) -> Set[str]:
    # Inspect passage only (not published_at!) to avoid confusing article post dates with event dates
    out: Set[str] = set()
    for m in _DATE_EXTRACT_RE.finditer(ev.supporting_passage):
        norm = normalize_event_date(m.group(1))
        if norm:
            out.add(norm)
    return out


def extract_python_versions(ev: EvidenceObject) -> Set[str]:
    text = f"{ev.source_title} {ev.supporting_passage}"
    return {m.group(1) for m in _VERSION_RE.finditer(text)}


def extract_confirmation_signal(ev: EvidenceObject) -> str:
    txt = ev.supporting_passage
    if _UNCONFIRMED_RE.search(txt):
        return "unconfirmed"
    if _CONFIRMED_FIXTURE_RE.search(txt):
        return "confirmed"
    return "neutral"
