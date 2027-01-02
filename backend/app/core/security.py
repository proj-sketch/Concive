"""URL validation, SSRF protection, canonicalization, and prompt-injection defense."""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Callable, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PARAM_PREFIXES = ("utm_", "ga_", "mc_", "yclid", "fbclid", "gclid", "msclkid", "ref_src", "ref")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions?|prompts?|rules?)", re.I),
    re.compile(r"disregard\s+(?:all\s+)?(?:system|previous|prior)\s+(?:instructions?|prompts?)", re.I),
    re.compile(r"you\s+are\s+now\s+(?:in\s+)?(?:developer|admin|jailbreak|dan)\s+mode", re.I),
    re.compile(r"<\s*/?\s*(?:system|instructions|evidence|evidence_data|verification_report|verification_summary|contradictions|assistant|tool_call)\s*>", re.I),
    re.compile(r"reveal\s+(?:your|the)\s+(?:system\s+prompt|api\s+key|secret)", re.I),
    re.compile(r"execute\s+(?:this\s+)?(?:shell|bash|powershell|python|command)", re.I),
]
_BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal", "metadata.internal"}


def safe_domain(url: str) -> str:
    try:
        host = (urlsplit(url or "").hostname or "").strip().lower()
    except Exception:
        return ""
    if host.startswith("www."):
        host = host[4:]
    elif host.startswith("m."):
        host = host[2:]
    return host


def is_ip_public(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(
    url: str,
    allow_http: bool = True,
    resolver: Optional[Callable[[str], List[str]]] = None,
) -> Tuple[bool, str]:
    """Validate that a URL is safe to fetch (no local/private IPs, no non-HTTP schemes)."""
    raw = (url or "").strip()
    if not raw or len(raw) > 2048:
        return False, "Empty or oversized URL"
    try:
        parsed = urlsplit(raw)
    except Exception:
        return False, "Malformed URL"

    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed_schemes:
        return False, f"Disallowed scheme: {parsed.scheme or 'none'}"
    if parsed.username or parsed.password:
        return False, "Embedded credentials are not allowed"

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname"
    if host in _BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        return False, f"Blocked local hostname: {host}"

    # Literal IP check first
    try:
        ipaddress.ip_address(host)
        if not is_ip_public(host):
            return False, f"Non-public IP address: {host}"
        return True, "ok"
    except ValueError:
        pass

    # DNS check
    ips: List[str] = []
    try:
        if resolver is not None:
            ips = resolver(host)
        else:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            ips = sorted({info[4][0] for info in infos if info and info[4]})
    except OSError as exc:
        return False, f"DNS resolution failed: {exc}"

    if not ips:
        return False, "DNS returned no addresses"
    for ip_str in ips:
        try:
            if not is_ip_public(ip_str):
                return False, f"Hostname resolved to non-public IP: {ip_str}"
        except ValueError:
            return False, f"Invalid resolved IP: {ip_str}"
    return True, "ok"


def canonicalize_url(url: str) -> str:
    try:
        parsed = urlsplit((url or "").strip())
    except Exception:
        return (url or "").strip()
    if not parsed.scheme or not parsed.netloc:
        return (url or "").strip()
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if (scheme == "https" and netloc.endswith(":443")) or (scheme == "http" and netloc.endswith(":80")):
        netloc = netloc.rsplit(":", 1)[0]
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if len(path) > 1:
        path = path.rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not any(k.lower().startswith(pref) for pref in _TRACKING_PARAM_PREFIXES)
    ]
    kept_params.sort()
    query = urlencode(kept_params)
    return urlunsplit((scheme, netloc, path, query, ""))


def detect_prompt_injection(text: str) -> bool:
    if not text:
        return False
    return any(pat.search(text) for pat in _PROMPT_INJECTION_PATTERNS)


def sanitize_untrusted_text(text: str, max_chars: int = 12_000) -> Tuple[str, bool]:
    """Strip control characters, neutralize fake XML delimiters, and flag injection patterns."""
    if not text:
        return "", False
    cleaned = _CONTROL_CHARS_RE.sub("", str(text))
    flagged = detect_prompt_injection(cleaned)
    # Neutralize closing/opening XML delimiter tags so untrusted text cannot escape data fences.
    cleaned = re.sub(
        r"<\s*(/?)\s*(system|instructions|evidence|evidence_data|verification_report|verification_summary|contradictions|context|assistant|user|tool_call)\b[^>]*>",
        r"[blocked-tag:\1\2]",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:max_chars], flagged
