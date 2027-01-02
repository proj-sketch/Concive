"""Hardware-aware configuration for the zero-cost local-first RAG & verification backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = PROJECT_ROOT / ".env"
DATA_DIR = BACKEND_ROOT / "data"
SQLITE_DB_PATH = DATA_DIR / "concive_rag.db"


def read_dotenv_value(name: str, path: Path = ENV_FILE_PATH) -> str:
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    try:
        if not path.exists():
            return ""
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def _env_bool(name: str, default: bool) -> bool:
    val = read_dotenv_value(name)
    if not val:
        return default
    return val.lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    val = read_dotenv_value(name)
    try:
        return int(val) if val else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    val = read_dotenv_value(name)
    try:
        return float(val) if val else default
    except ValueError:
        return default


@dataclass
class Settings:
    # Local Ollama runtime (8 GB RAM / MX250 2 GB VRAM / i5-10210U)
    ollama_base_url: str = field(
        default_factory=lambda: read_dotenv_value("OLLAMA_BASE_URL").rstrip("/") or "http://127.0.0.1:11434"
    )
    primary_model: str = field(
        default_factory=lambda: read_dotenv_value("CONCIVE_PRIMARY_MODEL") or "qwen3.5:2b"
    )
    secondary_model: str = field(
        default_factory=lambda: read_dotenv_value("CONCIVE_SECONDARY_MODEL") or "qwen2.5-coder:1.5b"
    )
    # Single-model memory guard: unload previously loaded model via keep_alive=0 on switch.
    enforce_single_model: bool = field(default_factory=lambda: _env_bool("CONCIVE_SINGLE_MODEL", True))
    ollama_keep_alive: str = field(default_factory=lambda: read_dotenv_value("CONCIVE_KEEP_ALIVE") or "3m")

    # Optional Blood Browser CLI (disabled/unused if binary is not installed)
    blood_browser_path: str = field(default_factory=lambda: read_dotenv_value("BLOOD_BROWSER_PATH"))
    blood_browser_enabled: bool = field(default_factory=lambda: _env_bool("BLOOD_BROWSER_ENABLED", False))
    blood_browser_timeout_sec: float = field(default_factory=lambda: _env_float("BLOOD_BROWSER_TIMEOUT_SEC", 12.0))
    blood_browser_max_concurrency: int = field(default_factory=lambda: _env_int("BLOOD_BROWSER_MAX_CONCURRENCY", 1))
    blood_browser_retries: int = field(default_factory=lambda: _env_int("BLOOD_BROWSER_RETRIES", 1))
    blood_browser_wait_until: str = field(default_factory=lambda: read_dotenv_value("BLOOD_BROWSER_WAIT_UNTIL") or "load")

    # Free search & optional self-hosted metasearch
    searxng_url: str = field(default_factory=lambda: read_dotenv_value("SEARXNG_URL").rstrip("/"))
    enable_optional_paid_providers: bool = field(
        default_factory=lambda: _env_bool("CONCIVE_ENABLE_PAID_PROVIDERS", False)
    )
    user_agent: str = "ConciveLocalRAG/2.0 (local-first research assistant)"

    # Performance & RAM guards
    max_fetch_concurrency: int = field(default_factory=lambda: _env_int("CONCIVE_MAX_FETCH_CONCURRENCY", 4))
    max_provider_concurrency: int = field(default_factory=lambda: _env_int("CONCIVE_MAX_PROVIDER_CONCURRENCY", 4))
    max_document_bytes: int = field(default_factory=lambda: _env_int("CONCIVE_MAX_DOC_BYTES", 450_000))
    max_extracted_chars: int = field(default_factory=lambda: _env_int("CONCIVE_MAX_EXTRACTED_CHARS", 12_000))
    search_timeout_sec: float = field(default_factory=lambda: _env_float("CONCIVE_SEARCH_TIMEOUT_SEC", 9.0))
    fetch_timeout_sec: float = field(default_factory=lambda: _env_float("CONCIVE_FETCH_TIMEOUT_SEC", 7.5))
    provider_retries: int = field(default_factory=lambda: _env_int("CONCIVE_PROVIDER_RETRIES", 1))
    provider_min_interval_sec: float = field(default_factory=lambda: _env_float("CONCIVE_PROVIDER_MIN_INTERVAL", 0.6))
    provider_cooldown_sec: float = field(default_factory=lambda: _env_float("CONCIVE_PROVIDER_COOLDOWN", 60.0))

    # Storage & cache
    sqlite_path: Path = field(default_factory=lambda: Path(read_dotenv_value("CONCIVE_DB_PATH") or SQLITE_DB_PATH))
    search_cache_ttl_sec: int = field(default_factory=lambda: _env_int("CONCIVE_SEARCH_CACHE_TTL", 600))
    doc_cache_ttl_sec: int = field(default_factory=lambda: _env_int("CONCIVE_DOC_CACHE_TTL", 1800))
    static_cache_ttl_sec: int = field(default_factory=lambda: _env_int("CONCIVE_STATIC_CACHE_TTL", 86400))

    # HTTP server limits
    host: str = field(default_factory=lambda: read_dotenv_value("CONCIVE_HOST") or "127.0.0.1")
    port: int = field(default_factory=lambda: _env_int("CONCIVE_PORT", 8000))
    max_request_body_bytes: int = 2 * 1024 * 1024


MODEL_ROLES: Dict[str, dict] = {
    "primary": {
        "role": "primary",
        "responsibilities": [
            "general reasoning",
            "query understanding",
            "conversational responses",
            "evidence synthesis",
            "answer generation",
        ],
    },
    "secondary": {
        "role": "secondary",
        "responsibilities": [
            "coding and programming tasks",
            "debugging and refactoring",
            "structured code extraction",
        ],
    },
}

EFFORT_BUDGETS: Dict[str, dict] = {
    "Low": {
        "max_subqueries": 1,
        "max_results": 3,
        "fetch_pages": 0,
        "max_evidence": 4,
        "ollama_num_ctx": 2048,
        "ollama_num_predict": 512,
        "temperature": 0.15,
    },
    "Medium": {
        "max_subqueries": 2,
        "max_results": 5,
        "fetch_pages": 2,
        "max_evidence": 6,
        "ollama_num_ctx": 3584,
        "ollama_num_predict": 900,
        "temperature": 0.2,
    },
    "High": {
        "max_subqueries": 3,
        "max_results": 7,
        "fetch_pages": 3,
        "max_evidence": 8,
        "ollama_num_ctx": 4096,
        "ollama_num_predict": 1400,
        "temperature": 0.25,
    },
    "Extra": {
        "max_subqueries": 4,
        "max_results": 9,
        "fetch_pages": 4,
        "max_evidence": 10,
        "ollama_num_ctx": 5120,
        "ollama_num_predict": 1800,
        "temperature": 0.25,
    },
    "Max": {
        "max_subqueries": 4,
        "max_results": 10,
        "fetch_pages": 5,
        "max_evidence": 12,
        "ollama_num_ctx": 6144,
        "ollama_num_predict": 2200,
        "temperature": 0.2,
    },
}


def get_settings() -> Settings:
    return Settings()
