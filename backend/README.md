# Concive Local-First AI Search, Retrieval & Verification Backend

Zero-cost (₹0), modular 7-stage RAG & Verification architecture designed for **Windows 11 · i5-10210U · MX250 (2 GB VRAM) · 8 GB RAM**.

## Architecture

1. **Stage 1 — User Query** (`backend/app/api/chat.py`, `backend/app/api/search.py`): Accepts natural-language questions and conversational history.
2. **Stage 2 — Query Understanding** (`backend/app/core/query_processor.py`): Deterministic + optional schema-validated Ollama analysis extracting intent, entities, time sensitivity, provider hints, and independently verifiable subqueries.
3. **Stage 3 — Search Orchestration** (`backend/app/search/orchestrator.py`): Routes subqueries across free public providers with rate limiting, timeouts, retries, health tracking, circuit-breaker cooldowns, SQLite TTL caching, and canonical URL deduplication:
   - `duckduckgo` (`ddgs` library, with Instant Answer API fallback)
   - `official_sources` (Bing/Google News RSS, arXiv API, Hugging Face Hub API, GitHub API, Python.org releases RSS)
   - `wikipedia` (MediaWiki search + intro extracts)
   - `wikidata` (structured entity claims)
   - `searxng` (optional self-hosted metasearch via `SEARXNG_URL`)
4. **Stage 4 — Retrieval & Extraction** (`backend/app/retrieval/`): Async `httpx` SSRF-safe fetcher with redirect validation, `robots.txt` check, size caps, BeautifulSoup4 / optional Trafilatura / stdlib extraction, real-only `published_at`/`updated_at` parsing, prompt-injection sanitization, passage selection, and Jaccard syndication clustering.
5. **Stage 5 — Verification Engine** (`backend/app/verification/`): Deterministic Python rules independent of LLM confidence:
   - Source authority tiers (official/sports_official → government/academic → news/repository → specialist/encyclopedia → community → unverified) + relevance adjustment
   - Recency evaluation (`fresh`, `acceptable`, `stale`, `undated`, `not_time_sensitive`)
   - Syndication-aware independent corroboration
   - Contradiction detection (officeholder/name conflicts, outdated vs current, confirmation status conflicts, divergent event dates, Python branch mismatches)
   - Claim statuses (`VERIFIED`, `PARTIALLY_VERIFIED`, `CONFLICTING`, `UNVERIFIED`, `OUTDATED`) + uncalibrated evidence-based reliability (`High`, `Medium`, `Low`, `Insufficient`) + abstention gate
6. **Stage 6 — Generation** (`backend/app/generation/`): XML data-fenced prompts (`<evidence_data>`), single-model-at-a-time Ollama eviction (`keep_alive: 0` on switch), deterministic abstention when evidence is insufficient or stale.
7. **Stage 7 — Citations** (`backend/app/generation/citation_formatter.py`): Post-generation `[n]` bounds check and invented-URL removal, plus UI evidence inspection and verification badges.

## Dependencies

| Package | Purpose | Cost |
| --- | --- | --- |
| `fastapi` | Modular async HTTP API server | Free / MIT |
| `uvicorn` | ASGI server to run FastAPI locally | Free / BSD |
| `pydantic` | Strict schema validation across all 7 stages | Free / MIT |
| `httpx` | Async HTTP client with timeouts & streaming | Free / BSD |
| `ddgs` | Free DuckDuckGo web & news search (no API key) | Free / MIT |
| `beautifulsoup4` | Lightweight HTML parsing & real-date metadata extraction | Free / MIT |
| `pytest`, `pytest-asyncio` | Automated unit, integration & async tests | Free / MIT |
| `psutil` | RAM/CPU telemetry during evaluation | Free / BSD |

*Optional (not required):* `trafilatura` (heavier compiled HTML extractor, auto-used if installed), self-hosted SearXNG (`SEARXNG_URL`).

## Configuration (Environment Variables)

- `CONCIVE_PRIMARY_MODEL` (default: `qwen3.5:2b` — general reasoning, query understanding, conversational responses, and evidence synthesis)
- `CONCIVE_SECONDARY_MODEL` (default: `qwen2.5-coder:1.5b` — coding and programming tasks)
- `CONCIVE_SINGLE_MODEL` (default: `true` — unloads previous local model via `keep_alive: 0` before loading another)
- `OLLAMA_BASE_URL` (default: `http://127.0.0.1:11434`)
- `SEARXNG_URL` (optional; leave empty to disable)
- `CONCIVE_DB_PATH` (default: `backend/data/concive_rag.db`)

### Optional Blood Browser CLI Configuration (`backend/app/retrieval/blood_browser.py`)

Blood Browser is optional and not installed/bundled automatically. HTTPX + BeautifulSoup4 remains the first-choice static fetcher; Blood Browser runs only on JS-shell pages or failed static fetches (never bypassing `robots.txt`).

- `BLOOD_BROWSER_PATH` — explicit path to `blood-browser` / `blood-browser.exe` (falls back to `PATH` and `%LOCALAPPDATA%\Programs\Blood Browser\blood-browser.exe`)
- `BLOOD_BROWSER_ENABLED` (default: `false`) — enable Blood Browser globally without toggling per request
- `BLOOD_BROWSER_TIMEOUT_SEC` (default: `12.0`) — per-URL subprocess timeout (kills process on timeout or cancellation)
- `BLOOD_BROWSER_MAX_CONCURRENCY` (default: `1`) — max concurrent browser subprocesses (keeps 8 GB RAM usage safe)
- `BLOOD_BROWSER_RETRIES` (default: `1`) — retry count on transient subprocess failure
- `BLOOD_BROWSER_WAIT_UNTIL` (default: `load`) — CLI wait strategy passed via `--wait-until`
- `BLOOD_BROWSER_NO_UPDATE_NOTIFIER=1` — set automatically on every sanitized subprocess environment (all `.env` API keys are stripped)

*Legacy note:* `app.py` retains legacy Blood Browser helpers strictly for backward compatibility with `tests/test_concive.py` and existing helper imports. `backend/app/` (FastAPI) is the single runtime source of truth for Blood Browser status and retrieval.

## Running Locally

```powershell
# Start Ollama (if not already running)
ollama serve

# Install dependencies (from repo root)
python -m pip install -r backend\requirements.txt

# Launch the modular FastAPI backend (serves Concive UI at http://127.0.0.1:8000)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Key API Endpoints

- `GET /` & `GET /chat/{chat_id}` — Concive UI
- `GET /api/status` — Ollama, RAG pipeline, providers, models, TinyASR status
- `POST /api/chat` — NDJSON streaming chat through the 7-stage verification pipeline
- `POST /api/search` — Retrieval + extracted `EvidenceObject[]`
- `POST /api/search/verify` — Full `VerificationReport` JSON
- `GET /api/providers/health` — Free provider health & latency metrics
- `GET /api/models` & `POST /api/models/unload` — Hardware-aware single-model manager
- `GET /api/conversations`, `GET /api/conversations/{id}`, `GET /api/evidence/recent` — SQLite store

## Testing

```powershell
python -m pytest backend\tests -v
python -m unittest discover -s tests -v
node --test tests\test_frontend.mjs
```
