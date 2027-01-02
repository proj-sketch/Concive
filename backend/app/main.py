"""FastAPI application entrypoint for Concive Local-First AI Search, Retrieval & Verification."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from backend.app.api.chat import router as chat_router
from backend.app.api.models import router as models_router
from backend.app.api.search import router as search_router
from backend.app.core.config import EFFORT_BUDGETS, PROJECT_ROOT, Settings, get_settings
from backend.app.generation.answer_generator import RAGPipeline
from backend.app.retrieval.extractor import BS4_AVAILABLE, TRAFILATURA_AVAILABLE
from backend.app.search.providers.duckduckgo import DDGS_AVAILABLE

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import app as legacy  # noqa: E402  (keeps TinyASR, optional Groq/.env helpers, & UI compat intact)

INDEX_HTML_PATH = Path(PROJECT_ROOT) / "index.html"


def create_app(settings: Settings | None = None, pipeline: RAGPipeline | None = None) -> FastAPI:
    cfg = settings or get_settings()
    app = FastAPI(
        title="Concive Local-First RAG & Verification API",
        version="2.0.0",
        description="Free, modular 7-stage search, retrieval, verification & local LLM synthesis engine.",
    )
    app.state.settings = cfg
    app.state.pipeline = pipeline or RAGPipeline(cfg)

    app.include_router(chat_router)
    app.include_router(search_router)
    app.include_router(models_router)

    @app.get("/")
    async def serve_index():
        if not INDEX_HTML_PATH.exists():
            raise HTTPException(status_code=404, detail="index.html not found")
        return FileResponse(str(INDEX_HTML_PATH), media_type="text/html; charset=utf-8")

    @app.get("/chat/{chat_id}")
    async def serve_chat_deep_link(chat_id: str):
        if not legacy.is_index_route(f"/chat/{chat_id}"):
            raise HTTPException(status_code=404, detail="Invalid chat link")
        return FileResponse(str(INDEX_HTML_PATH), media_type="text/html; charset=utf-8")

    @app.get("/api/status")
    async def api_status() -> Dict[str, Any]:
        pl: RAGPipeline = app.state.pipeline
        connected, models = await pl.ollama.list_models(timeout=3.0)
        capabilities: Dict[str, Any] = {}
        model_meta: Dict[str, Any] = dict(legacy.GROQ_MODEL_META)
        if connected and models:
            for m in models:
                caps, meta = await pl.ollama.fetch_model_details(m, timeout=2.5)
                capabilities[m] = caps
                model_meta[m] = meta

        default_model = (
            cfg.primary_model
            if cfg.primary_model in models
            else (models[0] if models else cfg.primary_model)
        )
        return {
            "connected": connected,
            "ollama_url": cfg.ollama_base_url,
            "models": models,
            "default_model": default_model,
            "model_capabilities": capabilities,
            "model_meta": model_meta,
            "effort_options": legacy.EFFORT_OPTIONS_MAP,
            "effort_search": legacy.EFFORT_SEARCH_CONFIG,
            "cloud": legacy.build_cloud_status(),
            "search": {
                **legacy.build_search_status(),
                "active_provider": "local_rag_free",
            },
            "blood_browser": pl.doc_processor.fetcher.blood_browser.get_status(),
            "asr": legacy.build_asr_status(),
            "rag": {
                "enabled": True,
                "budget": "₹0 (free providers only)",
                "primary_model": cfg.primary_model,
                "secondary_model": cfg.secondary_model,
                "active_resident_model": pl.ollama.active_model,
                "enforce_single_model": cfg.enforce_single_model,
                "extractors": {
                    "ddgs": DDGS_AVAILABLE,
                    "beautifulsoup4": BS4_AVAILABLE,
                    "trafilatura": TRAFILATURA_AVAILABLE,
                },
                "providers": [p.model_dump() for p in pl.orchestrator.get_provider_health()],
                "effort_budgets": EFFORT_BUDGETS,
            },
        }

    # Optional legacy .env config endpoint (kept so existing Settings UI never breaks)
    @app.post("/api/cloud/config")
    async def api_cloud_config(request: Request) -> JSONResponse:
        payload = await request.json()
        provider = str(payload.get("provider") or "groq").strip().lower()
        save_map = {
            "groq": legacy.save_groq_api_key,
            "tavily": legacy.save_tavily_api_key,
            "brave": legacy.save_brave_api_key,
        }
        if provider not in save_map:
            return JSONResponse(status_code=400, content={"error": "provider must be 'groq', 'tavily', or 'brave'"})
        save_fn = save_map[provider]
        if payload.get("clear") is True:
            save_fn("")
            return JSONResponse({"cloud": legacy.build_cloud_status(), "search": legacy.build_search_status()})
        api_key = payload.get("api_key")
        if not isinstance(api_key, str) or not api_key.strip():
            return JSONResponse(status_code=400, content={"error": "api_key must be a non-empty string"})
        save_fn(api_key.strip()[:300])
        return JSONResponse({"cloud": legacy.build_cloud_status(), "search": legacy.build_search_status()})

    # TinyASR voice streaming compatibility routes (preserves real-time voice input!)
    @app.post("/api/transcribe/stream/start")
    async def asr_start(model: str = Query(default=legacy.TINYASR_DEFAULT_MODEL), language: str = Query(default=legacy.TINYASR_DEFAULT_LANGUAGE)):
        if not legacy.TINYASR_AVAILABLE:
            return JSONResponse(status_code=503, content={"error": "TinyASR is not installed"})
        legacy.cleanup_stale_asr_streams()
        with legacy._asr_streams_lock:
            if len(legacy._asr_streams) >= legacy.MAX_ASR_STREAMS:
                return JSONResponse(status_code=429, content={"error": "Too many active voice streams"})
        try:
            asr_model = await asyncio.to_thread(legacy.get_asr_model, model)
            stream = asr_model.stream(language=language or None)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": f"Failed to start voice stream: {exc}"})
        sid = uuid.uuid4().hex[:12]
        with legacy._asr_streams_lock:
            legacy._asr_streams[sid] = {"stream": stream, "updated_at": legacy.time.monotonic()}
        return {"session_id": sid, "model": model, "language": language}

    @app.post("/api/transcribe/stream/push")
    async def asr_push(request: Request, session: str = Query(...)):
        pcm = await request.body()
        if not pcm or len(pcm) > legacy.TINYASR_MAX_PUSH_BYTES or len(pcm) % 2 != 0:
            return JSONResponse(status_code=400, content={"error": "Invalid PCM chunk"})
        with legacy._asr_streams_lock:
            entry = legacy._asr_streams.get(session)
            if not entry:
                return JSONResponse(status_code=404, content={"error": "Voice session not found"})
            entry["updated_at"] = legacy.time.monotonic()
            stream = entry["stream"]
        try:
            events = await asyncio.to_thread(stream.push_pcm, pcm)
            committed, partial = legacy.format_stream_events(events)
            return {"committed": committed, "partial": partial}
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": f"Stream error: {exc}"})

    @app.post("/api/transcribe/stream/finish")
    async def asr_finish(session: str = Query(...)):
        with legacy._asr_streams_lock:
            entry = legacy._asr_streams.pop(session, None)
        if not entry:
            return JSONResponse(status_code=404, content={"error": "Voice session not found"})
        try:
            events = await asyncio.to_thread(entry["stream"].finish)
            committed, partial = legacy.format_stream_events(events)
            return {"committed": committed, "partial": partial}
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": f"Finish error: {exc}"})
        finally:
            try:
                entry["stream"].close()
            except Exception:
                pass

    @app.post("/api/transcribe/stream/cancel")
    async def asr_cancel(session: str = Query(...)):
        with legacy._asr_streams_lock:
            entry = legacy._asr_streams.pop(session, None)
        if entry:
            try:
                entry["stream"].close()
            except Exception:
                pass
        return {"cancelled": True}

    @app.post("/api/transcribe")
    async def asr_batch(request: Request, engine: str = Query(default="tinyasr"), model: str = Query(default=legacy.TINYASR_DEFAULT_MODEL), language: str = Query(default=legacy.TINYASR_DEFAULT_LANGUAGE)):
        body = await request.body()
        if not body:
            return JSONResponse(status_code=400, content={"error": "Empty audio body"})
        suffix = legacy.audio_suffix_for_content_type(request.headers.get("content-type", ""))
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            Path(tmp_path).write_bytes(body)
            if engine == "tinyasr":
                if not legacy.TINYASR_AVAILABLE:
                    return JSONResponse(status_code=503, content={"error": "TinyASR is not installed"})
                asr_model = await asyncio.to_thread(legacy.get_asr_model, model)
                if suffix == ".wav":
                    with wave.open(tmp_path, "rb") as wf:
                        pcm = wf.readframes(wf.getnframes())
                else:
                    pcm = body
                res = await asyncio.to_thread(asr_model.transcribe, pcm, language=language or None)
                text = str(getattr(res, "text", res) or "").strip()
                return {"text": text, "engine": engine}
            return JSONResponse(status_code=503, content={"error": f"Engine '{engine}' unavailable"})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": f"Transcription failed: {exc}"})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return app


app = create_app()
