"""Model status & hardware-aware single-model control endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request

from backend.app.core.config import EFFORT_BUDGETS, MODEL_ROLES

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models")
async def list_models(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    settings = request.app.state.settings
    connected, installed = await pipeline.ollama.list_models()
    return {
        "connected": connected,
        "ollama_url": settings.ollama_base_url,
        "primary_model": settings.primary_model,
        "secondary_model": settings.secondary_model,
        "active_resident_model": pipeline.ollama.active_model,
        "enforce_single_model": settings.enforce_single_model,
        "roles": MODEL_ROLES,
        "installed_models": installed,
        "effort_budgets": EFFORT_BUDGETS,
    }


@router.post("/models/unload")
async def unload_active_model(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    active = pipeline.ollama.active_model
    if not active:
        return {"unloaded": False, "model": None}
    ok = await pipeline.ollama.unload_model(active)
    return {"unloaded": ok, "model": active}
