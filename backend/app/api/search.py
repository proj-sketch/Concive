"""Search, verification, provider-health, and cache endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Request

from backend.app.models.schemas import SearchRequest, VerifyRequest

router = APIRouter(prefix="/api", tags=["search"])


@router.post("/search")
async def api_search(body: SearchRequest, request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    hist = [m.model_dump() for m in body.history]
    analysis, report = await pipeline.analyze_and_verify(
        query=body.query,
        history=hist,
        effort=body.effort,
        web_mode="on",
        fetch_pages=body.fetch_pages,
        max_results_override=body.max_results,
        use_llm_query_analysis=body.use_llm_query_analysis,
        use_blood_browser=body.use_blood_browser,
    )
    return {
        "query_analysis": analysis.model_dump(),
        "sources": pipeline.evidence_to_ui_sources(report),
        "evidence": [e.model_dump() for e in report.evidence],
        "provider_summary": report.provider_summary,
        "last_checked": report.last_checked,
    }


@router.post("/search/verify")
async def api_search_verify(body: VerifyRequest, request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    analysis, report = await pipeline.analyze_and_verify(
        query=body.query,
        effort=body.effort,
        web_mode="on",
        fetch_pages=body.fetch_pages,
        max_results_override=body.max_results,
        use_llm_query_analysis=body.use_llm_query_analysis,
        use_blood_browser=body.use_blood_browser,
    )
    return {
        "query_analysis": analysis.model_dump(),
        "verification": report.model_dump(),
    }


@router.get("/providers/health")
async def api_providers_health(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    providers = [h.model_dump() for h in pipeline.orchestrator.get_provider_health()]
    return {
        "budget": "₹0 (free providers only)",
        "paid_keys_required": False,
        "providers": providers,
    }


@router.post("/cache/clear")
async def api_cache_clear(request: Request) -> Dict[str, Any]:
    pipeline = request.app.state.pipeline
    pipeline.cache.clear()
    return {"cleared": True}
