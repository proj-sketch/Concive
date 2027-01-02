"""End-to-end 7-stage RAG & Verification pipeline coordinator (GUI-independent)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from backend.app.core.config import EFFORT_BUDGETS, Settings
from backend.app.core.ollama_client import ResourceAwareOllamaClient
from backend.app.core.query_processor import analyze_query_deterministic, analyze_query_with_llm
from backend.app.models.schemas import (
    QueryAnalysis,
    TimeSensitivity,
    VerificationReport,
)
from backend.app.retrieval.document_processor import DocumentProcessor
from backend.app.search.orchestrator import SearchOrchestrator
from backend.app.storage.cache import SQLiteCache
from backend.app.storage.conversation_store import ConversationStore
from backend.app.storage.database import Database
from backend.app.verification.evidence_validator import validate_evidence


@dataclass
class PipelineContext:
    analysis: QueryAnalysis
    report: VerificationReport
    selected_model: str
    selected_role: str


class RAGPipeline:
    """Orchestrates Stages 2-5 independent of FastAPI or any GUI."""

    def __init__(
        self,
        settings: Settings,
        db: Optional[Database] = None,
        cache: Optional[SQLiteCache] = None,
        store: Optional[ConversationStore] = None,
        ollama: Optional[ResourceAwareOllamaClient] = None,
        orchestrator: Optional[SearchOrchestrator] = None,
        doc_processor: Optional[DocumentProcessor] = None,
    ):
        self.settings = settings
        self.db = db or Database(settings.sqlite_path)
        self.cache = cache or SQLiteCache(self.db)
        self.store = store or ConversationStore(self.db)
        self.ollama = ollama or ResourceAwareOllamaClient(settings)
        self.orchestrator = orchestrator or SearchOrchestrator(settings, self.db, self.cache)
        self.doc_processor = doc_processor or DocumentProcessor(settings, cache=self.cache)

    def choose_model(self, analysis: QueryAnalysis, explicit_model: Optional[str], routing: str = "explicit") -> Tuple[str, str]:
        if routing == "auto" or not explicit_model:
            if analysis.recommended_model_role == "secondary":
                return self.settings.secondary_model, "secondary"
            return self.settings.primary_model, "primary"
        role = "secondary" if explicit_model == self.settings.secondary_model else (
            "primary" if explicit_model == self.settings.primary_model else "custom"
        )
        return explicit_model, role

    async def analyze_and_verify(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        effort: str = "Medium",
        web_mode: str = "auto",
        fetch_pages: bool = True,
        max_results_override: Optional[int] = None,
        use_llm_query_analysis: bool = False,
        use_blood_browser: bool = False,
        conversation_id: Optional[str] = None,
    ) -> Tuple[QueryAnalysis, VerificationReport]:
        budget = EFFORT_BUDGETS.get(effort) or EFFORT_BUDGETS["Medium"]
        max_sqs = budget["max_subqueries"]
        if use_llm_query_analysis:
            analysis = await analyze_query_with_llm(
                query,
                ollama=self.ollama,
                model=self.settings.primary_model,
                history=history,
                max_subqueries=max_sqs,
                enable_llm=True,
            )
        else:
            analysis = analyze_query_deterministic(query, history=history, max_subqueries=max_sqs)

        if web_mode == "off":
            analysis.needs_search = False
            analysis.reason = "web_off"
            report = VerificationReport(last_checked=validate_evidence([], analysis).last_checked, abstention_recommended=False)
            return analysis, report

        should_search = analysis.needs_search or (web_mode == "on")
        if web_mode == "on" and not analysis.subqueries and not analysis.is_clock_only:
            analysis = analyze_query_deterministic(f"search the web for {query}", history=history, max_subqueries=max_sqs)
            analysis.original_query = query
            analysis.needs_search = True
            analysis.reason = "web_on"
            should_search = True
        elif web_mode == "auto" and effort == "Low" and analysis.reason not in ("explicit_web",):
            # Keep Low effort snappy unless explicitly asked to search online or live/current
            if analysis.time_sensitivity not in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT):
                should_search = False
                analysis.reason = "low_effort_skip"

        if not should_search or analysis.is_clock_only:
            analysis.needs_search = False
            return analysis, VerificationReport(abstention_recommended=False)

        max_res = max_results_override or budget["max_results"]
        raw_results, provider_summary = await self.orchestrator.orchestrate(analysis, max_results=max_res)
        evidence = await self.doc_processor.process_results(
            raw_results,
            analysis,
            fetch_pages=fetch_pages and budget["fetch_pages"] > 0,
            max_fetch=budget["fetch_pages"],
            max_evidence=budget["max_evidence"],
            use_blood_browser=use_blood_browser,
        )
        report = validate_evidence(evidence, analysis, provider_summary=provider_summary)
        try:
            self.store.log_evidence_report(conversation_id, query, report.model_dump())
        except Exception:
            pass
        return analysis, report

    def evidence_to_ui_sources(self, report: VerificationReport) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for ev in report.evidence:
            out.append(
                {
                    "id": ev.id,
                    "title": ev.source_title,
                    "url": ev.source_url,
                    "domain": ev.domain,
                    "snippet": ev.supporting_passage,
                    "published": ev.published_at[:10] if ev.published_at else "",
                    "published_at": ev.published_at,
                    "updated_at": ev.updated_at,
                    "retrieved_at": ev.retrieved_at,
                    "source": ev.provider,
                    "source_type": ev.source_type.value,
                    "authority_tier": ev.authority_tier,
                    "authority_score": ev.authority_score,
                    "freshness_status": ev.freshness_status.value,
                    "syndication_group": ev.syndication_group,
                    "extraction_mode": ev.extraction_mode,
                    "injection_flagged": ev.injection_flagged,
                }
            )
        return out
