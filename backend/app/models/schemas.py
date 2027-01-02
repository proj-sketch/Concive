"""Shared Pydantic v2 schemas for the 7-stage local-first RAG & verification pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class IntentType(str, Enum):
    GENERAL_KNOWLEDGE = "general_knowledge"
    CURRENT_INFO = "current_info"
    REALTIME_INFO = "realtime_info"
    NEWS = "news"
    RESEARCH = "research"
    COMPARISON = "comparison"
    TECHNICAL = "technical"
    CODING = "coding"
    RECOMMENDATION = "recommendation"
    MULTI_PART = "multi_part"
    LOCAL_TASK = "local_task"


class TimeSensitivity(str, Enum):
    STATIC = "static"
    RECENT = "recent"
    CURRENT = "current"
    LIVE = "live"


class SourceType(str, Enum):
    OFFICIAL = "official"
    SPORTS_OFFICIAL = "sports_official"
    GOVERNMENT = "government"
    ACADEMIC = "academic"
    REPOSITORY = "repository"
    ENCYCLOPEDIA = "encyclopedia"
    NEWS = "news"
    SPECIALIST = "specialist"
    COMMUNITY = "community"
    UNVERIFIED = "unverified"


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    CONFLICTING = "CONFLICTING"
    UNVERIFIED = "UNVERIFIED"
    OUTDATED = "OUTDATED"


class ConfidenceLevel(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    INSUFFICIENT = "Insufficient"


class FreshnessStatus(str, Enum):
    FRESH = "fresh"
    ACCEPTABLE = "acceptable"
    STALE = "stale"
    UNDATED = "undated"
    NOT_TIME_SENSITIVE = "not_time_sensitive"


class ExtractedEntities(BaseModel):
    people: List[str] = Field(default_factory=list)
    organizations: List[str] = Field(default_factory=list)
    countries: List[str] = Field(default_factory=list)
    products: List[str] = Field(default_factory=list)
    technologies: List[str] = Field(default_factory=list)
    sports_teams: List[str] = Field(default_factory=list)
    dates: List[str] = Field(default_factory=list)
    locations: List[str] = Field(default_factory=list)


class SubQuery(BaseModel):
    id: str
    question: str
    search_query: str
    category: str = "general"
    required_fact: str = ""
    time_sensitive: bool = False


class QueryAnalysis(BaseModel):
    original_query: str
    resolved_query: str
    intent: IntentType = IntentType.GENERAL_KNOWLEDGE
    secondary_intents: List[IntentType] = Field(default_factory=list)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    time_sensitivity: TimeSensitivity = TimeSensitivity.STATIC
    needs_search: bool = False
    is_code_task: bool = False
    is_clock_only: bool = False
    recommended_model_role: str = "primary"  # "primary" or "secondary"
    subqueries: List[SubQuery] = Field(default_factory=list)
    provider_hints: List[str] = Field(default_factory=list)
    reason: str = "heuristic"
    analyzer_used: str = "deterministic"


class SearchResultItem(BaseModel):
    title: str
    url: str
    domain: str
    snippet: str = ""
    published_at: Optional[str] = None
    updated_at: Optional[str] = None
    retrieved_at: str = Field(default_factory=utc_now_iso)
    provider: str = "unknown"
    source_type: SourceType = SourceType.UNVERIFIED
    query: str = ""
    subquery_id: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class ProviderHealth(BaseModel):
    name: str
    enabled: bool = True
    configured: bool = True
    healthy: bool = True
    consecutive_failures: int = 0
    cooldown_until: Optional[float] = None
    last_checked: Optional[str] = None
    last_latency_ms: Optional[float] = None
    last_error: Optional[str] = None
    requires_api_key: bool = False
    notes: str = ""


class RetrievedDocument(BaseModel):
    url: str
    canonical_url: str
    domain: str
    title: str
    provider: str
    source_type: SourceType = SourceType.UNVERIFIED
    published_at: Optional[str] = None
    updated_at: Optional[str] = None
    retrieved_at: str = Field(default_factory=utc_now_iso)
    extracted_text: str = ""
    relevant_passages: List[str] = Field(default_factory=list)
    query: str = ""
    subquery_id: Optional[str] = None
    content_fingerprint: str = ""
    fetch_status: str = "snippet_only"  # "fetched", "snippet_only", "blocked_robots", "failed"
    injection_flagged: bool = False


class EvidenceObject(BaseModel):
    id: str
    claim: str = ""
    source_title: str
    source_url: str
    domain: str
    published_at: Optional[str] = None
    updated_at: Optional[str] = None
    retrieved_at: str = Field(default_factory=utc_now_iso)
    supporting_passage: str
    source_type: SourceType = SourceType.UNVERIFIED
    query: str = ""
    subquery_id: Optional[str] = None
    provider: str = ""
    authority_tier: int = 6  # 1 (highest official) .. 6 (unverified)
    authority_score: float = 0.2
    relevance_score: float = 0.0
    freshness_status: FreshnessStatus = FreshnessStatus.UNDATED
    age_days: Optional[float] = None
    syndication_group: str = ""
    content_fingerprint: str = ""
    extraction_mode: str = "snippet_only"
    injection_flagged: bool = False


class ContradictionItem(BaseModel):
    topic: str
    dimension: str  # "date", "name", "number", "confirmation", "outdated_vs_current"
    summary: str
    values: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    severity: str = "medium"  # "low", "medium", "high"


class ClaimVerification(BaseModel):
    claim: str
    subquery: str = ""
    subquery_id: Optional[str] = None
    status: VerificationStatus = VerificationStatus.UNVERIFIED
    confirmation_status: str = "unknown"  # "official_confirmed", "unconfirmed_or_tentative", "unknown"
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    contradicting_evidence_ids: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list)
    freshness_status: FreshnessStatus = FreshnessStatus.UNDATED
    independent_source_count: int = 0
    reason: str = ""


class VerificationReport(BaseModel):
    overall_status: VerificationStatus = VerificationStatus.UNVERIFIED
    confidence: ConfidenceLevel = ConfidenceLevel.INSUFFICIENT
    reliability_factors: Dict[str, Any] = Field(default_factory=dict)
    claims: List[ClaimVerification] = Field(default_factory=list)
    contradictions: List[ContradictionItem] = Field(default_factory=list)
    unverified_claims: List[str] = Field(default_factory=list)
    evidence: List[EvidenceObject] = Field(default_factory=list)
    sources_count: int = 0
    independent_groups: int = 0
    last_checked: str = Field(default_factory=utc_now_iso)
    abstention_recommended: bool = False
    abstention_reason: Optional[str] = None
    provider_summary: List[Dict[str, Any]] = Field(default_factory=list)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    mode: str = "chat"
    effort: str = "Medium"
    speed_mode: Optional[str] = None
    think: Optional[bool] = None
    web_mode: str = "auto"
    use_groq_router: bool = False
    use_blood_browser: bool = False
    use_local_rag: bool = True
    use_llm_query_analysis: bool = True
    conversation_id: Optional[str] = None
    model_routing: str = "explicit"  # "explicit" or "auto"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list)
    effort: str = "Medium"
    max_results: Optional[int] = Field(default=None, ge=1, le=12)
    fetch_pages: bool = True
    use_llm_query_analysis: bool = False
    use_blood_browser: bool = False


class VerifyRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    effort: str = "High"
    max_results: Optional[int] = Field(default=None, ge=1, le=12)
    fetch_pages: bool = True
    use_llm_query_analysis: bool = False
    use_blood_browser: bool = False


class CitationCheckResult(BaseModel):
    valid_indices: List[int] = Field(default_factory=list)
    invalid_indices: List[int] = Field(default_factory=list)
    removed_urls: List[str] = Field(default_factory=list)
    unverified_dates: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    collapsed_citations: bool = False
    cleaned_answer: str = ""
