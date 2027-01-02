"""Tests for factual reliability, claim-to-evidence mapping, citations, and model routing."""

from datetime import datetime, timedelta, timezone

from backend.app.core.config import Settings
from backend.app.core.query_processor import analyze_query_deterministic
from backend.app.generation.answer_generator import RAGPipeline
from backend.app.generation.citation_formatter import validate_and_clean_citations
from backend.app.models.schemas import EvidenceObject, SourceType, VerificationStatus
from backend.app.verification.evidence_validator import validate_evidence


def _days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()


def test_model_routing_defaults_qwen35_primary_coder_secondary(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "rag.db")
    assert settings.primary_model == "qwen3.5:2b"
    assert settings.secondary_model == "qwen2.5-coder:1.5b"

    gen = analyze_query_deterministic("Who is India's current T20 captain?")
    assert gen.recommended_model_role == "primary"

    code = analyze_query_deterministic("Write a Python function to reverse a linked list")
    assert code.recommended_model_role == "secondary"


def test_citation_checker_collapses_stacks_and_flags_unsupported_opponent():
    evidence = [
        EvidenceObject(
            id="E1",
            source_title="Skipper Shreyas seeks balance",
            source_url="https://icc-cricket.com/s",
            domain="icc-cricket.com",
            published_at=_days_ago(3),
            supporting_passage="Shreyas Iyer leads India's T20I team after the 2026 series.",
            source_type=SourceType.SPORTS_OFFICIAL,
        ),
        EvidenceObject(
            id="E2",
            source_title="India T20I break after Sri Lanka",
            source_url="https://khelnow.com/s",
            domain="khelnow.com",
            published_at=_days_ago(2),
            supporting_passage="BCCI is yet to announce India's next T20I assignment after Sri Lanka.",
            source_type=SourceType.SPECIALIST,
        ),
    ]
    raw = (
        "Shreyas Iyer is India's T20I captain [1] [2] [1] [2] [1]. "
        "The next T20I match is against Australia [2] on 2027-11-01."
    )
    res = validate_and_clean_citations(raw, evidence)
    assert res.collapsed_citations is True
    assert "[1] [2] [1] [2] [1]" not in res.cleaned_answer
    assert "2027-11-01" in res.unverified_dates
    assert any("Australia" in c for c in res.unsupported_claims)


def test_unconfirmed_schedule_downgraded_and_flagged_tentative():
    analysis = analyze_query_deterministic(
        "Who is India's current T20 captain and when is the next match and against whom?"
    )
    ev = [
        EvidenceObject(
            id="E1",
            source_title="India T20I captain Shreyas Iyer",
            source_url="https://icc-cricket.com/cap",
            domain="icc-cricket.com",
            published_at=_days_ago(2),
            supporting_passage="India T20I captain Shreyas Iyer prepares for 2027.",
            source_type=SourceType.SPORTS_OFFICIAL,
            syndication_group="g1",
            subquery_id="sq1",
        ),
        EvidenceObject(
            id="E2",
            source_title="When will India next play T20I?",
            source_url="https://khelnow.com/next",
            domain="khelnow.com",
            published_at=_days_ago(2),
            supporting_passage="BCCI is yet to announce India's next T20I fixture; West Indies tour is likely tentative.",
            source_type=SourceType.SPECIALIST,
            syndication_group="g2",
            subquery_id="sq2",
        ),
        EvidenceObject(
            id="E3",
            source_title="India T20I schedule outlook",
            source_url="https://mykhel.com/next",
            domain="mykhel.com",
            published_at=_days_ago(3),
            supporting_passage="No officially announced India T20I match schedule is confirmed after Sri Lanka.",
            source_type=SourceType.SPECIALIST,
            syndication_group="g3",
            subquery_id="sq2",
        ),
    ]
    report = validate_evidence(ev, analysis)
    sq2_claim = next(c for c in report.claims if c.subquery_id == "sq2")
    assert sq2_claim.confirmation_status == "unconfirmed_or_tentative"
    assert sq2_claim.status == VerificationStatus.PARTIALLY_VERIFIED
    assert "Do not infer".lower() in sq2_claim.reason.lower()
