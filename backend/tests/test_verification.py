"""Tests for Stage 5: Verification engine — authority, recency, contradictions, abstention."""

from datetime import datetime, timedelta, timezone

from backend.app.core.query_processor import analyze_query_deterministic
from backend.app.models.schemas import (
    ConfidenceLevel,
    EvidenceObject,
    SourceType,
    VerificationStatus,
)
from backend.app.verification.evidence_validator import validate_evidence


def _recent_iso(days_ago: int = 3) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).replace(microsecond=0).isoformat()


def test_empty_evidence_triggers_abstention():
    analysis = analyze_query_deterministic("Who is the current CEO of FictionalNonexistentCorp?")
    report = validate_evidence([], analysis)
    assert report.overall_status == VerificationStatus.UNVERIFIED
    assert report.confidence == ConfidenceLevel.INSUFFICIENT
    assert report.abstention_recommended is True


def test_stale_evidence_marked_outdated_and_abstains_for_current_query():
    analysis = analyze_query_deterministic("Who is India's current T20 captain?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="India T20 captain announcement",
            source_url="https://example.com/old",
            domain="example.com",
            published_at=_recent_iso(700),
            supporting_passage="India T20 captain MS Dhoni leads the squad.",
            source_type=SourceType.NEWS,
            syndication_group="grp-1",
            subquery_id="sq1",
        )
    ]
    report = validate_evidence(ev, analysis)
    assert report.overall_status == VerificationStatus.OUTDATED
    assert report.abstention_recommended is True


def test_conflicting_names_preserved_not_hidden():
    analysis = analyze_query_deterministic("Who is India's current T20 captain?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="India T20 captain Shreyas Iyer",
            source_url="https://icc-cricket.com/a",
            domain="icc-cricket.com",
            published_at=_recent_iso(2),
            supporting_passage="India T20I captain Shreyas Iyer leads India against Sri Lanka.",
            source_type=SourceType.SPORTS_OFFICIAL,
            syndication_group="grp-1",
            subquery_id="sq1",
        ),
        EvidenceObject(
            id="E2",
            source_title="India T20 captain Suryakumar Yadav",
            source_url="https://news.example/b",
            domain="news.example",
            published_at=_recent_iso(5),
            supporting_passage="India T20I captain Suryakumar Yadav will lead the squad.",
            source_type=SourceType.NEWS,
            syndication_group="grp-2",
            subquery_id="sq1",
        ),
    ]
    report = validate_evidence(ev, analysis)
    assert report.overall_status == VerificationStatus.CONFLICTING
    assert any(c.dimension == "name" for c in report.contradictions)


def test_independent_corroboration_counts_syndication_groups_only_once():
    analysis = analyze_query_deterministic("What is the latest stable Python release?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="Python latest stable release 3.14.2",
            source_url="https://outlet1.example/py",
            domain="outlet1.example",
            published_at=_recent_iso(4),
            supporting_passage="Python 3.14.2 is the latest stable Python release.",
            source_type=SourceType.NEWS,
            syndication_group="grp-same",
            subquery_id="sq1",
        ),
        EvidenceObject(
            id="E2",
            source_title="Python latest stable release 3.14.2 copy",
            source_url="https://outlet2.example/py",
            domain="outlet2.example",
            published_at=_recent_iso(4),
            supporting_passage="Python 3.14.2 is the latest stable Python release.",
            source_type=SourceType.NEWS,
            syndication_group="grp-same",
            subquery_id="sq1",
        ),
    ]
    report = validate_evidence(ev, analysis)
    assert report.independent_groups == 1
    assert report.overall_status == VerificationStatus.PARTIALLY_VERIFIED
    assert report.confidence != ConfidenceLevel.HIGH


def test_nonexistent_entity_abstains_even_with_unrelated_hits():
    analysis = analyze_query_deterministic("Who is the current CEO of ZxqNonexistentCorp9912345?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="Current CEO appointments in pharma",
            source_url="https://example.com/pharma",
            domain="example.com",
            supporting_passage="A pharma executive became the current CEO of AnotherCorp.",
            source_type=SourceType.NEWS,
            syndication_group="grp-1",
            subquery_id="sq1",
        )
    ]
    report = validate_evidence(ev, analysis)
    assert report.overall_status == VerificationStatus.UNVERIFIED
    assert report.confidence == ConfidenceLevel.INSUFFICIENT
    assert report.abstention_recommended is True


def test_fresh_source_outranks_stale_source_after_validation():
    analysis = analyze_query_deterministic("Who is India's current T20 captain?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="India T20I captain old article",
            source_url="https://news1.example/old",
            domain="news1.example",
            published_at=_recent_iso(400),
            supporting_passage="India T20I captain Suryakumar Yadav leads India.",
            source_type=SourceType.NEWS,
            syndication_group="grp-1",
            subquery_id="sq1",
        ),
        EvidenceObject(
            id="E2",
            source_title="India T20I captain latest article",
            source_url="https://news2.example/new",
            domain="news2.example",
            published_at=_recent_iso(2),
            supporting_passage="India T20I captain Shreyas Iyer leads India.",
            source_type=SourceType.NEWS,
            syndication_group="grp-2",
            subquery_id="sq1",
        ),
    ]
    report = validate_evidence(ev, analysis)
    assert report.evidence[0].source_url == "https://news2.example/new"
    assert report.evidence[0].id == "E1"
