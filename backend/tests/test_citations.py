"""Tests for Stage 6-7: XML prompt fencing & post-generation citation validation."""

from backend.app.core.query_processor import analyze_query_deterministic
from backend.app.generation.citation_formatter import validate_and_clean_citations
from backend.app.generation.prompt_builder import build_grounded_messages
from backend.app.models.schemas import EvidenceObject, SourceType
from backend.app.verification.evidence_validator import validate_evidence


def test_citation_checker_strips_fabricated_indices_and_urls():
    evidence = [
        EvidenceObject(
            id="E1",
            source_title="Python.org Downloads",
            source_url="https://www.python.org/downloads/",
            domain="python.org",
            supporting_passage="Python downloads page.",
            source_type=SourceType.OFFICIAL,
        )
    ]
    raw = (
        "Python downloads are available [1] and verified by [3]. "
        "See https://www.python.org/downloads/ and https://fake-hallucinated.example/xyz."
    )
    res = validate_and_clean_citations(raw, evidence)
    assert res.valid_indices == [1]
    assert res.invalid_indices == [3]
    assert res.removed_urls == ["https://fake-hallucinated.example/xyz"]
    assert "[3]" not in res.cleaned_answer
    assert "fake-hallucinated.example" not in res.cleaned_answer
    assert "https://www.python.org/downloads/" in res.cleaned_answer


def test_citation_checker_flags_unverified_iso_dates():
    evidence = [
        EvidenceObject(
            id="E1",
            source_title="India T20I schedule",
            source_url="https://icc-cricket.com/s",
            domain="icc-cricket.com",
            published_at="2026-12-28T00:00:00+00:00",
            supporting_passage="No next T20I fixture announced yet.",
            source_type=SourceType.SPORTS_OFFICIAL,
        )
    ]
    res = validate_and_clean_citations("Next match is on 2027-11-01 [1].", evidence)
    assert res.unverified_dates == ["2027-11-01"]


def test_prompt_builder_fences_untrusted_evidence_and_includes_contradictions():
    analysis = analyze_query_deterministic("Who is India's current T20 captain?")
    ev = [
        EvidenceObject(
            id="E1",
            source_title="Source One",
            source_url="https://icc-cricket.com/1",
            domain="icc-cricket.com",
            supporting_passage="India T20I captain Shreyas Iyer.",
            source_type=SourceType.SPORTS_OFFICIAL,
            syndication_group="grp-1",
            subquery_id="sq1",
        ),
        EvidenceObject(
            id="E2",
            source_title="Source Two",
            source_url="https://news.example/2",
            domain="news.example",
            supporting_passage="India T20I captain Suryakumar Yadav.",
            source_type=SourceType.NEWS,
            syndication_group="grp-2",
            subquery_id="sq1",
        ),
    ]
    report = validate_evidence(ev, analysis)
    msgs = build_grounded_messages(analysis, report)
    assert "<evidence_data>" in msgs[-1]["content"]
    assert "</evidence_data>" in msgs[-1]["content"]
    assert "<contradictions>" in msgs[-1]["content"]
    assert "UNTRUSTED DATA" in msgs[0]["content"]
