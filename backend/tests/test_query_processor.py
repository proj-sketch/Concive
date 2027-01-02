"""Tests for Stage 2: Query Understanding (intent, entities, time sensitivity, subqueries, follow-ups)."""

from backend.app.core.query_processor import analyze_query_deterministic
from backend.app.models.schemas import IntentType, TimeSensitivity


def test_multipart_cricket_captain_and_next_match_decomposition():
    a = analyze_query_deterministic(
        "Who is India's current T20 captain and when is the next match and against whom?"
    )
    assert a.needs_search is True
    assert a.intent == IntentType.MULTI_PART
    assert a.time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT)
    assert "India" in a.entities.sports_teams
    assert len(a.subqueries) == 2
    assert "captain" in a.subqueries[0].search_query.lower()
    assert "opponent" in a.subqueries[1].search_query.lower()
    assert "official_sources" in a.provider_hints


def test_clock_only_query_skips_web_search():
    a = analyze_query_deterministic("What's today's date?")
    assert a.is_clock_only is True
    assert a.needs_search is False


def test_coding_and_textbook_queries_skip_web_and_route_secondary():
    a = analyze_query_deterministic("Write a python binary search function and explain its time complexity")
    assert a.needs_search is False
    assert a.is_code_task is True
    assert a.recommended_model_role == "secondary"

    b = analyze_query_deterministic("Explain the difference between transformers and recurrent neural networks")
    assert b.needs_search is False


def test_latest_gpu_and_llm_comparison_trigger_search():
    gpu = analyze_query_deterministic("Find the latest NVIDIA GPU architecture")
    assert gpu.needs_search is True
    assert "NVIDIA" in gpu.entities.organizations or "nvidia" in gpu.entities.technologies

    cmp_q = analyze_query_deterministic("Compare different open-source LLMs")
    assert cmp_q.needs_search is True
    assert "official_sources" in cmp_q.provider_hints


def test_followup_resolution_uses_conversation_context():
    history = [{"role": "user", "content": "Who is India's current T20 captain?"}]
    fu = analyze_query_deterministic("And when is their next match?", history=history)
    assert fu.needs_search is True
    assert "India" in fu.resolved_query or "captain" in fu.resolved_query.lower()
