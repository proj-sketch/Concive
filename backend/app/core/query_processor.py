"""Stage 2: Query understanding — intent, entities, time sensitivity, and subquery decomposition."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from backend.app.core.ollama_client import ResourceAwareOllamaClient
from backend.app.models.schemas import (
    ExtractedEntities,
    IntentType,
    QueryAnalysis,
    SubQuery,
    TimeSensitivity,
)

_GREETING_RE = re.compile(
    r"^(?:hi|hey|hello|yo|thanks|thank you|ok|okay|bye|good morning|good evening|good night)[!.?\s]*$",
    re.I,
)
_CLOCK_ONLY_RE = re.compile(
    r"^(?:hey\s+|hi\s+|please\s+|can you\s+|could you\s+|tell me\s+|what(?:'s| is)\s+the\s+|what(?:'s| is)\s+)*"
    r"(?:today(?:'s)?\s+date|current\s+(?:date|time|day)|date\s+today|day\s+(?:is\s+it\s+)?today|time\s+(?:is\s+it\s+)?(?:now|today)?)"
    r"[?.!\s]*$",
    re.I,
)
_CODE_TASK_RE = re.compile(
    r"\b(?:write|implement|code|refactor|debug|fix|optimize|unit\s+test|pytest|regex|sql\s+query|"
    r"dockerfile|script|function|class|algorithm|traceback|exception|compile\s+error|syntax\s+error|"
    r"stack\s+trace|binary\s+search|quicksort|mergesort|linked\s+list|hash\s*map|leetcode)\b",
    re.I,
)
_PURE_LOCAL_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+)?"
    r"(?:write|implement|code|refactor|debug|fix|optimize|convert|translate|rewrite|paraphrase|"
    r"summarize|proofread|solve|calculate|derive|prove|evaluate|simplify|factor|"
    r"explain\s+(?:the\s+difference\s+between|how)\s+(?:a|an|the)?\s*"
    r"(?:binary search|quicksort|mergesort|recursion|hash ?map|linked list|stack|queue|bfs|dfs|"
    r"transformers?\s+and\s+recurrent|rnn|cnn|tcp|http|dns|oauth|rest|sql|closures?|promises?|async))\b",
    re.I,
)
_EXPLICIT_WEB_RE = re.compile(
    r"\b(?:search\s+(?:the\s+web|online|on\s+(?:the\s+)?(?:web|internet|google)|for|about)|"
    r"look\s+up|find\s+the\s+latest|verify\s+online|check\s+online|web\s+search|find\s+sources|"
    r"browse\s+(?:the\s+web|online)|cite\s+sources)\b|https?://",
    re.I,
)
_LIVE_RE = re.compile(
    r"\b(?:live\s+score|right\s+now|tonight|currently\s+playing|breaking\s+news|stock\s+price|"
    r"share\s+price|current\s+price|bitcoin\s+price|weather\s+(?:in|today|now)|score\s+of|"
    r"next\s+(?:match|game|fixture|t20i?|odi|test))\b",
    re.I,
)
_CURRENT_RE = re.compile(
    r"\b(?:current|currently|latest|today|yesterday|tomorrow|this\s+(?:week|month|year|season)|"
    r"captain|vice[- ]captain|skipper|head\s+coach|coach|ceo|cfo|cto|president|prime\s+minister|"
    r"chief\s+minister|governor|chairman|chairperson|mayor|senator|ambassador|minister|"
    r"richest|official|officially\s+confirmed|announced|stable\s+release|latest\s+version|"
    r"latest\s+(?:stable|release|gpu|architecture|model|developments?|news)|schedule|fixtures?|"
    r"upcoming|coming\s+out|release\s+date|who\s+won|won\s+the|points\s+table|standings|"
    r"top\s+of\s+the\s+table|when\s+does\b.{1,40}\bstart|next\s+(?:iphone|world\s+cup|olympics?|ipl|series|tour|election|release))\b",
    re.I,
)
_RECENT_RE = re.compile(
    r"\b(?:recent|recently|developments?|updates?|roadmap|benchmark|sota|new\s+(?:gpt|claude|gemini|qwen|llama|model|gpu|version)|"
    r"202[5-9]|203[0-5]|diwali|holi|holika|eid|ramadan|christmas|navratri|dussehra|icc|t20|ipl|world\s+cup)\b",
    re.I,
)
_NEWS_RE = re.compile(r"\b(?:news|developments?|headline|breaking|announcement|announced|latest\s+updates?)\b", re.I)
_RESEARCH_RE = re.compile(
    r"\b(?:paper|arxiv|study|research|benchmark|architecture|hrm|hierarchical\s+reasoning|"
    r"loop-llm|looped\s+transformer|literature|dataset|pretrained|open-source\s+llms?)\b",
    re.I,
)
_COMPARE_RE = re.compile(r"\b(?:compare|comparison|vs\.?|versus|difference\s+between|better\s+than|pros\s+and\s+cons)\b", re.I)
_RECOMMEND_RE = re.compile(r"\b(?:recommend|best\s+\w+\s+for|should\s+i\s+(?:use|buy|pick|choose)|which\s+should\s+i)\b", re.I)
_TECH_RE = re.compile(
    r"\b(?:python|rust|javascript|typescript|gpu|nvidia|cuda|amd|intel|cpu|llm|llms|transformer|"
    r"rnn|neural|model|api|fastapi|ollama|pytorch|hugging\s*face|github|architecture|release|version|"
    r"open-source|framework|library|docker|kubernetes|linux|windows)\b",
    re.I,
)
_SPORTS_RE = re.compile(
    r"\b(?:cricket|t20i?|odi|test\s+match|icc|bcci|ipl|world\s+cup|captain|skipper|coach|fixture|fixtures|"
    r"match|series|tour|opponent|stadium|football|fifa|nba|f1|tennis|olympics?|tournament)\b",
    re.I,
)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|can you|could you|would you|tell me|give me|find out|find|"
    r"search for|look up|i want to know|do you know)\s+)+",
    re.I,
)
_SPLIT_CLAUSE_RE = re.compile(
    r"[?;]+|\s+\balso\b\s+|\s+\band\b\s+(?=(?:when|where|who|what|which|how|why|is|are|was|were|will|does|do|did|against|with|whom)\b)",
    re.I,
)
_STOP_WORDS = {
    "a", "an", "the", "of", "for", "to", "in", "on", "at", "by", "from", "with", "about", "against",
    "is", "are", "was", "were", "be", "been", "being", "am", "will", "would", "shall", "should",
    "can", "could", "may", "might", "do", "does", "did", "have", "has", "had",
    "who", "what", "when", "where", "which", "whom", "whose", "why", "how",
    "me", "my", "you", "your", "us", "our", "we", "they", "them", "their", "it", "its",
    "this", "that", "these", "those", "there", "here", "and", "or", "but", "if", "then",
    "please", "tell", "give", "know", "very", "just", "really", "will", "team",
}

_KNOWN_COUNTRIES = {
    "india", "indian", "australia", "england", "pakistan", "sri lanka", "south africa",
    "new zealand", "west indies", "bangladesh", "afghanistan", "zimbabwe", "usa",
    "united states", "uk", "united kingdom", "france", "germany", "japan", "china",
}
_KNOWN_ORGS = {
    "bcci", "icc", "fifa", "nba", "nvidia", "openai", "anthropic", "google", "meta",
    "microsoft", "apple", "amd", "intel", "huggingface", "hugging face", "github",
    "arxiv", "python software foundation", "rbi", "who", "un", "nasa", "isro",
}
_KNOWN_TECH = {
    "python", "gpu", "nvidia", "cuda", "transformer", "transformers", "rnn", "recurrent neural network",
    "llm", "llms", "open-source llm", "open-source llms", "ollama", "fastapi", "pytorch",
    "sqlite", "pydantic", "qwen", "llama", "mistral", "gemma", "deepseek", "artificial intelligence", "ai",
}
_KNOWN_PRODUCTS = {
    "iphone", "android", "blackwell", "rubin", "hopper", "ada lovelace", "rtx", "h100", "h200", "b200",
    "gpt", "claude", "gemini", "windows 11",
}
_DATE_RE = re.compile(
    r"\b(?:20\d{2}|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:,?\s+20\d{2})?|"
    r"today|yesterday|tomorrow|tonight|this\s+(?:week|month|year))\b",
    re.I,
)
_PRONOUN_FOLLOWUP_RE = re.compile(r"\b(?:they|their|them|he|him|his|she|her|it|its|that\s+team|that\s+model|same\s+company)\b", re.I)


class _LLMQueryPlan(BaseModel):
    """Strict schema validated when optional Ollama query understanding runs."""
    intent: Optional[IntentType] = None
    time_sensitivity: Optional[TimeSensitivity] = None
    needs_search: Optional[bool] = None
    subqueries: List[str] = Field(default_factory=list)
    entities: List[str] = Field(default_factory=list)


def _collapse_repeats(text: str) -> str:
    tokens = text.split()
    out: List[str] = []
    for tok in tokens:
        if out and out[-1].lower() == tok.lower() and not re.match(r"^\d+$", tok):
            continue
        out.append(tok)
    return " ".join(out)


def _extract_keywords(text: str, max_terms: int = 8) -> List[str]:
    cleaned = re.sub(r"[^A-Za-z0-9.+\-' ]+", " ", text or "")
    words = [w.strip(".,?!;:'\"") for w in cleaned.split()]
    out: List[str] = []
    seen = set()
    for w in words:
        wl = w.lower()
        if not wl or wl in _STOP_WORDS or len(wl) < 2:
            continue
        if wl == "will" or wl in seen:
            continue
        seen.add(wl)
        out.append(w)
        if len(out) >= max_terms:
            break
    return out


def _resolve_followup(query: str, history: Optional[List[Dict[str, str]]]) -> str:
    if not history:
        return query
    clean = query.strip()
    is_short = len(clean.split()) <= 8
    has_pronoun = bool(_PRONOUN_FOLLOWUP_RE.search(clean))
    if not (is_short or has_pronoun):
        return clean
    prev_user = ""
    for msg in reversed(history):
        if msg.get("role") == "user" and (msg.get("content") or "").strip():
            prev = (msg.get("content") or "").strip()
            if prev.lower() != clean.lower():
                prev_user = prev
                break
    if not prev_user:
        return clean
    if is_short and re.match(r"^(?:and|what about|how about|also|when|where|against whom|who is)\b", clean, re.I):
        return f"{prev_user} — {clean}"
    if has_pronoun:
        anchor = " ".join(_extract_keywords(prev_user, max_terms=5))
        if anchor:
            return f"{clean} (context: {anchor})"
    return clean


def _extract_entities(text: str) -> ExtractedEntities:
    low = (text or "").lower()
    countries = sorted({c.title() for c in _KNOWN_COUNTRIES if re.search(rf"\b{re.escape(c)}\b", low)})
    orgs = sorted({o.upper() if len(o) <= 4 else o.title() for o in _KNOWN_ORGS if re.search(rf"\b{re.escape(o)}\b", low)})
    tech = sorted({t for t in _KNOWN_TECH if re.search(rf"\b{re.escape(t)}\b", low)})
    products = sorted({p.title() for p in _KNOWN_PRODUCTS if re.search(rf"\b{re.escape(p)}\b", low)})
    dates = sorted({m.group(0) for m in _DATE_RE.finditer(text or "")})

    sports_teams: List[str] = []
    if _SPORTS_RE.search(text or ""):
        for c in countries:
            norm = "India" if c == "Indian" else c
            if norm not in sports_teams:
                sports_teams.append(norm)

    # Capitalized multi-word phrases outside sentence start as candidate people/orgs/locations
    people: List[str] = []
    locations: List[str] = []
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text or ""):
        phrase = m.group(1)
        pl = phrase.lower()
        if pl in _KNOWN_ORGS or pl in _KNOWN_COUNTRIES or pl in _KNOWN_PRODUCTS or pl in _KNOWN_TECH:
            continue
        if phrase not in people:
            people.append(phrase)

    return ExtractedEntities(
        people=people[:6],
        organizations=orgs[:6],
        countries=["India" if c == "Indian" else c for c in countries][:6],
        products=products[:6],
        technologies=tech[:8],
        sports_teams=sports_teams[:6],
        dates=dates[:6],
        locations=locations[:6],
    )


def _decompose_subqueries(
    resolved_query: str,
    entities: ExtractedEntities,
    time_sensitivity: TimeSensitivity,
    max_subqueries: int = 4,
) -> List[SubQuery]:
    raw = _collapse_repeats(_FILLER_PREFIX_RE.sub("", resolved_query).strip())
    raw = re.sub(r"\(context:\s*([^)]+)\)", r"\1", raw, flags=re.I)
    low = raw.lower()
    is_ts = time_sensitivity in (TimeSensitivity.RECENT, TimeSensitivity.CURRENT, TimeSensitivity.LIVE)
    subs: List[SubQuery] = []

    # Specialized clean decomposition for compound sports captain + next fixture questions (zero hardcoded facts!)
    if _SPORTS_RE.search(low) and ("captain" in low or "skipper" in low) and any(
        w in low for w in ("next", "fixture", "schedule", "match", "whom", "opponent")
    ):
        team = entities.sports_teams[0] if entities.sports_teams else "team"
        fmt = "T20I" if re.search(r"\bt20i?\b", low) else ("ODI" if re.search(r"\bodi\b", low) else ("Test" if "test" in low else "cricket"))
        subs.append(
            SubQuery(
                id="sq1",
                question=f"Who is {team}'s current {fmt} captain?",
                search_query=f"current {team} {fmt} cricket captain",
                category="sports_official",
                required_fact=f"{team} current {fmt} captain",
                time_sensitive=True,
            )
        )
        subs.append(
            SubQuery(
                id="sq2",
                question=f"When is {team}'s next officially scheduled {fmt} match and against whom?",
                search_query=f"next {team} {fmt} match schedule opponent official",
                category="sports_official",
                required_fact=f"next {team} {fmt} fixture date, opponent, and confirmation status",
                time_sensitive=True,
            )
        )
        return subs[:max_subqueries]

    clauses = [c.strip(" .?") for c in _SPLIT_CLAUSE_RE.split(raw) if c.strip(" .?")]
    anchor: List[str] = []
    seen_q = set()
    for idx, clause in enumerate(clauses, start=1):
        # Skip bare "against whom" fragment if already captured in previous clause
        if re.match(r"^(?:against|with)\s+whom$", clause, re.I) and subs:
            subs[-1].question = f"{subs[-1].question.rstrip('?')} and against whom?"
            if "opponent" not in subs[-1].search_query.lower():
                subs[-1].search_query = f"{subs[-1].search_query} opponent".strip()
            continue

        kws = _extract_keywords(clause, max_terms=8)
        if not kws:
            continue
        if not anchor:
            generic = {"next", "latest", "match", "date", "time", "venue", "schedule", "opponent", "captain"}
            anchor = [w for w in kws if w.lower() not in generic][:4] or kws[:3]
        elif len(kws) <= 4 and not any(a.lower() in [k.lower() for k in kws] for a in anchor[:2]):
            has_year = any(re.match(r"^(?:19|20)\d{2}$", k) for k in kws)
            inherited = [a for a in anchor[:3] if not (has_year and re.match(r"^(?:19|20)\d{2}$", a))]
            kws = inherited + [k for k in kws if k.lower() not in {x.lower() for x in inherited}]

        sq_str = " ".join(kws[:8]).strip()
        if not sq_str or sq_str.lower() in seen_q:
            continue
        seen_q.add(sq_str.lower())
        cat = "general"
        if _SPORTS_RE.search(clause):
            cat = "sports_official"
        elif _RESEARCH_RE.search(clause):
            cat = "academic"
        elif _TECH_RE.search(clause):
            cat = "technical"
        elif _NEWS_RE.search(clause):
            cat = "news"
        subs.append(
            SubQuery(
                id=f"sq{len(subs) + 1}",
                question=clause if clause.endswith("?") else f"{clause}?",
                search_query=sq_str,
                category=cat,
                required_fact=clause,
                time_sensitive=is_ts or bool(_CURRENT_RE.search(clause) or _LIVE_RE.search(clause)),
            )
        )
        if len(subs) >= max_subqueries:
            break

    if not subs:
        fallback = " ".join(_extract_keywords(raw, max_terms=8)) or raw[:120]
        subs.append(
            SubQuery(
                id="sq1",
                question=resolved_query,
                search_query=fallback,
                category="general",
                required_fact=resolved_query,
                time_sensitive=is_ts,
            )
        )
    return subs


def _choose_provider_hints(
    intent: IntentType,
    time_sensitivity: TimeSensitivity,
    low_query: str,
    is_sports: bool,
    is_tech: bool,
    is_research: bool,
) -> List[str]:
    hints: List[str] = []
    if is_sports:
        hints.extend(["official_sources", "duckduckgo", "wikipedia"])
    elif is_tech and "architecture" in low_query:
        hints.extend(["duckduckgo", "wikipedia", "wikidata", "official_sources"])
    elif is_research:
        hints.extend(["official_sources", "wikipedia", "wikidata", "duckduckgo"])
    elif is_tech:
        hints.extend(["official_sources", "duckduckgo", "wikipedia", "wikidata"])
    elif time_sensitivity in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT, TimeSensitivity.RECENT):
        hints.extend(["duckduckgo", "official_sources", "wikipedia", "wikidata"])
    else:
        hints.extend(["wikipedia", "wikidata", "duckduckgo", "official_sources"])
    if intent == IntentType.NEWS and "official_sources" not in hints:
        hints.insert(0, "official_sources")
    # Preserve order while deduplicating
    return list(dict.fromkeys(hints))


def analyze_query_deterministic(
    query: str,
    history: Optional[List[Dict[str, str]]] = None,
    max_subqueries: int = 4,
) -> QueryAnalysis:
    clean = re.sub(r"\s+", " ", (query or "").strip())
    if not clean or len(clean) < 3 or _GREETING_RE.match(clean):
        return QueryAnalysis(
            original_query=query,
            resolved_query=clean,
            intent=IntentType.LOCAL_TASK,
            time_sensitivity=TimeSensitivity.STATIC,
            needs_search=False,
            recommended_model_role="primary",
            reason="greeting",
            analyzer_used="deterministic",
        )
    if _CLOCK_ONLY_RE.match(clean):
        return QueryAnalysis(
            original_query=query,
            resolved_query=clean,
            intent=IntentType.LOCAL_TASK,
            time_sensitivity=TimeSensitivity.LIVE,
            needs_search=False,
            is_clock_only=True,
            recommended_model_role="primary",
            reason="clock_only",
            analyzer_used="deterministic",
        )

    resolved = _resolve_followup(clean, history)
    low = resolved.lower()
    entities = _extract_entities(resolved)

    explicit_web = bool(_EXPLICIT_WEB_RE.search(low))
    is_sports = bool(_SPORTS_RE.search(low))
    is_research = bool(_RESEARCH_RE.search(low))
    is_tech = bool(_TECH_RE.search(low))
    is_code = bool(_CODE_TASK_RE.search(low)) and not explicit_web and not is_sports
    is_compare = bool(_COMPARE_RE.search(low))
    is_news = bool(_NEWS_RE.search(low))
    is_recommend = bool(_RECOMMEND_RE.search(low))
    pure_local = bool(_PURE_LOCAL_RE.match(low)) and not explicit_web and not _CURRENT_RE.search(low) and not _LIVE_RE.search(low)

    if _LIVE_RE.search(low):
        time_sens = TimeSensitivity.LIVE
    elif _CURRENT_RE.search(low) and not (is_tech and "architecture" in low):
        time_sens = TimeSensitivity.CURRENT
    elif _RECENT_RE.search(low) or is_news or (is_tech and "architecture" in low and "latest" in low):
        time_sens = TimeSensitivity.RECENT
    else:
        time_sens = TimeSensitivity.STATIC

    secondary: List[IntentType] = []
    if is_code and not is_news and time_sens == TimeSensitivity.STATIC:
        intent = IntentType.CODING
    elif is_news:
        intent = IntentType.NEWS
    elif time_sens == TimeSensitivity.LIVE:
        intent = IntentType.REALTIME_INFO
    elif time_sens == TimeSensitivity.CURRENT:
        intent = IntentType.CURRENT_INFO
    elif is_research:
        intent = IntentType.RESEARCH
    elif is_compare:
        intent = IntentType.COMPARISON
    elif is_recommend:
        intent = IntentType.RECOMMENDATION
    elif is_tech:
        intent = IntentType.TECHNICAL
    else:
        intent = IntentType.GENERAL_KNOWLEDGE

    subqueries = _decompose_subqueries(resolved, entities, time_sens, max_subqueries=max_subqueries)
    if len(subqueries) > 1:
        secondary.append(intent)
        intent = IntentType.MULTI_PART

    needs_search = False
    reason = "not_needed"
    if pure_local:
        needs_search = False
        reason = "local_task"
    elif explicit_web:
        needs_search = True
        reason = "explicit_web"
    elif time_sens in (TimeSensitivity.LIVE, TimeSensitivity.CURRENT, TimeSensitivity.RECENT):
        needs_search = True
        reason = f"time_sensitive:{time_sens.value}"
    elif is_research or is_news:
        needs_search = True
        reason = "research_or_news"
    elif is_compare and (is_tech or entities.products or entities.technologies):
        needs_search = True
        reason = "tech_comparison"
    elif is_tech and any(w in low for w in ("latest", "architecture", "release", "version", "open-source")):
        needs_search = True
        reason = "tech_freshness"
    elif re.match(r"^(?:who|when|where)\b", low) and not is_code:
        needs_search = True
        reason = "factual_lookup"

    provider_hints = _choose_provider_hints(intent, time_sens, low, is_sports, is_tech, is_research)
    # Qwen 3.5 2B (primary) handles general reasoning, query understanding, conversational & synthesis;
    # Qwen 2.5 Coder 1.5B (secondary) handles coding and programming tasks only.
    recommended_role = "secondary" if (is_code and intent in (IntentType.CODING, IntentType.TECHNICAL, IntentType.LOCAL_TASK)) else "primary"

    return QueryAnalysis(
        original_query=query,
        resolved_query=resolved,
        intent=intent,
        secondary_intents=[s for s in secondary if s != intent],
        entities=entities,
        time_sensitivity=time_sens,
        needs_search=needs_search,
        is_code_task=is_code,
        is_clock_only=False,
        recommended_model_role=recommended_role,
        subqueries=subqueries if needs_search else [],
        provider_hints=provider_hints if needs_search else [],
        reason=reason,
        analyzer_used="deterministic",
    )


async def analyze_query_with_llm(
    query: str,
    ollama: Optional[ResourceAwareOllamaClient],
    model: str,
    history: Optional[List[Dict[str, str]]] = None,
    max_subqueries: int = 4,
    enable_llm: bool = True,
) -> QueryAnalysis:
    """Run deterministic analysis first, optionally refining subqueries via schema-validated local Qwen."""
    base = analyze_query_deterministic(query, history=history, max_subqueries=max_subqueries)
    if not enable_llm or ollama is None or base.is_clock_only or base.reason in ("greeting", "local_task"):
        return base
    # Skip an extra LLM round-trip for straightforward single-clause queries to protect CPU latency.
    if len(base.original_query.split()) < 10 and base.intent != IntentType.MULTI_PART:
        return base

    sys_prompt = (
        "Analyze the user's question into a search plan WITHOUT answering it or inventing facts. "
        "Return ONLY JSON matching: "
        '{"intent":"general_knowledge|current_info|realtime_info|news|research|comparison|technical|coding|recommendation|multi_part|local_task",'
        '"time_sensitivity":"static|recent|current|live","needs_search":true,'
        f'"subqueries":["up to {max_subqueries} short keyword queries"],"entities":["key names"]}}'
    )
    try:
        raw = await ollama.chat_once(
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": base.resolved_query[:800]},
            ],
            options={"temperature": 0.0, "num_predict": 180, "num_ctx": 1536},
            think=False,
            timeout=18.0,
        )
        m = re.search(r"\{[\s\S]*\}", raw or "")
        if not m:
            return base
        parsed = _LLMQueryPlan.model_validate(json.loads(m.group(0)))
    except Exception:
        return base

    # Merge safely: never let LLM disable search on explicit/live/current deterministic matches.
    if parsed.intent and base.intent != IntentType.MULTI_PART:
        base.intent = parsed.intent
    if parsed.time_sensitivity:
        rank = {"static": 0, "recent": 1, "current": 2, "live": 3}
        if rank[parsed.time_sensitivity.value] >= rank[base.time_sensitivity.value]:
            base.time_sensitivity = parsed.time_sensitivity
    if parsed.needs_search is True and not base.needs_search:
        base.needs_search = True
        base.reason = "llm_query_plan"
    if parsed.subqueries and base.needs_search:
        clean_sqs = [
            re.sub(r"\s+", " ", q).strip()[:120]
            for q in parsed.subqueries
            if isinstance(q, str) and len(q.strip()) >= 3
        ][:max_subqueries]
        if clean_sqs and not (len(base.subqueries) >= 2 and base.subqueries[0].category == "sports_official"):
            base.subqueries = [
                SubQuery(
                    id=f"sq{i}",
                    question=sq,
                    search_query=sq,
                    category=base.subqueries[0].category if base.subqueries else "general",
                    required_fact=sq,
                    time_sensitive=base.time_sensitivity != TimeSensitivity.STATIC,
                )
                for i, sq in enumerate(clean_sqs, start=1)
            ]
    base.analyzer_used = "deterministic+ollama"
    return base
