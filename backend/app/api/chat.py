"""Chat, title, conversation persistence, and NDJSON streaming endpoints."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend.app.core.config import EFFORT_BUDGETS, PROJECT_ROOT
from backend.app.generation.citation_formatter import (
    format_verification_footer,
    validate_and_clean_citations,
)
from backend.app.generation.prompt_builder import (
    build_abstention_message,
    build_grounded_messages,
    build_local_only_messages,
)
from backend.app.models.schemas import ChatRequest, TimeSensitivity, utc_now_iso

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import app as legacy  # noqa: E402  (preserves optional Groq, TinyASR & helper compatibility)

router = APIRouter(prefix="/api", tags=["chat"])


def _ndjson_line(obj: Dict[str, Any]) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def _extract_system_and_history(messages: List[Dict[str, str]]) -> tuple[str, List[Dict[str, str]]]:
    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    non_sys = [m for m in messages if m.get("role") in ("user", "assistant")]
    return "\n".join(sys_parts).strip(), non_sys


def _resolve_ollama_think(model: str, effort: str, think: Optional[bool], meta: Dict[str, Any]) -> tuple[Any, str]:
    return legacy._resolve_ollama_think_value(model, effort, think, meta)


async def _stream_optional_groq(
    body: ChatRequest,
    model: str,
    validated_messages: List[Dict[str, str]],
) -> AsyncIterator[bytes]:
    api_key = legacy.get_groq_api_key()
    if not api_key:
        yield _ndjson_line({"error": "Groq API key is not configured.", "done": True})
        return
    req_dict = {
        "model": model,
        "messages": validated_messages,
        "mode": body.mode,
        "effort": body.effort,
        "speed_mode": body.speed_mode,
        "think": body.think,
    }
    groq_body = legacy.build_groq_request(req_dict)
    started_ns = time.monotonic_ns()
    total_out = 0
    finish_reason = None
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            async with client.stream(
                "POST",
                f"{legacy.GROQ_API_BASE}/chat/completions",
                json=groq_body,
                headers={"Authorization": f"Bearer {api_key}", "User-Agent": legacy.SEARCH_USER_AGENT},
            ) as resp:
                if resp.status_code != 200:
                    err_txt = (await resp.aread()).decode("utf-8", errors="replace")
                    yield _ndjson_line({"error": legacy._format_groq_http_error(resp.status_code, err_txt), "done": True})
                    return
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    for ch in obj.get("choices") or []:
                        if ch.get("finish_reason"):
                            finish_reason = ch["finish_reason"]
                    t_chunk, r_chunk, out_tok = legacy.parse_groq_sse_event(obj)
                    if out_tok > total_out:
                        total_out = out_tok
                    if t_chunk or r_chunk:
                        msg_obj: Dict[str, Any] = {}
                        if t_chunk:
                            msg_obj["content"] = t_chunk
                        if r_chunk:
                            msg_obj["thinking"] = r_chunk
                        yield _ndjson_line({"message": msg_obj, "done": False})
        elapsed_ns = max(1, time.monotonic_ns() - started_ns)
        pkt: Dict[str, Any] = {"done": True, "eval_count": total_out, "eval_duration": elapsed_ns}
        if finish_reason:
            pkt["done_reason"] = finish_reason
        yield _ndjson_line(pkt)
    except Exception as exc:
        yield _ndjson_line({"error": f"Could not reach Groq API. Details: {exc}", "done": True})


@router.post("/chat")
async def api_chat(body: ChatRequest, request: Request) -> StreamingResponse:
    pipeline = request.app.state.pipeline
    settings = request.app.state.settings

    if body.effort not in EFFORT_BUDGETS:
        raise HTTPException(status_code=400, detail=f"Invalid effort: {body.effort}")
    if body.web_mode not in ("auto", "on", "off"):
        raise HTTPException(status_code=400, detail="web_mode must be 'auto', 'on', or 'off'")
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty")

    raw_messages = [m.model_dump() for m in body.messages]
    sys_override, history = _extract_system_and_history(raw_messages)
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    if not last_user.strip():
        raise HTTPException(status_code=400, detail="Last message must include user content")

    async def event_stream() -> AsyncIterator[bytes]:
        t0 = time.monotonic()
        budget = EFFORT_BUDGETS[body.effort]
        use_optional_groq = bool(body.model and legacy.is_groq_model(body.model))

        # Stage 2: Query Understanding
        yield _ndjson_line({"status": "Analyzing query…", "effort": body.effort})
        analysis, report = await pipeline.analyze_and_verify(
            query=last_user,
            history=history,
            effort=body.effort,
            web_mode=body.web_mode,
            fetch_pages=True,
            use_llm_query_analysis=bool(body.use_llm_query_analysis and not use_optional_groq and body.web_mode != "off"),
            use_blood_browser=body.use_blood_browser,
            conversation_id=body.conversation_id,
        )

        # Model selection (primary/secondary role routing when auto or omitted; explicit otherwise)
        selected_model, selected_role = pipeline.choose_model(
            analysis,
            explicit_model=body.model,
            routing=body.model_routing,
        )

        yield _ndjson_line({"query_analysis": analysis.model_dump()})

        # Handle clock-only queries locally without searching the web
        if analysis.is_clock_only:
            now_txt = datetime.now().strftime("%A, %B %d, %Y at %I:%M %p")
            msg_ctx = [{"role": "system", "content": f"Current local system date and time: {now_txt}. Answer directly."}] + history
            search_decision = "Skipped (clock_only)"
            provider_used = "local_clock"
        elif analysis.needs_search:
            yield _ndjson_line(
                {
                    "status": (
                        f"Verified {report.sources_count} source(s) · "
                        f"{report.overall_status.value.replace('_', ' ').title()} "
                        f"({report.confidence.value})"
                    )
                }
            )
            ui_sources = pipeline.evidence_to_ui_sources(report)
            if ui_sources:
                yield _ndjson_line({"sources": ui_sources})
            yield _ndjson_line({"verification": report.model_dump()})
            search_decision = f"{report.overall_status.value} ({report.confidence.value})"
            provider_used = ",".join(sorted({e.provider for e in report.evidence if e.provider})) or "none"
            if report.abstention_recommended:
                abst = build_abstention_message(report, analysis)
                yield _ndjson_line(
                    {
                        "meta": {
                            "effort": body.effort,
                            "web_mode": body.web_mode,
                            "search_decision": search_decision,
                            "search_provider": provider_used,
                            "router": analysis.analyzer_used,
                            "reasoning_effort": "off",
                            "model_role": selected_role,
                            "verification_status": report.overall_status.value,
                            "confidence": report.confidence.value,
                            "last_checked": report.last_checked,
                            "abstained": True,
                        }
                    }
                )
                yield _ndjson_line({"message": {"content": abst}, "done": False})
                elapsed_ns = max(1, int((time.monotonic() - t0) * 1e9))
                yield _ndjson_line({"done": True, "eval_count": len(abst.split()), "eval_duration": elapsed_ns, "done_reason": "abstained"})
                return
            msg_ctx = build_grounded_messages(
                analysis=analysis,
                report=report,
                history=history,
                system_override=sys_override,
                compact=not use_optional_groq,
                max_passage_chars=650 if use_optional_groq else 520,
            )
        else:
            search_decision = f"Skipped ({analysis.reason})"
            provider_used = "none"
            msg_ctx = build_local_only_messages(
                history=history,
                system_override=sys_override,
                is_code_task=analysis.is_code_task,
            )

        # Persist conversation turn if conversation_id supplied
        if body.conversation_id:
            try:
                pipeline.store.ensure_conversation(body.conversation_id, title=last_user[:48], model=selected_model)
                pipeline.store.append_message(body.conversation_id, "user", last_user, meta={"effort": body.effort})
            except Exception:
                pass

        # Optional Groq cloud passthrough when explicitly chosen
        if use_optional_groq:
            reasoning_lbl = legacy._resolve_groq_reasoning_effort(
                legacy.strip_groq_prefix(selected_model), body.effort, body.think
            )
            yield _ndjson_line(
                {
                    "meta": {
                        "effort": body.effort,
                        "web_mode": body.web_mode,
                        "search_decision": search_decision,
                        "search_provider": provider_used,
                        "router": analysis.analyzer_used,
                        "reasoning_effort": reasoning_lbl,
                        "model_role": selected_role,
                        "verification_status": report.overall_status.value if analysis.needs_search else None,
                        "confidence": report.confidence.value if analysis.needs_search else None,
                        "last_checked": report.last_checked if analysis.needs_search else None,
                        "verification_footer": format_verification_footer(report) if analysis.needs_search else None,
                    }
                }
            )
            async for chunk in _stream_optional_groq(body, selected_model, msg_ctx):
                yield chunk
            return

        # Local Ollama streaming (single-model memory guard enforced inside client)
        _, model_meta = await pipeline.ollama.fetch_model_details(selected_model)
        # Default thinking OFF during CPU-bound RAG synthesis unless user explicitly opted in.
        effective_think = body.think if body.think is not None else (False if analysis.needs_search else None)
        think_val, reasoning_lbl = _resolve_ollama_think(selected_model, body.effort, effective_think, model_meta)
        yield _ndjson_line({"status": "Synthesizing verified answer…" if analysis.needs_search else "Generating…"})
        yield _ndjson_line(
            {
                "meta": {
                    "effort": body.effort,
                    "web_mode": body.web_mode,
                    "search_decision": search_decision,
                    "search_provider": provider_used,
                    "router": analysis.analyzer_used,
                    "reasoning_effort": reasoning_lbl,
                    "model_role": selected_role,
                    "selected_model": selected_model,
                    "verification_status": report.overall_status.value if analysis.needs_search else None,
                    "confidence": report.confidence.value if analysis.needs_search else None,
                    "last_checked": report.last_checked if analysis.needs_search else None,
                    "verification_footer": format_verification_footer(report) if analysis.needs_search else None,
                }
            }
        )

        options = {
            "temperature": budget["temperature"],
            "num_predict": budget["ollama_num_predict"],
            "num_ctx": budget["ollama_num_ctx"],
        }
        if body.mode == "deep-work" and body.speed_mode == "Turbo":
            options["num_predict"] = min(options["num_predict"], 900)
        elif body.mode == "deep-work" and body.speed_mode == "Careful":
            options["temperature"] = max(0.1, round(options["temperature"] - 0.05, 2))
            options["num_predict"] = min(2600, options["num_predict"] + 400)

        full_text_parts: List[str] = []
        done_sent = False
        try:
            async for chunk in pipeline.ollama.stream_chat(
                model=selected_model,
                messages=msg_ctx,
                options=options,
                think=think_val,
                timeout=300.0,
            ):
                if await request.is_disconnected():
                    return
                msg = chunk.get("message") or {}
                if msg.get("content"):
                    full_text_parts.append(msg["content"])
                if chunk.get("done"):
                    if analysis.needs_search and full_text_parts:
                        cite_check = validate_and_clean_citations("".join(full_text_parts), report.evidence)
                        chunk["citation_check"] = cite_check.model_dump()
                    if body.conversation_id and full_text_parts:
                        try:
                            pipeline.store.append_message(
                                body.conversation_id,
                                "assistant",
                                "".join(full_text_parts),
                                meta={
                                    "model": selected_model,
                                    "verification_status": report.overall_status.value if analysis.needs_search else None,
                                    "confidence": report.confidence.value if analysis.needs_search else None,
                                    "last_checked": report.last_checked if analysis.needs_search else None,
                                },
                            )
                        except Exception:
                            pass
                    yield _ndjson_line(chunk)
                    done_sent = True
                    break
                yield _ndjson_line(chunk)
            if not done_sent:
                elapsed_ns = max(1, int((time.monotonic() - t0) * 1e9))
                yield _ndjson_line({"done": True, "eval_count": 0, "eval_duration": elapsed_ns})
        except asyncio.CancelledError:
            return
        except httpx.HTTPStatusError as exc:
            err_txt = exc.response.text if exc.response is not None else str(exc)
            yield _ndjson_line({"error": f"Ollama error: {err_txt[:400]}", "done": True})
        except Exception as exc:
            yield _ndjson_line(
                {"error": f"Could not reach Ollama at {settings.ollama_base_url}. Details: {exc}", "done": True}
            )

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/title")
async def api_title(request: Request) -> JSONResponse:
    payload = await request.json()
    validated, err = legacy.validate_title_payload(payload)
    if err:
        return JSONResponse(status_code=400, content={"error": err})
    model = validated["model"]
    prompt = validated["prompt"]
    body_req, max_words = legacy.build_title_request(model, prompt)
    if legacy.is_groq_model(model):
        api_key = legacy.get_groq_api_key()
        if not api_key:
            return JSONResponse(status_code=400, content={"error": "Groq API key not configured"})
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{legacy.GROQ_API_BASE}/chat/completions",
                    json={
                        "model": legacy.strip_groq_prefix(model),
                        "messages": body_req["messages"],
                        "max_tokens": 24,
                        "temperature": 0.2,
                        "stream": False,
                    },
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                resp.raise_for_status()
                raw = ((((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or "")
                return JSONResponse({"title": legacy.clean_generated_title(raw, max_words)})
        except Exception:
            return JSONResponse({"title": legacy.clean_generated_title(prompt, max_words)})

    try:
        pipeline = request.app.state.pipeline
        raw = await pipeline.ollama.chat_once(
            model=model,
            messages=body_req["messages"],
            options={"temperature": 0.2, "num_predict": 24, "num_ctx": 1024},
            think=False,
            timeout=25.0,
        )
        return JSONResponse({"title": legacy.clean_generated_title(raw, max_words)})
    except Exception:
        return JSONResponse({"title": legacy.clean_generated_title(prompt, max_words)})


@router.get("/conversations")
async def api_list_conversations(request: Request, limit: int = 50) -> Dict[str, Any]:
    store = request.app.state.pipeline.store
    return {"conversations": store.list_conversations(limit=limit)}


@router.get("/conversations/{conversation_id}")
async def api_get_conversation(conversation_id: str, request: Request) -> Dict[str, Any]:
    store = request.app.state.pipeline.store
    return {
        "conversation_id": conversation_id,
        "messages": store.get_messages(conversation_id),
        "evidence": store.get_latest_evidence(conversation_id, limit=5),
    }


@router.get("/evidence/recent")
async def api_recent_evidence(request: Request, limit: int = 10) -> Dict[str, Any]:
    store = request.app.state.pipeline.store
    return {"items": store.get_latest_evidence(limit=limit)}
