"""End-to-end FastAPI & single-model eviction tests (deterministic, offline-safe)."""

import json
from datetime import datetime, timezone

import httpx
import pytest

from backend.app.core.config import Settings
from backend.app.core.ollama_client import ResourceAwareOllamaClient
from backend.app.generation.answer_generator import RAGPipeline
from backend.app.main import create_app
from backend.app.models.schemas import SearchResultItem, SourceType
from backend.app.search.orchestrator import SearchOrchestrator
from backend.app.search.providers.base import SearchProvider
from backend.app.storage.cache import SQLiteCache
from backend.app.storage.conversation_store import ConversationStore
from backend.app.storage.database import Database


class _MockProvider(SearchProvider):
    name = "mock_free"

    def __init__(self, settings, db, rows):
        self._rows = rows
        super().__init__(settings, db)

    async def _search(self, query, limit, time_sensitivity, subquery_id):
        return [r.model_copy(update={"query": query, "subquery_id": subquery_id}) for r in self._rows[:limit]]


class _FakeOllama(ResourceAwareOllamaClient):
    def __init__(self, settings):
        super().__init__(settings)
        self.unloaded = []

    async def list_models(self, timeout=4.0):
        return True, ["qwen2.5-coder:1.5b", "qwen3.5:2b"]

    async def fetch_model_details(self, model_name, timeout=4.0):
        return ["completion"], {"provider": "ollama", "thinking_mode": "none", "thinking_values": [], "supports_web_tool": False}

    async def unload_model(self, model_name, timeout=5.0):
        self.unloaded.append(model_name)
        if self._active_model == model_name:
            self._active_model = None
        return True

    async def stream_chat(self, model, messages, options=None, think=None, timeout=300.0):
        await self.prepare_model(model)
        yield {"message": {"content": "Python 3.14.0 is the latest stable Python release [1] [9]."}, "done": False}
        yield {"done": True, "eval_count": 8, "eval_duration": 200_000_000}


@pytest.mark.asyncio
async def test_single_model_guard_evicts_previous_model(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "rag.db", enforce_single_model=True)
    ollama = _FakeOllama(settings)
    await ollama.prepare_model("qwen2.5-coder:1.5b")
    evicted = await ollama.prepare_model("qwen3.5:2b")
    assert evicted == "qwen2.5-coder:1.5b"
    assert ollama.unloaded == ["qwen2.5-coder:1.5b"]
    assert ollama.active_model == "qwen3.5:2b"


@pytest.mark.asyncio
async def test_fastapi_search_verify_and_chat_stream(tmp_path):
    settings = Settings(sqlite_path=tmp_path / "rag.db", provider_min_interval_sec=0.0)
    db = Database(settings.sqlite_path)
    cache = SQLiteCache(db)
    store = ConversationStore(db)
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    mock_provider = _MockProvider(
        settings,
        db,
        [
            SearchResultItem(
                title="Python 3.14 Official Release",
                url="https://www.python.org/downloads/release/python-3140/",
                domain="python.org",
                snippet="Python 3.14.0 is the latest stable Python release on python.org.",
                published_at=now_iso,
                provider="mock_free",
                source_type=SourceType.OFFICIAL,
            )
        ],
    )
    orch = SearchOrchestrator(settings, db, cache, providers=[mock_provider])
    ollama = _FakeOllama(settings)
    pipeline = RAGPipeline(settings, db=db, cache=cache, store=store, ollama=ollama, orchestrator=orch)
    app = create_app(settings=settings, pipeline=pipeline)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # /api/status exposes zero-cost RAG metadata & UI serves cleanly
        st = await client.get("/api/status")
        assert st.status_code == 200
        body = st.json()
        assert body["rag"]["enabled"] is True
        assert body["rag"]["primary_model"] == "qwen3.5:2b"
        assert body["rag"]["secondary_model"] == "qwen2.5-coder:1.5b"
        assert body["blood_browser"]["source_of_truth"] == "backend.app.retrieval.blood_browser"
        assert (await client.get("/")).status_code == 200
        assert (await client.get("/chat/c-test1234")).status_code == 200

        # /api/providers/health works with zero paid keys
        ph = await client.get("/api/providers/health")
        assert ph.status_code == 200
        assert ph.json()["paid_keys_required"] is False

        # /api/search/verify returns structured VerificationReport
        vr = await client.post("/api/search/verify", json={"query": "What is the latest stable Python release?", "fetch_pages": False})
        assert vr.status_code == 200
        ver = vr.json()["verification"]
        assert ver["overall_status"] == "VERIFIED"
        assert ver["sources_count"] == 1

        # /api/chat streams verification + citation_check (strips fabricated [9])
        chat_resp = await client.post(
            "/api/chat",
            json={
                "model": "qwen2.5-coder:1.5b",
                "messages": [{"role": "user", "content": "What is the latest stable Python release?"}],
                "effort": "Medium",
                "web_mode": "auto",
                "use_llm_query_analysis": False,
                "conversation_id": "conv-1",
            },
        )
        assert chat_resp.status_code == 200
        events = [json.loads(line) for line in chat_resp.text.splitlines() if line.strip()]
        assert any("query_analysis" in e for e in events)
        assert any("verification" in e for e in events)
        done_ev = next(e for e in events if e.get("done"))
        assert done_ev["citation_check"]["valid_indices"] == [1]
        assert done_ev["citation_check"]["invalid_indices"] == [9]

        # SQLite persistence recorded the conversation
        convs = (await client.get("/api/conversations")).json()["conversations"]
        assert any(c["id"] == "conv-1" for c in convs)

        # Abstention path when query cannot be supported by any source
        empty_orch = SearchOrchestrator(settings, db, SQLiteCache(Database(tmp_path / "empty.db")), providers=[_MockProvider(settings, db, [])])
        empty_pipe = RAGPipeline(settings, db=db, cache=SQLiteCache(Database(tmp_path / "empty2.db")), store=store, ollama=ollama, orchestrator=empty_orch)
        empty_app = create_app(settings=settings, pipeline=empty_pipe)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=empty_app), base_url="http://testserver") as eclient:
            er = await eclient.post(
                "/api/chat",
                json={
                    "model": "qwen2.5-coder:1.5b",
                    "messages": [{"role": "user", "content": "Who is the current CEO of ZxqNonexistentCorp9912?"}],
                    "effort": "Medium",
                    "web_mode": "on",
                    "use_llm_query_analysis": False,
                },
            )
            e_events = [json.loads(line) for line in er.text.splitlines() if line.strip()]
            e_meta = next(e["meta"] for e in e_events if "meta" in e)
            assert e_meta["abstained"] is True
