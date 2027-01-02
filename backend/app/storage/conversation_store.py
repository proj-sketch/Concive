"""SQLite conversation and verification-report store."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from backend.app.models.schemas import utc_now_iso
from backend.app.storage.database import Database


class ConversationStore:
    def __init__(self, db: Database):
        self.db = db

    def ensure_conversation(
        self,
        conversation_id: str,
        title: str = "New chat",
        model: str = "qwen2.5-coder:1.5b",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        existing = self.db.fetch_one("SELECT id FROM conversations WHERE id = ?", (conversation_id,))
        if existing:
            self.db.execute(
                "UPDATE conversations SET updated_at = ?, model = ? WHERE id = ?",
                (now, model, conversation_id),
            )
            return
        self.db.execute(
            """
            INSERT INTO conversations(id, title, model, created_at, updated_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, title[:120], model, now, now, json.dumps(metadata or {})),
        )

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = utc_now_iso()
        msg_id = self.db.execute(
            """
            INSERT INTO messages(conversation_id, role, content, created_at, meta_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, now, json.dumps(meta or {}, ensure_ascii=False)),
        )
        self.db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return msg_id

    def log_evidence_report(self, conversation_id: Optional[str], query: str, report: Dict[str, Any]) -> int:
        return self.db.execute(
            """
            INSERT INTO evidence_logs(conversation_id, query, report_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, query[:1000], json.dumps(report, ensure_ascii=False), utc_now_iso()),
        )

    def list_conversations(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.db.fetch_all(
            "SELECT id, title, model, created_at, updated_at, metadata_json FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        )
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "model": r["model"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
            for r in rows
        ]

    def get_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self.db.fetch_all(
            "SELECT id, role, content, created_at, meta_json FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conversation_id,),
        )
        return [
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "created_at": r["created_at"],
                "meta": json.loads(r["meta_json"] or "{}"),
            }
            for r in rows
        ]

    def get_latest_evidence(self, conversation_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        if conversation_id:
            rows = self.db.fetch_all(
                "SELECT id, conversation_id, query, report_json, created_at FROM evidence_logs WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, max(1, min(limit, 50))),
            )
        else:
            rows = self.db.fetch_all(
                "SELECT id, conversation_id, query, report_json, created_at FROM evidence_logs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 50)),),
            )
        return [
            {
                "id": r["id"],
                "conversation_id": r["conversation_id"],
                "query": r["query"],
                "created_at": r["created_at"],
                "report": json.loads(r["report_json"] or "{}"),
            }
            for r in rows
        ]
