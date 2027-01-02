"""TTL-backed SQLite cache for search results, extracted documents, and provider health."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Optional

from backend.app.storage.database import Database


def make_cache_key(namespace: str, raw: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{raw}".encode("utf-8")).hexdigest()
    return f"{namespace}:{digest[:32]}"


class SQLiteCache:
    def __init__(self, db: Database):
        self.db = db

    def get(self, namespace: str, raw_key: str) -> Optional[Any]:
        key = make_cache_key(namespace, raw_key)
        row = self.db.fetch_one(
            "SELECT value_json, expires_at FROM cache_entries WHERE cache_key = ?",
            (key,),
        )
        if not row:
            return None
        if float(row["expires_at"]) < time.time():
            self.db.execute("DELETE FROM cache_entries WHERE cache_key = ?", (key,))
            return None
        try:
            return json.loads(row["value_json"])
        except json.JSONDecodeError:
            return None

    def set(self, namespace: str, raw_key: str, value: Any, ttl_sec: int) -> None:
        now = time.time()
        key = make_cache_key(namespace, raw_key)
        payload = json.dumps(value, ensure_ascii=False)
        self.db.execute(
            """
            INSERT INTO cache_entries(cache_key, namespace, value_json, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
              value_json = excluded.value_json,
              created_at = excluded.created_at,
              expires_at = excluded.expires_at
            """,
            (key, namespace, payload, now, now + max(1, int(ttl_sec))),
        )

    def purge_expired(self) -> None:
        self.db.execute("DELETE FROM cache_entries WHERE expires_at < ?", (time.time(),))

    def clear(self, namespace: Optional[str] = None) -> None:
        if namespace:
            self.db.execute("DELETE FROM cache_entries WHERE namespace = ?", (namespace,))
        else:
            self.db.execute("DELETE FROM cache_entries")
