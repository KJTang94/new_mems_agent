from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class ConversationMemory:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def add_message(self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "insert into messages(session_id, role, content, metadata_json, created_at) values (?, ?, ?, ?, ?)",
                (session_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), time.time()),
            )

    def recent_messages(self, session_id: str, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "select role, content, metadata_json, created_at from messages where session_id=? order by id desc limit ?",
                (session_id, limit),
            ).fetchall()
        result = []
        for role, content, metadata_json, created_at in reversed(rows):
            result.append(
                {
                    "role": role,
                    "content": content,
                    "metadata": json.loads(metadata_json or "{}"),
                    "created_at": created_at,
                }
            )
        return result

    def save_pending(self, clarification_id: str, session_id: str, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "insert or replace into pending_clarifications(id, session_id, payload_json, created_at) values (?, ?, ?, ?)",
                (clarification_id, session_id, json.dumps(payload, ensure_ascii=False), time.time()),
            )

    def pop_pending(self, clarification_id: str, session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "select payload_json from pending_clarifications where id=? and session_id=?",
                (clarification_id, session_id),
            ).fetchone()
            if not row:
                return None
            conn.execute("delete from pending_clarifications where id=? and session_id=?", (clarification_id, session_id))
        return json.loads(row[0])

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                create table if not exists messages (
                    id integer primary key autoincrement,
                    session_id text not null,
                    role text not null,
                    content text not null,
                    metadata_json text not null,
                    created_at real not null
                )
                """
            )
            conn.execute("create index if not exists idx_messages_session on messages(session_id, id)")
            conn.execute(
                """
                create table if not exists pending_clarifications (
                    id text primary key,
                    session_id text not null,
                    payload_json text not null,
                    created_at real not null
                )
                """
            )
