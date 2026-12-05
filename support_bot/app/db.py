"""SQLite persistence: sessions (conversation context), interaction logs, to-dos and notes."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "chatbot.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id             TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    last_intent    TEXT,
    pending_slot   TEXT,
    pending_intent TEXT,
    fallback_streak INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS interactions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id),
    ts           TEXT NOT NULL,
    user_message TEXT NOT NULL,
    bot_response TEXT NOT NULL,
    intent       TEXT,
    confidence   REAL,
    resolved_by  TEXT,          -- direct | rule | context | slot | fallback
    latency_ms   REAL,
    feedback     INTEGER        -- 1 = helpful, -1 = not helpful, NULL = none
);
CREATE INDEX IF NOT EXISTS idx_interactions_session ON interactions(session_id, id);
CREATE TABLE IF NOT EXISTS items (          -- your to-dos and notes (shared across chats)
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL CHECK (kind IN ('todo', 'note')),
    text       TEXT NOT NULL,
    done       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = str(path or os.getenv("CHATBOT_DB", DEFAULT_DB))
        with self.conn() as c:
            c.executescript(SCHEMA)
            c.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    # ---- sessions -------------------------------------------------------
    def get_session(self, session_id: str) -> dict:
        with self.conn() as c:
            row = c.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                t = now()
                c.execute("INSERT INTO sessions (id, created_at, updated_at) VALUES (?,?,?)",
                          (session_id, t, t))
                row = c.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            return dict(row)

    def update_session(self, session_id: str, **fields) -> None:
        allowed = {"last_intent", "pending_slot", "pending_intent", "fallback_streak"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        fields["updated_at"] = now()
        sets = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE sessions SET {sets} WHERE id=?", (*fields.values(), session_id))

    # ---- interactions ---------------------------------------------------
    def log_interaction(self, session_id: str, user_message: str, bot_response: str,
                        intent: str, confidence: float, resolved_by: str, latency_ms: float) -> int:
        with self.conn() as c:
            cur = c.execute(
                """INSERT INTO interactions
                   (session_id, ts, user_message, bot_response, intent, confidence, resolved_by, latency_ms)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (session_id, now(), user_message, bot_response, intent,
                 round(confidence, 4), resolved_by, round(latency_ms, 2)))
            return cur.lastrowid

    def set_feedback(self, interaction_id: int, value: int) -> bool:
        with self.conn() as c:
            cur = c.execute("UPDATE interactions SET feedback=? WHERE id=?", (value, interaction_id))
            return cur.rowcount == 1

    def history(self, session_id: str, limit: int = 50) -> list[dict]:
        with self.conn() as c:
            rows = c.execute(
                "SELECT id, ts, user_message, bot_response, intent, confidence, feedback "
                "FROM interactions WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def logs(self, limit: int = 100, offset: int = 0, intent: str | None = None,
             resolved_by: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM interactions WHERE 1=1", []
        if intent:
            q += " AND intent=?"; args.append(intent)
        if resolved_by:
            q += " AND resolved_by=?"; args.append(resolved_by)
        q += " ORDER BY id DESC LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self.conn() as c:
            return [dict(r) for r in c.execute(q, args).fetchall()]

    def stats(self) -> dict:
        with self.conn() as c:
            one = lambda sql: c.execute(sql).fetchone()[0]
            total = one("SELECT COUNT(*) FROM interactions")
            fb = one("SELECT COUNT(*) FROM interactions WHERE resolved_by='fallback'")
            return {
                "sessions": one("SELECT COUNT(*) FROM sessions"),
                "interactions": total,
                "fallback_rate": round(fb / total, 4) if total else 0.0,
                "avg_confidence": round(one("SELECT COALESCE(AVG(confidence),0) FROM interactions"), 4),
                "avg_latency_ms": round(one("SELECT COALESCE(AVG(latency_ms),0) FROM interactions"), 2),
                "feedback_positive": one("SELECT COUNT(*) FROM interactions WHERE feedback=1"),
                "feedback_negative": one("SELECT COUNT(*) FROM interactions WHERE feedback=-1"),
                "open_todos": one("SELECT COUNT(*) FROM items WHERE kind='todo' AND done=0"),
                "notes": one("SELECT COUNT(*) FROM items WHERE kind='note'"),
                "top_intents": [dict(r) for r in c.execute(
                    "SELECT intent, COUNT(*) AS count FROM interactions "
                    "GROUP BY intent ORDER BY count DESC LIMIT 10")],
                "unanswered": [dict(r) for r in c.execute(
                    "SELECT user_message, COUNT(*) AS count FROM interactions "
                    "WHERE resolved_by='fallback' GROUP BY user_message ORDER BY count DESC LIMIT 10")],
            }

    # ---- to-dos and notes -----------------------------------------------
    def add_item(self, kind: str, text: str) -> int:
        with self.conn() as c:
            return c.execute("INSERT INTO items (kind, text, created_at) VALUES (?,?,?)",
                             (kind, text, now())).lastrowid

    def list_items(self, kind: str) -> list[dict]:
        """Open to-dos (or all notes), oldest first. Position in this list = the number shown to the user."""
        where = "kind=? AND done=0" if kind == "todo" else "kind=?"
        with self.conn() as c:
            return [dict(r) for r in c.execute(
                f"SELECT * FROM items WHERE {where} ORDER BY id", (kind,))]

    def complete_todo(self, position: int) -> str | None:
        items = self.list_items("todo")
        if not 1 <= position <= len(items):
            return None
        with self.conn() as c:
            c.execute("UPDATE items SET done=1 WHERE id=?", (items[position - 1]["id"],))
        return items[position - 1]["text"]
