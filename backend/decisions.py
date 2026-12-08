"""Reviewer decision log (SQLite). Append-only: decisions are never edited or deleted, so the
log doubles as an audit trail ("a person decides; the decision is logged")."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DECISIONS = ("escalate", "coach", "monitor", "dismiss")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    flag_id    TEXT NOT NULL,
    decision   TEXT NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    reviewer   TEXT NOT NULL DEFAULT 'reviewer',
    source     TEXT NOT NULL DEFAULT 'ui',
    role       TEXT NOT NULL DEFAULT 'compliance_lead',
    actor_name TEXT NOT NULL DEFAULT 'Compliance lead',
    created_at TEXT NOT NULL
)
"""


class DecisionLog:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(decisions)")}
        if "role" not in cols:
            self._conn.execute("ALTER TABLE decisions ADD COLUMN role TEXT NOT NULL DEFAULT 'compliance_lead'")
        if "actor_name" not in cols:
            self._conn.execute("ALTER TABLE decisions ADD COLUMN actor_name TEXT NOT NULL DEFAULT 'Compliance lead'")
        self._conn.commit()

    def add(self, flag_id: str, decision: str, note: str = "", reviewer: str = "reviewer",
            source: str = "ui", role: str = "compliance_lead",
            actor_name: str = "Compliance lead", store_id: str = "", advisor_id: str = "") -> dict:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cur = self._conn.execute(
            "INSERT INTO decisions (flag_id, decision, note, reviewer, source, role, actor_name, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (flag_id, decision, note, reviewer, source, role, actor_name, now))
        self._conn.commit()
        return self.get(cur.lastrowid)

    def get(self, decision_id: int) -> dict:
        row = self._conn.execute("SELECT * FROM decisions WHERE id = ?", (decision_id,)).fetchone()
        return dict(row) if row else {}

    def list(self, flag_id: str | None = None) -> list[dict]:
        if flag_id:
            rows = self._conn.execute(
                "SELECT * FROM decisions WHERE flag_id = ? ORDER BY id DESC", (flag_id,))
        else:
            rows = self._conn.execute("SELECT * FROM decisions ORDER BY id DESC")
        return [dict(r) for r in rows.fetchall()]
