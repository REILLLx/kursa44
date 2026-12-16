"""Робота з SQLite: mock-біллінг та службова БД бота (фідбек, історія)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        with con:
            yield con
    finally:
        con.close()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class BillingDB:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Немає {self.path}. Запустіть python scripts/build_mock_db.py")

    def get_subscriber(self, contract_id: str) -> dict[str, Any] | None:
        with _connect(self.path) as con:
            row = con.execute("SELECT * FROM subscribers WHERE contract_id=?", (contract_id,)).fetchone()
        return dict(row) if row else None

    def active_outage(self, district: str) -> dict[str, Any] | None:
        with _connect(self.path) as con:
            row = con.execute("SELECT * FROM outages WHERE district=? AND active=1", (district,)).fetchone()
        return dict(row) if row else None

    def create_ticket(self, contract_id: str, summary: str) -> int:
        with _connect(self.path) as con:
            cursor = con.execute(
                "INSERT INTO tickets(contract_id, created_at, problem_summary, status) VALUES (?,?,?,?)",
                (contract_id, _now(), summary, "open"))
        return int(cursor.lastrowid)


class AppDB:
    """Фідбек з кнопок бота та (опційно) історія діалогів."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.path) as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS feedback(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, session_id TEXT,
                    mode TEXT, kind TEXT, question TEXT, answer TEXT);
                CREATE TABLE IF NOT EXISTS history(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT);
            """)

    def log_feedback(self, session_id: str, mode: str, kind: str, question: str, answer: str) -> None:
        with _connect(self.path) as con:
            con.execute(
                "INSERT INTO feedback(created_at, session_id, mode, kind, question, answer) "
                "VALUES (?,?,?,?,?,?)", (_now(), session_id, mode, kind, question, answer))

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with _connect(self.path) as con:
            con.execute("INSERT INTO history(session_id, role, content) VALUES (?,?,?)",
                        (session_id, role, content))

    def load_history(self, session_id: str, limit: int) -> list[dict[str, str]]:
        with _connect(self.path) as con:
            rows = con.execute("SELECT role, content FROM history WHERE session_id=? "
                               "ORDER BY id DESC LIMIT ?", (session_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_history(self, session_id: str) -> None:
        with _connect(self.path) as con:
            con.execute("DELETE FROM history WHERE session_id=?", (session_id,))
