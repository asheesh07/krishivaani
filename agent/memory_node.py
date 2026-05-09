from __future__ import annotations
import logging
import sqlite3
import time
import os
from contextlib import contextmanager
from typing import Generator
from agent.state import AgentState, Turn
from config import config

logger = logging.getLogger(__name__)

_DB_PATH     = config.db_path
_HISTORY_WIN = config.memory_history_window
_MAX_TURNS   = config.memory_max_stored_turns


def memory_load_node(state: AgentState) -> AgentState:
    session_id = state["session_id"]
    logger.info("[memory_load] session=%s", session_id)
    try:
        history = _load_history(session_id, limit=_HISTORY_WIN)
        logger.debug("[memory_load] loaded %d turns", len(history))
        return {**state, "history": history}
    except Exception as e:
        logger.exception("[memory_load] failed for session=%s: %s", session_id, e)
        return {**state, "history": []}


def memory_save_node(state: AgentState) -> AgentState:
    session_id   = state["session_id"]
    user_input   = state["user_input"]
    llm_response = state.get("llm_response")

    if not llm_response:
        logger.warning("[memory_save] no LLM response, skipping session=%s", session_id)
        return state

    logger.info("[memory_save] session=%s", session_id)
    try:
        _ensure_table()
        now = time.time()
        with _get_connection() as conn:
            next_idx = _next_turn_index(conn, session_id)
            conn.execute(
                "INSERT INTO sessions (session_id, role, content, timestamp, turn_index) VALUES (?, ?, ?, ?, ?)",
                (session_id, "user", user_input, now, next_idx),
            )
            conn.execute(
                "INSERT INTO sessions (session_id, role, content, timestamp, turn_index) VALUES (?, ?, ?, ?, ?)",
                (session_id, "assistant", llm_response, now, next_idx + 1),
            )
            conn.commit()
            _trim_old_turns(conn, session_id)
            logger.debug("[memory_save] saved turn index %d", next_idx)
    except Exception as e:
        logger.exception("[memory_save] failed for session=%s: %s", session_id, e)
    return state


def clear_session(session_id: str) -> None:
    _ensure_table()
    with _get_connection() as conn:
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
    logger.info("[memory] cleared session=%s", session_id)


def get_session_summary(session_id: str) -> list[dict]:
    return [t.to_dict() for t in _load_history(session_id, limit=_MAX_TURNS)]


@contextmanager
def _get_connection() -> Generator[sqlite3.Connection, None, None]:
    db_dir = os.path.dirname(_DB_PATH) or "."
    os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _ensure_table() -> None:
    with _get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT    NOT NULL,
                role        TEXT    NOT NULL CHECK(role IN ('user', 'assistant')),
                content     TEXT    NOT NULL,
                timestamp   REAL    NOT NULL,
                turn_index  INTEGER NOT NULL
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_turn ON sessions (session_id, turn_index)"
        )
        conn.commit()


def _load_history(session_id: str, limit: int) -> list[Turn]:
    _ensure_table()
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, timestamp
            FROM sessions
            WHERE session_id = ?
            ORDER BY turn_index DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [
        Turn(role=row["role"], content=row["content"], timestamp=row["timestamp"])
        for row in reversed(rows)
    ]


def _next_turn_index(conn: sqlite3.Connection, session_id: str) -> int:
    row = conn.execute(
        "SELECT MAX(turn_index) as max_idx FROM sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    max_idx = row["max_idx"]
    return (max_idx + 1) if max_idx is not None else 0


def _trim_old_turns(conn: sqlite3.Connection, session_id: str) -> None:
    count = conn.execute(
        "SELECT COUNT(*) as cnt FROM sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()["cnt"]

    if count > _MAX_TURNS:
        excess = count - _MAX_TURNS
        conn.execute(
            """
            DELETE FROM sessions
            WHERE session_id = ?
            AND turn_index IN (
                SELECT turn_index FROM sessions
                WHERE session_id = ?
                ORDER BY turn_index ASC
                LIMIT ?
            )
            """,
            (session_id, session_id, excess),
        )
        conn.commit()
        logger.debug("[memory_trim] trimmed %d turns for session=%s", excess, session_id)
