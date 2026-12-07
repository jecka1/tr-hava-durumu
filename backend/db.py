"""SQLite WAL storage layer for fast (<1ms) forecast retrieval across all 1,054 Turkish locations."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "data" / "forecasts.sqlite3"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS forecasts (
                location_id TEXT PRIMARY KEY,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        conn.commit()


def save_all_forecasts(
    forecasts_map: dict[str, dict[str, Any]],
    meta_updates: dict[str, str],
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    rows = [
        (loc_id, data["updated_at"], json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        for loc_id, data in forecasts_map.items()
    ]
    meta_rows = list(meta_updates.items())

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO forecasts (location_id, updated_at, payload_json)
            VALUES (?, ?, ?)
            ON CONFLICT(location_id) DO UPDATE SET
                updated_at=excluded.updated_at,
                payload_json=excluded.payload_json;
            """,
            rows,
        )
        conn.executemany(
            """
            INSERT INTO sync_meta (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value;
            """,
            meta_rows,
        )
        conn.commit()


def get_forecast(location_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT payload_json FROM forecasts WHERE location_id = ?", (location_id,))
        row = cur.fetchone()
        if not row:
            return None
        return json.loads(row[0])


def get_forecast_count(db_path: Path = DB_PATH) -> int:
    if not db_path.exists():
        return 0
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT COUNT(*) FROM forecasts")
        row = cur.fetchone()
        return int(row[0]) if row else 0


def get_sync_meta(db_path: Path = DB_PATH) -> dict[str, str]:
    if not db_path.exists():
        return {}
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT key, value FROM sync_meta")
        return {k: v for k, v in cur.fetchall()}
