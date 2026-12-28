"""SQLite persistence for ONLY officer-confirmed complaints.

Stores:
- original complaint text and reported_on date
- the AI's original suggestion (JSON)
- the officer's confirmed values (JSON)
- which fields the officer changed (JSON list)
- confirmation timestamp (UTC ISO-8601)

Nothing is written to this database when an officer reads a complaint or presses Cancel.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

from app.config import DB_PATH, SCORED_FIELDS


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the SQLite database file and confirmed_complaints table if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS confirmed_complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_text TEXT NOT NULL,
                reported_on TEXT NOT NULL,
                ai_suggestion_json TEXT NOT NULL,
                confirmed_values_json TEXT NOT NULL,
                changed_fields_json TEXT NOT NULL,
                confirmed_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def compute_changed_fields(
    ai_suggestion: dict[str, Any],
    confirmed_values: dict[str, Any],
) -> list[str]:
    """Compare original AI suggestion vs officer-confirmed values field by field."""
    compare_fields = (*SCORED_FIELDS, "needs_review")
    changed: list[str] = []
    for field in compare_fields:
        before = ai_suggestion.get(field)
        after = confirmed_values.get(field)
        if field in ("suspect_phones", "suspect_accounts"):
            before_norm = sorted(str(v).strip() for v in (before or []))
            after_norm = sorted(str(v).strip() for v in (after or []))
            if before_norm != after_norm:
                changed.append(field)
        else:
            # Avoid Python's True == 1 trap
            if before != after or isinstance(before, bool) != isinstance(after, bool):
                changed.append(field)
    return changed


def save_confirmed_complaint(
    complaint_text: str,
    reported_on: str,
    ai_suggestion: dict[str, Any],
    confirmed_values: dict[str, Any],
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Save one confirmed complaint record and return the stored record dict."""
    init_db(db_path)
    changed_fields = compute_changed_fields(ai_suggestion, confirmed_values)
    confirmed_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO confirmed_complaints (
                complaint_text,
                reported_on,
                ai_suggestion_json,
                confirmed_values_json,
                changed_fields_json,
                confirmed_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                complaint_text,
                reported_on,
                json.dumps(ai_suggestion, ensure_ascii=False),
                json.dumps(confirmed_values, ensure_ascii=False),
                json.dumps(changed_fields, ensure_ascii=False),
                confirmed_at,
            ),
        )
        conn.commit()
        record_id = cursor.lastrowid

    return {
        "id": record_id,
        "complaint_text": complaint_text,
        "reported_on": reported_on,
        "ai_suggestion": ai_suggestion,
        "confirmed_values": confirmed_values,
        "changed_fields": changed_fields,
        "confirmed_at": confirmed_at,
    }


def list_confirmed_complaints(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return all confirmed complaints, newest first."""
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, complaint_text, reported_on, ai_suggestion_json,
                   confirmed_values_json, changed_fields_json, confirmed_at
            FROM confirmed_complaints
            ORDER BY id DESC
            """
        ).fetchall()

    records: list[dict[str, Any]] = []
    for row in rows:
        records.append(
            {
                "id": row["id"],
                "complaint_text": row["complaint_text"],
                "reported_on": row["reported_on"],
                "ai_suggestion": json.loads(row["ai_suggestion_json"]),
                "confirmed_values": json.loads(row["confirmed_values_json"]),
                "changed_fields": json.loads(row["changed_fields_json"]),
                "confirmed_at": row["confirmed_at"],
            }
        )
    return records
