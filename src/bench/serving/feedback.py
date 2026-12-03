"""What actually happened after a prediction: the solver's real trace, kept for later.

ProvideQ sends one record per solved (sub-)problem whose solver wrote a trace. Each record
holds the instance (so it can be described again by any future extractor), the solver and
its code version, the prediction the user was shown if there was one, and the raw trace.
That is enough to measure the deployed model's error, and to turn real usage into
training data.

SQLite on a mounted volume: one writer, a few records an hour, nothing to operate.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    received_utc      TEXT NOT NULL,
    instance_hash     TEXT NOT NULL,
    problem_type      TEXT NOT NULL,
    solver_id         TEXT NOT NULL,
    input_format      TEXT NOT NULL,
    instance          TEXT NOT NULL,
    solver_code       TEXT,
    solver_settings   TEXT,
    shown_prediction  TEXT,
    trace             TEXT NOT NULL,
    wall_runtime_ms   INTEGER
);
CREATE INDEX IF NOT EXISTS feedback_by_solver ON feedback (problem_type, solver_id);
"""


class FeedbackStore:
    def __init__(self, database_path: Path) -> None:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.executescript(SCHEMA)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any], instance_hash: str) -> int:
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO feedback (received_utc, instance_hash, problem_type, solver_id, "
                "input_format, instance, solver_code, solver_settings, shown_prediction, trace, "
                "wall_runtime_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    instance_hash,
                    record["problemType"],
                    record["solverId"],
                    record["inputFormat"],
                    record["instance"],
                    record.get("solverCode"),
                    json.dumps(record.get("solverSettings")) if record.get("solverSettings") is not None else None,
                    json.dumps(record.get("shownPrediction")) if record.get("shownPrediction") is not None else None,
                    json.dumps(record["trace"]),
                    record.get("wallRuntimeMs"),
                ),
            )
            return int(cursor.lastrowid)

    def count(self) -> int:
        with self._lock:
            return int(self._connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])

    def close(self) -> None:
        self._connection.close()
