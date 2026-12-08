from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[3]

DATABASE_PATH = ROOT / "results/registry/experiments.sqlite"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ExperimentRegistry:
    def __init__(self, path=DATABASE_PATH):
        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    def connect(self):
        connection = sqlite3.connect(
            self.path,
            timeout=30,
        )

        connection.row_factory = sqlite3.Row

        return connection

    def initialize(self):
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")

            connection.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    fingerprint TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    duration_seconds REAL,
                    result_path TEXT,
                    error TEXT,
                    identity_json TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_status
                ON experiments(status)
            """)

    def register(
        self,
        fingerprint,
        experiment_id,
        model_id,
        seed,
        identity,
    ):
        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO experiments (
                    fingerprint,
                    experiment_id,
                    model_id,
                    seed,
                    status,
                    created_at,
                    identity_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fingerprint,
                    experiment_id,
                    model_id,
                    seed,
                    "pending",
                    utc_now(),
                    json.dumps(
                        identity,
                        sort_keys=True,
                    ),
                ),
            )

    def get(self, fingerprint):
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM experiments
                WHERE fingerprint = ?
                """,
                (fingerprint,),
            ).fetchone()

        return dict(row) if row else None

    def start(self, fingerprint):
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE experiments
                SET status = 'running',
                    attempts = attempts + 1,
                    started_at = ?,
                    finished_at = NULL,
                    error = NULL
                WHERE fingerprint = ?
                """,
                (
                    utc_now(),
                    fingerprint,
                ),
            )

    def complete(
        self,
        fingerprint,
        duration,
        result_path,
    ):
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE experiments
                SET status = 'completed',
                    finished_at = ?,
                    duration_seconds = ?,
                    result_path = ?,
                    error = NULL
                WHERE fingerprint = ?
                """,
                (
                    utc_now(),
                    duration,
                    str(result_path),
                    fingerprint,
                ),
            )

    def fail(
        self,
        fingerprint,
        error,
        duration=None,
        status="failed",
    ):
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE experiments
                SET status = ?,
                    finished_at = ?,
                    error = ?,
                    duration_seconds = ?
                WHERE fingerprint = ?
                """,
                (
                    status,
                    utc_now(),
                    str(error),
                    duration,
                    fingerprint,
                ),
            )

    def recover_interrupted(self):
        with self.connect() as connection:
            cursor = connection.execute("""
                UPDATE experiments
                SET status = 'interrupted',
                    error = 'Previous execution interrupted'
                WHERE status = 'running'
            """)

            return cursor.rowcount

    def summary(self):
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT status, COUNT(*) AS total
                FROM experiments
                GROUP BY status
            """).fetchall()

        return {row["status"]: row["total"] for row in rows}

    def list_experiments(self, status=None):
        with self.connect() as connection:
            if status:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM experiments
                    WHERE status = ?
                    ORDER BY created_at
                    """,
                    (status,),
                ).fetchall()

            else:
                rows = connection.execute("""
                    SELECT *
                    FROM experiments
                    ORDER BY created_at
                """).fetchall()

        return [dict(row) for row in rows]

    def mark_legacy_reused(
        self,
        fingerprint,
        result_path,
    ):
        with self.connect() as connection:
            connection.execute(
                """
                    UPDATE experiments
                    SET status = 'legacy_reused',
                        finished_at = ?,
                        result_path = ?,
                        error = NULL
                    WHERE fingerprint = ?
                    """,
                (
                    utc_now(),
                    str(result_path),
                    fingerprint,
                ),
            )
