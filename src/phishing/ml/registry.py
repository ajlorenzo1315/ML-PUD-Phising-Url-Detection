"""Content-addressed, transactional experiment registry for ML-PUD.

This module does not import/train models and is safe to use from independent
benchmark workers. Python >= 3.10; standard library only.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

STATUSES = (
    "pending",
    "running",
    "completed",
    "legacy_reused",
    "failed",
    "interrupted",
)
SIGNATURE_FIELDS = ("dataset", "profile", "cleaning", "strategy", "model", "seed")
METRIC_FIELDS = (
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_score",
    "roc_auc", "auc", "pr_auc", "average_precision",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_files(root: Path, paths: list[str]) -> list[Path]:
    found = []
    for value in paths:
        path = (root / value).resolve()
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            found.extend(
                p for p in path.rglob("*.py")
                if not any(x in (".venv", "__pycache__", ".git") for x in p.parts)
            )
        else:
            raise FileNotFoundError(f"Code path missing: {path}")
    return sorted(set(found))


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def fingerprint(
    root: Path,
    params: dict[str, Any],
    *,
    manifest: str | None = None,
    features: list[str] | None = None,
    code: list[str] | None = None,
    dependency_files: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Hash the actual input bytes and effective execution parameters.

    Call only after the manifest and feature files for this run exist.  No
    stat/mtime cache: changing file content necessarily changes the digest.
    """
    root = root.resolve()
    inputs = []
    for kind, filenames in (
        ("manifest", [manifest] if manifest else []),
        ("features", features or []),
        ("code", code or ["scripts/benchmark_ml.py", "src/phishing/ml"]),
        ("dependencies", dependency_files or []),
    ):
        current = _code_files(root, filenames) if kind == "code" else [root / x for x in filenames]
        for path in current:
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"{kind} missing: {path}")
            inputs.append({"kind": kind, "path": _relative(root, path), "sha256": sha256_file(path)})
    package_versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost", "pyarrow"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    payload = {
        "schema": "mlpud-experiment-v1",
        "params": params,
        "inputs": sorted(inputs, key=lambda x: (x["kind"], x["path"])),
        "runtime": {"python": ".".join(map(str, sys.version_info[:3])), "packages": package_versions},
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return digest, payload


def normalize_signature(obj: dict[str, Any]) -> dict[str, str] | None:
    """Require explicitly recorded values; never infer profile/seed from paths."""
    aliases = {
        "dataset": ("dataset", "dataset_name"),
        "profile": ("profile", "feature_profile"),
        "cleaning": ("cleaning", "cleaning_profile"),
        "strategy": ("strategy", "split_strategy"),
        "model": ("model", "model_id", "model_name"),
        "seed": ("seed", "random_state", "random_seed"),
    }
    cfg = obj.get("params") if isinstance(obj.get("params"), dict) else obj
    out = {}
    for target, names in aliases.items():
        value = next((cfg[n] for n in names if n in cfg and cfg[n] is not None), None)
        if value is None or str(value).strip() == "":
            return None
        out[target] = str(value).strip()
    return out


class ExperimentRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    fingerprint TEXT PRIMARY KEY,
                    run_key TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN
                        ('pending','running','completed','legacy_reused','failed','interrupted')),
                    config_json TEXT NOT NULL,
                    metrics_path TEXT,
                    legacy_id TEXT,
                    error TEXT,
                    worker_pid INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_experiments_status ON experiments(status);
                CREATE INDEX IF NOT EXISTS idx_experiments_key ON experiments(run_key);
            """)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout=30000")
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    def claim(
        self,
        digest: str,
        params: dict[str, Any],
        payload: dict[str, Any],
        *,
        force: bool = False,
        legacy_match: dict[str, Any] | None = None,
        allow_legacy: bool = False,
    ) -> str:
        """Return 'execute', 'skip_completed', 'skip_legacy', or 'busy'."""
        run_key = canonical_json(normalize_signature(params) or params)
        now = _timestamp()
        with self.transaction() as con:
            row = con.execute(
                "SELECT status, metrics_path FROM experiments WHERE fingerprint=?", (digest,)
            ).fetchone()
            if row and row["status"] == "running":
                return "busy"  # never steal a possibly live worker
            if (
                row
                and not force
                and (row["status"] == "completed" or (allow_legacy and row["status"] == "legacy_reused"))
            ):
                existing = row["metrics_path"]
                if existing and Path(existing).is_file():
                    return "skip_completed" if row["status"] == "completed" else "skip_legacy"
            if legacy_match and allow_legacy and not force and not row:
                metrics = Path(legacy_match["result_file"])
                if metrics.is_file():
                    con.execute("""
                        INSERT INTO experiments
                            (fingerprint,run_key,status,config_json,metrics_path,legacy_id,
                             worker_pid,created_at,updated_at)
                        VALUES (?,?,?,?,?,?,?,?,?)
                    """, (
                        digest, run_key, "legacy_reused", canonical_json(payload),
                        str(metrics.resolve()), legacy_match["legacy_id"], None, now, now,
                    ))
                    return "skip_legacy"
            if row:
                con.execute("""
                    UPDATE experiments
                    SET status='running', config_json=?, metrics_path=NULL,
                        error=NULL, legacy_id=NULL, worker_pid=?, updated_at=?
                    WHERE fingerprint=?
                """, (canonical_json(payload), os.getpid(), now, digest))
            else:
                con.execute("""
                    INSERT INTO experiments
                        (fingerprint,run_key,status,config_json,worker_pid,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?)
                """, (digest, run_key, "running", canonical_json(payload), os.getpid(), now, now))
            return "execute"

    def finish(self, digest: str, metrics_file: Path):
        metrics_file = Path(metrics_file).resolve()
        if not metrics_file.is_file() or metrics_file.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/empty metrics output: {metrics_file}")
        with self.transaction() as con:
            cur = con.execute("""
                UPDATE experiments SET status='completed', metrics_path=?, error=NULL,
                    worker_pid=NULL, updated_at=?
                WHERE fingerprint=? AND status='running'
            """, (str(metrics_file), _timestamp(), digest))
            if cur.rowcount != 1:
                raise ValueError(f"Not an active claimed experiment: {digest}")

    def stop(self, digest: str, status: str, error: str | None = None):
        if status not in ("failed", "interrupted"):
            raise ValueError("stop status must be failed or interrupted")
        with self.transaction() as con:
            con.execute("""
                UPDATE experiments SET status=?, error=?, worker_pid=NULL, updated_at=?
                WHERE fingerprint=? AND status='running'
            """, (status, error, _timestamp(), digest))

    def recover(self, *, older_than_hours: float) -> int:
        from datetime import timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=older_than_hours)).isoformat()
        with self.transaction() as con:
            cur = con.execute("""
                UPDATE experiments SET status='interrupted', worker_pid=NULL,
                    error='Recovered as interrupted', updated_at=?
                WHERE status='running' AND updated_at < ?
            """, (_timestamp(), cutoff))
            return cur.rowcount

    def recover_dead(self) -> int:
        """Local machine only: do not reclaim a PID that is still alive."""
        recovered=0
        with self.transaction() as con:
            for row in con.execute("SELECT fingerprint,worker_pid FROM experiments WHERE status='running'").fetchall():
                pid=row['worker_pid']
                if not pid: continue
                try: os.kill(pid,0)
                except ProcessLookupError:
                    con.execute("UPDATE experiments SET status='interrupted',worker_pid=NULL,error='Dead local worker',updated_at=? WHERE fingerprint=?",(_timestamp(),row['fingerprint']));recovered+=1
                except PermissionError: pass
        return recovered

    def summary(self) -> dict[str, int]:
        with sqlite3.connect(self.path) as con:
            counts = dict(con.execute("SELECT status, COUNT(*) FROM experiments GROUP BY status"))
        return {key: counts.get(key, 0) for key in STATUSES}


def build_model(*args, **kwargs):
    from phishing.ml.canonical import build_model as factory
    return factory(*args, **kwargs)
