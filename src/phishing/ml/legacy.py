"""Conservative discovery/audit of historical benchmark metrics."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .registry import METRIC_FIELDS, canonical_json, normalize_signature

IGNORED_DIRS = {"migration", "registry", ".git", "__pycache__"}
CANDIDATE_TOKENS = ("metric", "result", "benchmark", "score", "comparison", "comparativa")


def _find_json_metadata(file: Path, results_root: Path) -> dict[str, Any]:
    for parent in (file.parent, *file.parents):
        if parent == results_root.parent:
            break
        for name in ("run_metadata.json", "experiment.json", "config.json", "fingerprint.json"):
            candidate = parent / name
            if candidate.exists() and candidate != file:
                try:
                    obj = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(obj, dict):
                        return obj
                except (ValueError, OSError):
                    continue
        if parent == results_root:
            break
    return {}


def _records(file: Path):
    try:
        if file.suffix.lower() == ".csv":
            with file.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
                for index, row in enumerate(csv.DictReader(handle), start=2):
                    yield index, row
        elif file.suffix.lower() == ".json":
            obj = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                for i, row in enumerate(obj):
                    if isinstance(row, dict):
                        yield i, row
            elif isinstance(obj, dict):
                rows = next((obj[k] for k in ("results", "runs", "experiments") if isinstance(obj.get(k), list)), None)
                if rows is None:
                    yield 0, obj
                else:
                    for i, row in enumerate(rows):
                        if isinstance(row, dict):
                            yield i, row
    except (OSError, ValueError, UnicodeError, csv.Error):
        return


def _metric_check(row: dict[str, Any]) -> tuple[bool, str, dict[str, float]]:
    values = {}
    for key, raw in row.items():
        normalized = str(key).lower().strip().replace("-", "_").replace(" ", "_")
        if normalized not in METRIC_FIELDS or raw is None or str(raw).strip() == "":
            continue
        try:
            number = float(raw)
        except (ValueError, TypeError):
            return False, f"non_numeric_{normalized}", {}
        if not math.isfinite(number) or not 0 <= number <= 1:
            return False, f"out_of_range_{normalized}", {}
        values[normalized] = number
    if not values:
        return False, "no_recognized_metric", {}
    return True, "ok", values


def scan(results_root: Path) -> list[dict[str, Any]]:
    root = results_root.resolve()
    if not root.exists():
        return []
    entries = []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in (".csv", ".json"):
            continue
        if any(part in IGNORED_DIRS for part in file.relative_to(root).parts):
            continue
        if not any(token in file.stem.lower() for token in CANDIDATE_TOKENS):
            continue
        shared_meta = _find_json_metadata(file, root)
        for idx, record in _records(file):
            record = {str(k).strip(): v for k, v in record.items() if k}
            ok, reason, metrics = _metric_check(record)
            fields = shared_meta.copy()
            fields.update({key: value for key, value in record.items() if value is not None and value != ""})
            # Some legacy JSONs place the reproducible identity under 'params'.
            if isinstance(shared_meta.get("params"), dict):
                fields["params"] = {**shared_meta["params"], **record}
            signature = normalize_signature(fields)
            explicit_hash = fields.get("run_fingerprint") or fields.get("fingerprint")
            explicit_hash = explicit_hash if isinstance(explicit_hash, str) and len(explicit_hash) == 64 else None
            record_id = hashlib.sha256(
                f"{file.relative_to(root).as_posix()}:{idx}".encode("utf-8")
            ).hexdigest()[:20]
            entries.append({
                "legacy_id": record_id,
                "result_file": str(file),
                "result_index": idx,
                "metrics_valid": ok,
                "audit_reason": reason if not ok else ("complete_signature" if signature else "missing_signature"),
                "metrics": metrics,
                "signature": signature,
                "declared_fingerprint": explicit_hash,
                "historical_training_inputs_verified": False,
                "reuse_eligible": ok and signature is not None,
            })
    return entries


def match_legacy(
    entries: list[dict[str, Any]],
    params: dict[str, Any],
    digest: str,
) -> dict[str, Any] | None:
    """Explicit trust + full signature match only; no filename-based guessing."""
    signature = normalize_signature(params)
    if not signature:
        return None
    candidates = [
        entry for entry in entries
        if entry.get("reuse_eligible")
        and entry.get("signature") == signature
        and (not entry.get("declared_fingerprint") or entry["declared_fingerprint"] == digest)
        and Path(entry["result_file"]).is_file()
    ]
    # Ambiguous legacy rows cannot be reliably associated with one run.
    return candidates[0] if len(candidates) == 1 else None


def write_audit(entries: list[dict[str, Any]], results_root: Path, *, migrate: bool):
    out = results_root / "migration"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "audit.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "legacy_id", "result_file", "result_index", "metrics_valid", "audit_reason",
            "reuse_eligible", "historical_training_inputs_verified", "signature", "metrics", "declared_fingerprint",
        ])
        writer.writeheader()
        for e in entries:
            writer.writerow({**e, "signature": canonical_json(e.get("signature")), "metrics": canonical_json(e.get("metrics"))})
    counts = Counter(e["audit_reason"] for e in entries)
    summary = {
        "total_legacy_rows": len(entries),
        "valid_metrics": sum(e["metrics_valid"] for e in entries),
        "potentially_reusable_with_explicit_trust": sum(e["reuse_eligible"] for e in entries),
        "by_reason": dict(sorted(counts.items())),
        "historical_inputs_verified": 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if migrate:
        target = results_root / "registry" / "legacy_catalog.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"schema": "mlpud-legacy-v1", "entries": entries}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
