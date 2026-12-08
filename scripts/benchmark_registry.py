#!/usr/bin/env python3
"""Checkpoint one benchmark run with SQLite and optional trusted legacy reuse.

The command after '--' MUST execute exactly one model/split/profile/cleaning run
and write the metrics path specified by --metrics. Never wrap a whole batch as
if this offered per-run resume.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishing.ml.legacy import match_legacy  # noqa: E402
from phishing.ml.registry import ExperimentRegistry, fingerprint  # noqa: E402


def parser_factory():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "fingerprint", "status", "recover"))
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--config-json", type=Path, help="Run's complete effective config (JSON object)")
    parser.add_argument("--manifest", help="Partition manifest file, relative to --repo")
    parser.add_argument("--features", action="append", default=[], help="Run input features (repeatable)")
    parser.add_argument("--code", action="append", default=[], help="Python code file/directory (repeatable)")
    parser.add_argument("--dependency-file", action="append", default=[], help="Lock/spec file (repeatable)")
    parser.add_argument("--metrics", type=Path, help="Expected output metrics CSV/JSON (one experiment)")
    parser.add_argument("--trust-legacy", action="store_true", help="Reuse an explicitly matching legacy run")
    parser.add_argument("--legacy-catalog", type=Path)
    parser.add_argument("--force", action="store_true", help="Re-run completed experiments")
    parser.add_argument("--older-than-hours", type=float, default=24.0)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        boundary = argv.index("--")
        command = argv[boundary + 1:]
        argv = argv[:boundary]
    else:
        command = []
    args = parser_factory().parse_args(argv)
    root = args.repo.resolve()
    db_path = args.registry or root / "results/registry/experiments.sqlite"
    registry = ExperimentRegistry(db_path)
    if args.action == "status":
        print(json.dumps(registry.summary(), indent=2))
        return 0
    if args.action == "recover":
        if args.older_than_hours < 0:
            raise ValueError("--older-than-hours must be nonnegative")
        print(f"Marked interrupted: {registry.recover(older_than_hours=args.older_than_hours)}")
        return 0
    if not args.config_json:
        raise ValueError("--config-json is required")
    if not args.manifest or not args.features:
        raise ValueError("--manifest and at least one --features are required for an auditable fingerprint")
    if not args.code:
        args.code = ["scripts/benchmark_ml.py", "src/phishing/ml"]
    with args.config_json.open(encoding="utf-8") as handle:
        params = json.load(handle)
    if not isinstance(params, dict):
        raise ValueError("Run config must be a JSON object")
    digest, payload = fingerprint(
        root, params, manifest=args.manifest, features=args.features,
        code=args.code, dependency_files=args.dependency_file,
    )
    if args.action == "fingerprint":
        print(json.dumps({"fingerprint": digest, "payload": payload}, indent=2, ensure_ascii=False))
        return 0
    if not args.metrics:
        raise ValueError("--metrics is required for run")
    output = args.metrics if args.metrics.is_absolute() else root / args.metrics
    if not command:
        raise ValueError("Command required after '--' for run")
    legacy_match = None
    if args.trust_legacy:
        catalog = args.legacy_catalog or root / "results/registry/legacy_catalog.json"
        if catalog.is_file():
            entries = json.loads(catalog.read_text(encoding="utf-8")).get("entries", [])
            legacy_match = match_legacy(entries, params, digest)
    action = registry.claim(
        digest, params, payload, force=args.force,
        legacy_match=legacy_match, allow_legacy=args.trust_legacy,
    )
    print(f"[REGISTRY] {action}: {digest[:16]}", flush=True)
    if action in ("skip_completed", "skip_legacy"):
        return 0
    if action == "busy":
        return 3
    try:
        # Avoid accepting a stale pre-existing output after a subprocess that wrote nothing.
        previous_mtime = output.stat().st_mtime_ns if output.exists() else None
        result = subprocess.run(command, cwd=root, check=False)
        if result.returncode:
            registry.stop(digest, "failed", f"Exit code {result.returncode}")
            return result.returncode
        if previous_mtime is not None and output.exists() and output.stat().st_mtime_ns == previous_mtime:
            registry.stop(digest, "failed", "Metrics file not updated")
            print("[ERROR] Metrics output unchanged; not marking completed", file=sys.stderr)
            return 4
        registry.finish(digest, output)
        print(f"[REGISTRY] completed: {digest[:16]}", flush=True)
        return 0
    except KeyboardInterrupt:
        registry.stop(digest, "interrupted", "KeyboardInterrupt")
        return 130
    except BaseException as exc:
        registry.stop(digest, "failed", repr(exc))
        raise


if __name__ == "__main__":
    sys.exit(main())
