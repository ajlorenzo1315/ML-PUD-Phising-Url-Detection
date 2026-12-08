#!/usr/bin/env python3
"""Audit and optionally catalog historic run results (never rewrite originals)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from phishing.ml.legacy import scan, write_audit  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("audit", "legacy"), default="audit")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    entries = scan(args.results_dir)
    summary = write_audit(entries, args.results_dir, migrate=args.mode == "legacy")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("The historical training inputs are NOT independently verified.")


if __name__ == "__main__":
    main()
