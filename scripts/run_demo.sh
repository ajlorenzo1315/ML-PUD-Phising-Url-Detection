#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/prepare_data.py --demo --samples 600
python scripts/run_full_benchmark.py --campaign smoke --dataset synthetic --output results/demo
python scripts/analyze_benchmark.py --input results/demo --output results/demo_analysis --kind synthetic
