#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import cuml.accel' || { echo 'Install RAPIDS in a compatible separate environment: https://docs.rapids.ai/install/'; exit 1; }
python -m cuml.accel scripts/benchmark_ml.py "$@"
