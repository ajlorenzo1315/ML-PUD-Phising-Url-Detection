#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f .venv/bin/activate && -z ${VIRTUAL_ENV:-} ]]; then source .venv/bin/activate; fi
out=${EVIDENCE_OUTPUT:-results/evidence_all}
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
# One GPU campaign at a time; all applicable protocols, no global data cap.
args=(--mode standard --dataset all --strategies all --seeds 42 123 2026 --epochs 10 --jobs "${CPU_JOBS:-8}" --pretrained-batch 4 --prompt-batch 1 --max-train 0 --max-runs-per-stage 0 --storage research --output "$out")
if [[ ${1:-} == --factorial ]]; then args+=(--exhaustive); shift; fi
if [[ ${1:-} == --full ]]; then args+=(--mode full); shift; fi
set +e
bash scripts/run_ultimate.sh "${args[@]}" "$@" 2>&1 | tee -a "$out/execution.log"
status=${PIPESTATUS[0]}
set -e
python scripts/build_evidence.py --input "$out" --output "$out/evidence" || exit 1
exit "$status"
