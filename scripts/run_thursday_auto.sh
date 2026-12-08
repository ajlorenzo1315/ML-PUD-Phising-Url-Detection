#!/usr/bin/env bash
# Place in the repository root or scripts/. Run from the repository root.
set -euo pipefail
if [[ ! -f scripts/run_thursday.sh ]]; then
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
fi
[[ -f scripts/run_thursday.sh ]] || { echo 'Run from ML-PUD repository root'; exit 2; }
export CPU_JOBS=8 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -f .venv/bin/activate && -z ${VIRTUAL_ENV:-} ]]; then source .venv/bin/activate; fi
OUT=${OUT:-results/thursday_auto_8jobs}
FOCUS=${FOCUS:-hannousse}
DEVICE=${DEVICE:-cuda}
EXTRA_REFS=${EXTRA_REFS-S05 S03}
ADVANCED=${ADVANCED:-0}
mkdir -p "$OUT/snapshots" "$OUT/cv_s10/logs"
exec 9>"$OUT/auto.lock"
flock -n 9 || { echo 'Campaign already running'; exit 2; }
exec > >(tee -a "$OUT/auto.log") 2>&1
common=(--output "$OUT" --jobs 8 --focus "$FOCUS" --device "$DEVICE")
phase() {
  local tag=$1; shift
  printf '\n[%s] %s\n' "$(date -Is)" "$tag"
  local rc=0
  bash scripts/run_thursday.sh "${common[@]}" "$@" || rc=$?
  printf '%s\t%s\t%s\n' "$(date -Is)" "$tag" "$rc" >> "$OUT/auto_status.tsv"
  if [[ -d "$OUT/evidence" ]]; then mkdir -p "$OUT/snapshots/$tag"; cp -a "$OUT/evidence/." "$OUT/snapshots/$tag/"; fi
  return "$rc"
}
# Fail fast on preparation/configuration error, rather than running invalid phases.
phase strategies --phase strategies --strategies all --hours "${STRATEGY_HOURS:-3}"
phase models_S06 --phase models --reference S06 --hours "${MODEL_HOURS:-4}"
phase models_S02 --phase models --reference S02 --hours "${MODEL_HOURS:-4}" || true
# Prioritize the final demonstration before optional studies.
phase techniques_S06 --phase techniques --reference S06 --hours "${TECHNIQUE_HOURS:-3}" || true
phase final_S06 --phase final --reference S06 --hours "${FINAL_HOURS:-2}" || true
# S10 is a CV strategy, not an accepted --reference. Evaluate all original models
# with a separate registry and the same pilot data and hyperparameters.
cv="$OUT/cv_s10"
mapfile -t models < <(python -c 'import json; print("\n".join(json.load(open("configs/thursday.json"))["model_order"]))')
[[ ${#models[@]} -gt 0 ]] || exit 2
cv_end=$((SECONDS + ${CV_HOURS:-4} * 3600))
gpu=(); [[ "$DEVICE" != cuda ]] || gpu=(--gpu-trees)
for model in "${models[@]}"; do
  left=$((cv_end - SECONDS)); (( left > 0 )) || break
  limit=${CV_TASK_SECONDS:-420}; (( left >= limit )) || limit=$left
  rc=0
  PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" timeout -k 15s "${limit}s" python -u scripts/benchmark_ml.py \
    --input-dir "$OUT/pilot_cohort/data" --feature-cache-dir "$OUT/feature_cache" \
    --output "$cv" --dataset "$FOCUS" --strategies S10 --models "$model" \
    --cleaning deduplicated --seeds 42 --sampling-seeds 42 --outer-folds 3 \
    --ratios 70-15-15 --jobs 8 --device "$DEVICE" --epochs 1 --pretrained-batch 4 \
    --pretrained-length 128 --prompt-batch 1 --folds 3 --trials 3 --timeout 180 \
    --max-train 0 --storage research --vocabulary-sizes 5000 --svd-components 64 \
    --hashing-dimensions 4096 --k 10 --recover-dead "${gpu[@]}" \
    > "$cv/logs/${model}_$(date +%s).log" 2>&1 || rc=$?
  printf '%s\tS10_%s\t%s\n' "$(date -Is)" "$model" "$rc" | tee -a "$OUT/auto_status.tsv"
done
if [[ -f "$cv/experiments.sqlite" ]]; then
  PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python scripts/analyze_benchmark.py --input "$cv" --output "$cv/analysis" --kind real || echo 'S10 analysis failed; inspect logs.'
fi
for ref in $EXTRA_REFS; do
  case "$ref" in S01|S03|S04|S05|S13|S15) ;; *) echo "Unsupported extra reference: $ref"; continue;; esac
  phase "models_$ref" --phase models --reference "$ref" --hours "${EXTRA_HOURS:-2}" || true
done
if [[ "$ADVANCED" == 1 ]]; then
  phase advanced_S06 --phase advanced --reference S06 --advanced --llm --hours "${ADVANCED_HOURS:-4}" || true
fi
phase demo --phase demo || true
printf '\nFinished. Reports: %s/snapshots; S10: %s/analysis\n' "$OUT" "$cv"
