#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f scripts/run_thursday.sh ]]; then cd "$(dirname "${BASH_SOURCE[0]}")/.."; fi
[[ -f scripts/run_thursday.sh && -f scripts/select_thursday_strategies.py ]] || { echo 'Install both files in scripts/'; exit 2; }
export CPU_JOBS=8 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ -f .venv/bin/activate && -z ${VIRTUAL_ENV:-} ]]; then source .venv/bin/activate; fi
OUT=$(realpath -m "${OUT:-results/thursday_top3_8jobs}")
FOCUS=${FOCUS:-hannousse}; DEVICE=${DEVICE:-cuda}; ADVANCED=${ADVANCED:-1}
mkdir -p "$OUT"
exec 9>"$OUT/auto.lock"; flock -n 9 || exit 2
exec > >(tee -a "$OUT/auto.log") 2>&1
phase() {
  local dest=$1 tag=$2 rc=0; shift 2
  printf '\n[%s] %s\n' "$(date -Is)" "$tag"
  bash scripts/run_thursday.sh --output "$dest" --jobs 8 --focus "$FOCUS" --device "$DEVICE" "$@" || rc=$?
  if (( rc == 130 || rc == 143 )); then exit "$rc"; fi
  printf '%s\t%s\t%s\n' "$(date -Is)" "$tag" "$rc" >> "$OUT/auto_status.tsv"
  if [[ -d "$dest/evidence" ]]; then mkdir -p "$dest/snapshots/$tag"; cp -a "$dest/evidence/." "$dest/snapshots/$tag/"; fi
  return "$rc"
}
# Freeze the ranking from phase one; subsequent model runs cannot change it.
if [[ ! -s "$OUT/selected_refs.txt" ]]; then
  phase "$OUT" strategies --phase strategies --strategies all --hours "${STRATEGY_HOURS:-3}"
  python scripts/select_thursday_strategies.py --input "$OUT/evidence/all_completed_runs.csv" --output "$OUT/selection" --focus "$FOCUS" > "$OUT/selected_refs.tmp"
  mv "$OUT/selected_refs.tmp" "$OUT/selected_refs.txt"
fi
mapfile -t refs < "$OUT/selected_refs.txt"
(( ${#refs[@]} >= 1 && ${#refs[@]} <= 3 )) || exit 2
for ref in "${refs[@]}"; do case "$ref" in S01|S02|S03|S04|S05|S06|S13|S15) ;; *) exit 2;; esac; done
printf 'Selected: %s\n' "${refs[*]}"
# One shared pilot registry and cohort; independent reports and demo candidates.
# Run the highest-ranked reference first, ensuring a demo before later studies.
for ref in "${refs[@]}"; do
  dest="$OUT/$ref"; mkdir -p "$dest"
  for name in pilot pilot_cohort feature_cache; do
    mkdir -p "$OUT/$name"
    if [[ ! -e "$dest/$name" && ! -L "$dest/$name" ]]; then ln -s "$OUT/$name" "$dest/$name"; fi
    [[ $(realpath "$dest/$name") == "$OUT/$name" ]] || { echo "Conflicting path $dest/$name"; exit 2; }
  done
  phase "$dest" "models_$ref" --phase models --reference "$ref" --hours "${MODEL_HOURS:-3}" || continue
  phase "$dest" "techniques_$ref" --phase techniques --reference "$ref" --hours "${TECHNIQUE_HOURS:-2}" || true
  phase "$dest" "final_$ref" --phase final --reference "$ref" --hours "${FINAL_HOURS:-1}" || true
  phase "$dest" "demo_$ref" --phase demo || true
done
# Advanced comparison on primary reference only, to avoid repeating costly LLMs.
if [[ "$ADVANCED" == 1 ]]; then
  ref=${refs[0]}
  phase "$OUT/$ref" "advanced_$ref" --phase advanced --reference "$ref" --advanced --llm --hours "${ADVANCED_HOURS:-4}" || true
fi
printf 'Primary reference: %s\nReports: %s/selection and %s/<strategy>/evidence\n' "${refs[0]}" "$OUT" "$OUT"
