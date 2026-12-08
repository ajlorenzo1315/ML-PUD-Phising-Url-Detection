#!/usr/bin/env bash

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

export PYTHONUNBUFFERED=1

JOBS="${JOBS:-4}"
MODE="${MODE:-full}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"

LOG_DIR="results/logs/${RUN_ID}"

mkdir -p "$LOG_DIR"

exec > >(tee -a "$LOG_DIR/benchmark.log") 2>&1

FAILURES="$LOG_DIR/failures.log"

touch "$FAILURES"

DATASETS=(
    hannousse
    phiusiil
    legitphish
    compphish
    phreshphish
)

ALL_DATASETS=(
    "${DATASETS[@]}"
    combined
)

POLICIES=(
    raw
    conflict_free
    deduplicated
)

HOLDOUT_STRATEGIES=(
    S01 S02 S03 S04 S05 S06
)

CV_STRATEGIES=(
    S07 S08 S09 S10
)

STRATEGIES=(
    S01 S02 S03 S04 S05 S06
    S07 S08 S09 S10 S11 S12
    S13 S14 S15 S16 S17 S18
)

SEEDS=(42 123 2026)

FOLDS=(3 5 10)

RATIOS=(
    "0.50 0.25 0.25"
    "0.60 0.20 0.20"
    "0.70 0.15 0.15"
    "0.80 0.10 0.10"
    "0.90 0.05 0.05"
)

if [[ "$MODE" == "standard" ]]; then

    SEEDS=(42)
    FOLDS=(5)
    RATIOS=("0.70 0.15 0.15")

elif [[ "$MODE" != "full" ]]; then

    echo "[ERROR] Unknown MODE: $MODE"
    exit 1

fi

run_command() {

    echo
    echo "=================================================="
    echo "[DATE] $(date)"
    echo "[COMMAND] $*"
    echo "=================================================="

    if "$@"; then

        echo "[SUCCESS] $*"

    else

        local status=$?

        echo "[FAILED] Exit code: $status"

        printf '%s | Exit=%s | %s\n' \
            "$(date)" \
            "$status" \
            "$*" >>"$FAILURES"

    fi

}

echo "=================================================="
echo "ML-PUD FULL EXPERIMENTAL BENCHMARK"
echo "=================================================="
echo "Run ID: $RUN_ID"
echo "Mode: $MODE"
echo "CPU jobs: $JOBS"
echo "Started: $(date)"

# ==================================================
# PHASE 1 — HOLDOUT STRATEGIES
# ==================================================

echo
echo "[PHASE 1] Holdout split generation"

for policy in "${POLICIES[@]}"; do

    for dataset in "${ALL_DATASETS[@]}"; do

        for strategy in "${HOLDOUT_STRATEGIES[@]}"; do

            for seed in "${SEEDS[@]}"; do

                for ratio in "${RATIOS[@]}"; do

                    read -r train validation test <<<"$ratio"

                    run_command \
                        python scripts/create_splits.py \
                        --dataset "$dataset" \
                        --strategy "$strategy" \
                        --cleaning "$policy" \
                        --seed "$seed" \
                        --ratios "$train" "$validation" "$test" \
                        --feature-shift

                done

            done

        done

    done

done

# ==================================================
# PHASE 2 — CROSS VALIDATION
# ==================================================

echo
echo "[PHASE 2] Cross-validation"

for policy in "${POLICIES[@]}"; do

    for dataset in "${ALL_DATASETS[@]}"; do

        for strategy in "${CV_STRATEGIES[@]}"; do

            for folds in "${FOLDS[@]}"; do

                for seed in "${SEEDS[@]}"; do

                    run_command \
                        python scripts/create_splits.py \
                        --dataset "$dataset" \
                        --strategy "$strategy" \
                        --cleaning "$policy" \
                        --seed "$seed" \
                        --folds "$folds" \
                        --feature-shift

                done

            done

        done

    done

done

# ==================================================
# PHASE 3 — REPEATED HOLDOUT
# ==================================================

echo
echo "[PHASE 3] Repeated holdout"

for policy in "${POLICIES[@]}"; do

    for dataset in "${ALL_DATASETS[@]}"; do

        for strategy in S11 S12; do

            for ratio in "${RATIOS[@]}"; do

                read -r train validation test <<<"$ratio"

                run_command \
                    python scripts/create_splits.py \
                    --dataset "$dataset" \
                    --strategy "$strategy" \
                    --cleaning "$policy" \
                    --ratios "$train" "$validation" "$test" \
                    --feature-shift

            done

        done

    done

done

# ==================================================
# PHASE 4 — TEMPORAL STRATEGIES
# ==================================================

echo
echo "[PHASE 4] Temporal evaluation"

for strategy in S13 S15; do

    for ratio in "${RATIOS[@]}"; do

        read -r train validation test <<<"$ratio"

        run_command \
            python scripts/create_splits.py \
            --dataset phreshphish \
            --strategy "$strategy" \
            --cleaning raw \
            --ratios "$train" "$validation" "$test" \
            --feature-shift

    done

done

run_command \
    python scripts/create_splits.py \
    --dataset phreshphish \
    --strategy S14 \
    --cleaning raw \
    --feature-shift

# ==================================================
# PHASE 5 — OFFICIAL BENCHMARK
# ==================================================

echo
echo "[PHASE 5] Official benchmark"

for seed in "${SEEDS[@]}"; do

    run_command \
        python scripts/create_splits.py \
        --dataset phreshphish \
        --strategy S16 \
        --cleaning raw \
        --seed "$seed" \
        --allow-domain-overlap \
        --feature-shift

    run_command \
        python scripts/create_splits.py \
        --dataset phreshphish \
        --strategy S16 \
        --cleaning deduplicated \
        --seed "$seed" \
        --feature-shift

done

# ==================================================
# PHASE 6 — CROSS-DATASET
# ==================================================

echo
echo "[PHASE 6] Cross-dataset evaluation"

for policy in "${POLICIES[@]}"; do

    for source in "${DATASETS[@]}"; do

        for target in "${DATASETS[@]}"; do

            [[ "$source" == "$target" ]] && continue

            for seed in "${SEEDS[@]}"; do

                for overlap in independent allowed; do

                    extra_args=()

                    if [[ "$overlap" == "allowed" ]]; then
                        extra_args+=(--allow-domain-overlap)
                    fi

                    run_command \
                        python scripts/create_splits.py \
                        --dataset "$source" \
                        --target "$target" \
                        --strategy S17 \
                        --cleaning "$policy" \
                        --seed "$seed" \
                        --feature-shift \
                        "${extra_args[@]}"

                done

            done

        done

    done

done

# ==================================================
# PHASE 7 — LEAVE-ONE-DATASET-OUT
# ==================================================

echo
echo "[PHASE 7] Leave-one-dataset-out"

for policy in "${POLICIES[@]}"; do

    for target in "${DATASETS[@]}"; do

        for seed in "${SEEDS[@]}"; do

            for overlap in independent allowed; do

                extra_args=()

                if [[ "$overlap" == "allowed" ]]; then
                    extra_args+=(--allow-domain-overlap)
                fi

                run_command \
                    python scripts/create_splits.py \
                    --dataset combined \
                    --target "$target" \
                    --strategy S18 \
                    --cleaning "$policy" \
                    --seed "$seed" \
                    --feature-shift \
                    "${extra_args[@]}"

            done

        done

    done

done

# ==================================================
# PHASE 8 — SPLIT VALIDATION
# ==================================================

echo
echo "[PHASE 8] Validate experimental splits"

if ! python scripts/validate_splits.py; then

    echo "[ERROR] Invalid experimental partitions"
    echo "[STOP] Training cancelled for safety"

    exit 1

fi

run_command python scripts/compare_splits.py

# ==================================================
# PHASE 9 — TRAIN ALL CLASSICAL MODELS
# ==================================================

echo
echo "[PHASE 9] Train all classical ML models"

for policy in "${POLICIES[@]}"; do

    echo
    echo "=================================================="
    echo "[CLEANING POLICY] $policy"
    echo "=================================================="

    for seed in "${SEEDS[@]}"; do

        run_command \
            python scripts/benchmark_ml.py \
            --dataset all \
            --strategies "${STRATEGIES[@]}" \
            --profile all \
            --cleaning "$policy" \
            --seed "$seed" \
            --jobs "$JOBS" \
            --allow-subsampling

    done

    # Update comparison after every cleaning policy.
    run_command python scripts/compare_models.py

done

# ==================================================
# PHASE 10 — FINAL REPORT
# ==================================================

echo
echo "[PHASE 10] Final comparison"

run_command python scripts/compare_splits.py
run_command python scripts/compare_models.py

echo
echo "=================================================="
echo "BENCHMARK FINISHED"
echo "=================================================="

echo "Finished: $(date)"

echo
echo "[GENERATED MANIFESTS]"

find data/processed/splits \
    -name manifest.parquet | wc -l

echo
echo "[COMPLETED MODEL RUNS]"

find results/ml \
    -name metrics.json | wc -l

echo
echo "[SPLIT REPORTS]"

find results/splits \
    -name summary.json | wc -l

echo
echo "[FAILED COMMANDS]"

wc -l <"$FAILURES"

echo
echo "Logs: $LOG_DIR"

if [[ -s "$FAILURES" ]]; then

    echo "[WARNING] Some experiments failed"

    cat "$FAILURES"

    exit 1

fi

echo "[SUCCESS] All commands completed"
