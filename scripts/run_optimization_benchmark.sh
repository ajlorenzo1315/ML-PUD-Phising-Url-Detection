#!/usr/bin/env bash

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

MODE="${MODE:-standard}"
JOBS="${JOBS:-4}"

mkdir -p results/logs

profiles=(
    conventional
    adaptive
    advanced
)

options=()

if [[ "$MODE" == "standard" ]]; then

    options+=(
        --trials 30
        --folds 3
        --scoring f1
        --seeds 42
    )

elif [[ "$MODE" == "full" ]]; then

    options+=(
        --trials 10 30 50 100
        --folds 3 5
        --scoring f1 f2 balanced_accuracy roc_auc average_precision mcc
        --seeds 42 123 2026
    )

else

    echo "[ERROR] Unknown mode: $MODE"
    exit 1

fi

failed=0

for profile in "${profiles[@]}"; do

    echo
    echo "[PROFILE] $profile"

    python -u scripts/benchmark_optimization.py \
        --dataset all \
        --cleaning all \
        --model-profile all \
        --optimization-profile "$profile" \
        --storage metrics_only \
        --allow-subsampling \
        --jobs "$JOBS" \
        "${options[@]}" \
        2>&1 | tee \
        "results/logs/optimization_${profile}_$(date +%Y%m%d_%H%M%S).log"

    status=${PIPESTATUS[0]}

    if [[ "$status" -eq 130 ]]; then
        exit 130
    fi

    if [[ "$status" -ne 0 ]]; then

        echo "[WARNING] Profile failed: $profile"

        failed=1

    fi

    python scripts/compare_optimization.py ||
        failed=1

done

exit "$failed"
