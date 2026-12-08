#!/usr/bin/env bash

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

JOBS="${JOBS:-4}"
MODE="${MODE:-standard}"

mkdir -p results/logs

profiles=(
    baseline
    character
    token
    hashing
    projection
    hybrid
)

extra_args=()

if [[ "$MODE" == "full" ]]; then

    extra_args+=(
        --full-grid
        --seeds 42 123 2026
    )

elif [[ "$MODE" != "standard" ]]; then

    echo "[ERROR] Unknown mode: $MODE"
    exit 1

fi

failed=0

for profile in "${profiles[@]}"; do

    echo
    echo "[PROFILE] $profile"

    python -u scripts/benchmark_representations.py \
        --dataset all \
        --cleaning all \
        --model-profile all \
        --representation-profile "$profile" \
        --storage metrics_only \
        --allow-subsampling \
        --jobs "$JOBS" \
        "${extra_args[@]}" \
        2>&1 | tee \
        "results/logs/representation_${profile}_$(date +%Y%m%d_%H%M%S).log"

    status=${PIPESTATUS[0]}

    if [[ "$status" -eq 130 ]]; then
        exit 130
    fi

    if [[ "$status" -ne 0 ]]; then

        echo "[WARNING] Profile failed: $profile"

        failed=1

    fi

    python scripts/compare_representations.py ||
        failed=1

done

exit "$failed"
