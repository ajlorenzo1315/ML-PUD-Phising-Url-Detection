# ==================================================
# PHASE 9 — TRAIN ALL CLASSICAL MODELS
# ==================================================

echo "[PHASE 9] Persistent ML benchmark"

for seed in "${SEEDS[@]}"; do

    run_command \
        python -u scripts/benchmark_ml.py \
        --dataset all \
        --cleaning all \
        --profile all \
        --seed "$seed" \
        --jobs "$JOBS" \
        --storage metrics_only \
        --allow-subsampling

done

run_command python scripts/compare_models.py
