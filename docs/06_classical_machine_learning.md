# 06 — Classical Machine Learning Benchmark

## Research Objective

This stage evaluates classical machine learning algorithms for phishing URL detection under multiple
experimental splitting strategies.

The objective is to compare predictive performance, generalization, computational efficiency and
operational detection characteristics.

## Model Families

The benchmark includes a dummy baseline and fifteen classification algorithms covering linear
models, probabilistic classifiers, decision trees, bagging, boosting, nearest neighbors and support
vector machines.

## Experimental Inputs

All models consume the standardized URL-v1 feature representation.

Experimental partition manifests generated during the preceding stage define the exact training,
validation and testing samples.

## Preprocessing

Model-specific preprocessing is implemented through Scikit-learn pipelines.

Feature scaling is fitted exclusively on training samples.

Classification labels, dataset identifiers, URL hashes and domain metadata are excluded from
predictive features.

## Evaluation Metrics

The benchmark evaluates accuracy, balanced accuracy, precision, recall, F1-score, F2-score,
specificity, Matthews correlation coefficient, ROC-AUC and average precision.

False-positive and false-negative rates are reported separately.

Detection performance at a false-positive rate of 1% is also evaluated.

## Operating Thresholds

Two classification policies are considered:

- Default classifier decision thresholds.
- Validation-selected thresholds targeting a false-positive rate of 1%.

Threshold selection is performed using validation data only.

The corresponding operating threshold is subsequently evaluated on the test partition.

## Computational Efficiency

Each experiment records training time, batch inference time, average inference latency, prediction
throughput and serialized model size.

Resource-intensive models may require explicit training subsampling.

Subsampled experiments are identified and must be compared separately from full-data experiments.

## Experimental Comparison

The benchmark compares model performance across different datasets, holdout methods,
cross-validation strategies, temporal evaluation and external dataset evaluation.

Results obtained under incompatible experimental protocols are not directly pooled.

## Reproducibility

Model hyperparameters, random seeds and experiment identifiers are recorded in structured JSON
reports.

Trained preprocessing pipelines and classifiers are serialized for future inference experiments.

## Execution

```bash
python scripts/train_ml.py --experiment EXPERIMENT_ID --model M01

python scripts/benchmark_ml.py --dataset hannousse --profile baseline

python scripts/compare_models.py

---

# all


for policy in raw conflict_free deduplicated; do

    python scripts/benchmark_ml.py \
        --dataset all \
        --strategies S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 S11 S12 S13 S14 S15 S16 S17 S18 \
        --profile all \
        --cleaning "$policy" \
        --jobs 4 \
        --allow-subsampling

done

python scripts/compare_models.py

---

MODE=full JOBS="$(nproc)" bash scripts/run_full_benchmark.sh

```

## Limitations

The initial hyperparameters are predefined baseline configurations rather than optimized model
settings.

The URL-v1 representation does not incorporate dynamic HTML content or external reputation
information.

Batch inference latency does not represent end-to-end single-URL classification latency.

The effects of dataset contamination, distribution shift and model hyperparameter optimization
require further controlled experiments.
