# 06.1 — Persistent Benchmark Execution and Resource Management

## Objective

The objective of this stage is to support large-scale, reproducible machine learning experiments
without unnecessarily repeating previously completed training runs.

The execution engine provides persistent experiment registration, automatic recovery, configurable
artifact storage and computational resource monitoring.

## Experiment Identity

Each experiment is identified using a SHA-256 fingerprint derived from:

- Experimental partition manifest.
- Input feature matrices.
- Classification model and hyperparameters.
- Random seed.
- Training configuration.
- Source code.
- Dependency versions.
- Artifact storage configuration.

Changes to these components generate a new experimental identity.

## Persistent Experiment Registry

SQLite is used to maintain the execution state of individual experiments.

Supported states include pending, running, completed, failed and interrupted.

Completed experiments are skipped when their stored identity and required artifacts remain valid.

Interrupted experiments can be retried during subsequent executions.

## Checkpointing

Checkpointing is implemented at the experiment level.

Successfully completed model runs are preserved between executions.

Individual model optimization states are not resumed unless the underlying training algorithm
explicitly supports this functionality.

## Resource Monitoring

The execution engine records:

- Total execution time.
- Observed peak resident memory consumption.
- Average resident memory consumption.
- Initial memory usage.
- System-wide CPU utilization.

Memory and CPU measurements are obtained through periodic sampling.

## Artifact Storage

Three artifact storage configurations are supported:

- Metrics only.
- Research mode with sample-level predictions.
- Full mode with predictions and serialized trained models.

Metrics-only execution is recommended for large experimental grids.

## Execution

```bash
python scripts/benchmark_ml.py \
    --dataset all \
    --profile all \
    --cleaning all \
    --storage metrics_only \
    --allow-subsampling
```

## Monitoring

```bash
python scripts/benchmark_status.py

python scripts/benchmark_status.py --status failed
```

## Limitations

The execution registry is designed for sequential benchmark execution under Linux and WSL.

Experiment-level recovery does not guarantee recovery of interrupted model optimization.

Resource measurements are sampled estimates rather than exact hardware-level measurements.

Experimental results generated under different configurations must be analyzed separately.
