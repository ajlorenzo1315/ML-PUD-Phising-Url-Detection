# ML-PUD — Auditing historical runs and resumable benchmark registry

This package is an **additive patch**, not a replacement for the existing
`scripts/benchmark_ml.py`. Copy the directories into the repository root.
The original benchmark has not been inspected here; do not assume its CLI
accepts any new flag before explicitly integrating it.

## Historical migration

```bash
python scripts/migrate_legacy_results.py --mode audit
python scripts/migrate_legacy_results.py --mode legacy
```

This inspects CSV/JSON files whose name contains a benchmark/metrics/results
keyword, including `metrics.csv` tables with multiple run rows. It never rewrites
original metrics. Reports:

- `results/migration/audit.csv`
- `results/migration/summary.json`
- `results/registry/legacy_catalog.json` (in `--mode legacy` only)

Each legacy row has `historical_training_inputs_verified: false`. Reuse eligibility
requires an identifiable metric and ALL SIX explicitly recorded dimensions:
`dataset`, `profile`, `cleaning`, `strategy`, `model`, `seed`. The absence of one
is **not** silently guessed. Any ambiguous historical signatures are rejected for
reuse. Old metrics are NOT reproducibility evidence merely because they exist.

## A single run using the registry

Create a run config, e.g. `results/run_config.json`:

```json
{
  "dataset": "hannousse", "profile": "baseline", "cleaning": "raw",
  "strategy": "S01", "model": "M00", "seed": 42,
  "test_size": 0.2, "val_size": 0.1, "n_jobs": 4,
  "storage": "metrics_only", "allow_subsampling": true
}
```

First create the exact split manifest and feature file used by that run. Then:

```bash
python scripts/benchmark_registry.py fingerprint \
  --config-json results/run_config.json \
  --manifest results/splits/S01/manifest.json \
  --features data/processed/hannousse/features.parquet \
  --dependency-file pyproject.toml
```

To checkpoint a run, the command following `--` **must generate exactly one run**
and its metrics file. Adapt the sample command to the CLI of your actual benchmark
(the example flags are only illustrative):

```bash
python scripts/benchmark_registry.py run \
  --config-json results/run_config.json \
  --manifest results/splits/S01/manifest.json \
  --features data/processed/hannousse/features.parquet \
  --dependency-file pyproject.toml \
  --metrics results/ml/hannousse/S01/M00/metrics.json \
  --trust-legacy \
  -- python scripts/benchmark_ml.py --dataset hannousse --strategies S01
```

**Important:** this illustrative command must not be used as-is if the inner
benchmark trains *more than one model*, or if the expected metrics file differs.
The registry checkpoints **one logical experiment per invocation**; it cannot
provide per-model resume when wrapping a multi-model batch. For integration into
the existing nested `dataset × profile × cleaning × strategy × model × seed` loop,
call `fingerprint`, `claim` and `finish` directly as below.

```python
from phishing.ml.legacy import match_legacy
from phishing.ml.registry import ExperimentRegistry, fingerprint

registry = ExperimentRegistry(ROOT / "results/registry/experiments.sqlite")
# Inside the innermost run loop:
run_params = {
    "dataset": dataset,
    "profile": profile,
    "cleaning": cleaning,
    "strategy": strategy,
    "model": model_id,
    "seed": seed,
    "storage": storage,
    "allow_subsampling": allow_subsampling,
    "n_jobs": n_jobs,
    "split_config": split_config,  # effective options, if available
}
digest, payload = fingerprint(
    ROOT,
    run_params,
    manifest=str(manifest_path.relative_to(ROOT)),
    features=[str(features_path.relative_to(ROOT))],
    code=["scripts/benchmark_ml.py", "src/phishing/ml"],
    dependency_files=["pyproject.toml"],
)
entry = match_legacy(legacy_entries, run_params, digest) if trust_legacy else None
result = registry.claim(
    digest,
    run_params,
    payload,
    force=force,
    legacy_match=entry,
    allow_legacy=trust_legacy,
)
if result != "execute":
    print(f"[SKIP] {result}: {digest[:16]}")
else:
    try:
        # existing train/evaluate/write-metrics logic; write metrics atomically
        train_and_evaluate_one_run(...)
        registry.finish(digest, metrics_path)
    except KeyboardInterrupt:
        registry.stop(digest, "interrupted", "KeyboardInterrupt")
        raise
    except Exception as exc:
        registry.stop(digest, "failed", repr(exc))
        raise
```

If `results/registry/legacy_catalog.json` was created, load its `entries` at
startup. `legacy_reused` should be shown separately from newly trained results
on any final comparison chart. Never publish trusted-legacy results as if they
had been retrained using the current source/datasets.

## Status and recovering interrupted process entries

```bash
python scripts/benchmark_registry.py status
python scripts/benchmark_registry.py recover --older-than-hours 24
```

Recovery is explicit; a running entry is **never stolen** automatically. Choose
a safe age threshold to avoid disrupting other workers. Interrupted and failed
entries are retried on subsequent calls. `--force` re-runs completed entries but
will not steal an active one.

## What the fingerprint covers

- Exact bytes of the split manifest and feature parquet files
- Selected Python code paths (including all their `.py` files)
- Optional lock/spec files (supply `--dependency-file`)
- Complete run config: dataset, feature profile, cleaning, split, model, seed,
  storage, subsampling, worker count and additional effective hyperparameters
- Python version and versions of key machine-learning libraries

Pass any additional data inputs or externally loaded model files as feature/input
entries (or extend the fingerprint implementation). For full reproducibility,
include the effective hyperparameters, model version and random seeds in the config.

## Setup and checks

```bash
python -m pip install pytest
PYTHONPATH=src python -m pytest -q tests/test_registry.py tests/test_legacy.py
ruff check src/phishing/ml scripts/migrate_legacy_results.py scripts/benchmark_registry.py tests/test_registry.py tests/test_legacy.py
ruff format src/phishing/ml scripts/migrate_legacy_results.py scripts/benchmark_registry.py tests/test_registry.py tests/test_legacy.py
```

## Scope and limitations

- Designed for a **local filesystem**. SQLite WAL supports independent workers,
  but SQLite databases on network mounts can be problematic.
- It does not create missing split files, feature files, dataset downloads,
  models, metrics or the final comparison plots.
- It does **not** modify the original benchmark parser, so options such as
  `--profile all --cleaning all --trust-legacy` must be integrated separately.
- The current `legacy_reused` row points to the original metrics FILE, not a
  filtered row; use the recorded `legacy_id` to locate the precise catalog row.
- It validates existence and non-emptiness of newly written metrics, but not
  detailed metric schema; add schema validation at the benchmark boundary.
- The wrapper's output-modification check relies on timestamp changes; directly
  integrating the registry inside the per-run training loop is preferred.

## Repository hygiene

Add to your existing `.gitignore` (do not replace your existing rules):

```gitignore
results/registry/*.sqlite
results/registry/*.sqlite-shm
results/registry/*.sqlite-wal
results/registry/legacy_catalog.json
results/migration/
```

The SQLite database is local experiment state, and the legacy catalog may contain
local absolute file paths. Keep only the schema, scripts, tests and sanitized
aggregate reports under version control. The original source result files are
never modified by the migration tool.
