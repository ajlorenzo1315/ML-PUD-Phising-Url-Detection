# ML-PUD — Phishing URL Detection

**Version 0.3.0 — canonical experimental catalog**

Offline research and demonstration framework for evaluating phishing URL detection. It reuses the supplied project, fixes conflicting model/split catalogs, and provides one campaign runner for classical ML, feature selection, NLP, deep learning, pretrained Transformers, causal LLMs and retrieval-augmented classification.

## Quick start (Linux/WSL)

Use Python 3.10+ (3.11/3.12 recommended). Create a virtual environment if necessary. Install the CUDA-enabled PyTorch build suitable for your driver using the official PyTorch installation instructions before installing the remaining dependencies if GPU support is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gpu,dev,explain]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

### 1. Smoke test with generated offline data

```bash
bash scripts/run_demo.sh
```

The synthetic dataset is not a real phishing benchmark; these results only establish that the pipeline runs. Output: `results/demo/analysis/`.

### 2. Run the entire staged benchmark using your downloaded datasets and GPU

```bash
bash scripts/run_all.sh --device cuda --download-weights --jobs 4
```

No phishing website is visited and no dataset is downloaded by the main runner. The explicit `--download-weights` flag downloads trusted-model checkpoint files from Hugging Face. For fully offline operation after installing dependencies, supply local checkpoint directories instead:

```bash
bash scripts/run_all.sh --device cuda \
  --encoder-checkpoint /path/to/distilbert \
  --llm-checkpoint /path/to/qwen \
  --jobs 4
```

All classical models run on CPU by default. `--gpu-trees` additionally requests CUDA XGBoost and CatBoost (compatible builds required). The byte-based neural and pretrained models use the selected device. CUDA is checked before running. For no-GPU operation use `--device cpu`; to explicitly omit pretrained checkpoints use `--skip-pretrained`.

### 3. Plan the full grid or run a subset

```bash
bash scripts/run_all.sh --mode full --device cuda --dry-run
bash scripts/run_all.sh --mode full --device cuda --download-weights --jobs 4
bash scripts/run_all.sh --device cuda --download-weights \
  --stages baseline_all_models --strategies S02 S06 --max-runs-per-stage 10
```

Standard mode covers all model families, sources, cleaning profiles and compatible S01–S18 baseline protocols. Other dimensions are studied in controlled campaigns on S02/S06 by default. Full mode expands the campaigns to all protocols, three seeds, five holdout ratios, 3/5/10 outer folds, representation grids and optimization objectives/budgets. `--factorial` adds the enormous joint classical grid; use `--dry-run` first. Unsupported combinations and insufficient samples are not silently replaced with another protocol. Computationally expensive runs may take a very long time; default KNN/RBF-SVM caps are explicitly recorded, and `--max-train N` can cap other models (without capping evaluation sets). `--max-runs-per-stage` limits attempted runs, not the complete grid size. Repeat exactly the same command to resume completed matching fingerprints.

## Data layout

The main runner first reuses `data/interim/<dataset>/standardized.parquet` if present, otherwise `data/interim/<dataset>.csv`, otherwise the raw files configured in `configs/datasets.json`. The archive contains no real raw datasets. A missing requested source stops the run unless `--allow-partial-data` is passed explicitly. `all` never uses `synthetic.csv`. Known raw files:

| Dataset | Relative file under data/raw | Label conversion to 0 legitimate, 1 phishing |
|---|---|---|
| Hannousse | hannousse/dataset_B_05_2020.csv | legitimate→0, phishing→1 |
| PhiUSIIL | phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv | 1→0, 0→1 |
| LegitPhish | legitphish/url_features_extracted1.csv | 1→0, 0→1 |
| CompPhish | compphish/Mapping_File.xlsx | 0→0, 1→1 |
| PhreshPhish | phreshphish/train_full.csv + test_full.csv | benign→0, phish→1 |

Unknown labels are rejected rather than guessed. Verify the mapping for the exact downloaded version. PhreshPhish official test rows are never used as training rows. No HTML is executed, downloaded or visited. The raw/interim/processed data and model weights must not be committed.

## Canonical experiment dimensions

- M00–M19: original M00–M15 plus Gradient Boosting, Bagging, Ridge and sklearn MLP. **M00 is Dummy; M05 is Random Forest.** The conflicting historical GPU catalog is not reused as equivalent.
- S01–S18: original split definitions from `configs/experiments.json`, including URL/hostname/domain grouping, CV, repeated splits, chronology, official, external and LODO. **S06 is stratified domain-grouped holdout; S16 is official; S17/S18 are external.**
- Three cleaning policies (`raw`, `conflict_free`, `deduplicated`), with causal training-only cleanup for temporal, official and external protocols.
- F00–F26: feature ablation, statistical, wrapper, embedded and projection methods (82 configurations with all K values).
- R01–R20: 38 handcrafted features, count, binary, TF-IDF, hashing, SVD, hybrids (139 requested grid configurations in full mode).
- H00–H10: baseline, manual, grid/random, halving, GP, TPE, CMA-ES, multiobjective and Hyperband; compatibility restrictions apply.
- L00–L26, P00–P13: nested learning-curve sizes and sampling strategies.
- B00–B19: weights, resampling, ensemble alternatives, threshold optimization and prior-shift simulation.
- N00–N06: seven classical NLP classifiers. D00–D04: CNN, BiGRU, Transformer, BiLSTM, character MLP. T00/T01: frozen encoder/head and LoRA. G00/G01: frozen causal LM/head and LoRA. Q00–Q03: retrieval classifier and constrained LLM zero-shot, few-shot and retrieval-augmented label scoring.
- XAI: validation permutation importance, optional SHAP and LIME, and case-invariance diagnostics. No active testing of real websites.

## Evidence and monitoring

```bash
python scripts/benchmark_status.py --output results/benchmark_gpu
python scripts/benchmark_status.py --output results/benchmark_gpu --status failed
python scripts/analyze_benchmark.py --input results/benchmark_gpu \
  --output results/benchmark_gpu/analysis --kind real
```

Each completed model run has a fingerprint, effective configuration and metrics. The SQLite registry prevents repeating completed matching runs; `--recover-dead` conservatively reclaims dead local workers. Training-level checkpoints do not resume an interrupted model fit or Optuna trial. Logs and aggregate tables are separated from individual artifacts. In `metrics_only` mode models and individual predictions are omitted. `--storage research` saves test predictions and split membership; `--storage full` also saves models. Only load locally trusted serialized model files. The diagnostics campaign measures serialized size for its runs even if discarded.

`results/benchmark_gpu/analysis/` contains the main inventory (`all_results.csv`), the selected code/data cohort (`comparison.csv`), validation ranking, per-dimension summaries, split diagnostics, learning curves, optimization history, thresholds, prevalence, explanations and generated PNGs. Some reports require corresponding campaign results. Descriptive averages across different protocols do not establish causal differences; match the complete cohort and partition fingerprints before comparing models. Synthetic results are always tagged separately.

### Final independent confirmation (optional)

To reserve PhreshPhish official test from all development experiments, including external evaluation, use a **new output directory**:

```bash
bash scripts/run_all.sh --device cuda --download-weights \
  --reserve-final --final-confirmation --output results/final_study
```

This also removes domains/URL hashes shared with the reserved official set from development. Final confirmation is deliberately restricted to a fixed canonical baseline comparison on combined data, S06, deduplicated, seed 42; the candidate is selected by validation F1, frozen and evaluated once. It is not a final confirmation of every optimized neural configuration. If the official test was already inspected previously, disclose that prior exposure and use another independent holdout for a truly blind test.

## Documentation

- [Memoria de la demo (Spanish)](docs/MEMORIA_DEMO.md)
- [GitHub traceability and migration (Spanish)](docs/GITHUB_TRACEABILITY.md)
- [Technical status and limitations](docs/IMPLEMENTATION_STATUS.md)
- [Local synthetic verification](evidence/verification/README.md)
- [Original historical phase notes](docs/): older filenames and catalogs may describe previous versions. The current README and canonical configs take precedence.

Run `python -m pytest -q` for automated tests. Run `ruff check . --fix`, `ruff format .` and `pre-commit run --all-files` in the installed development environment. The original source modules and documents retained under `legacy/` are historical references, not the current benchmark entry point.
