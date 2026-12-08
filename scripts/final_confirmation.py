"""Freeze one validation-selected baseline candidate and evaluate reserved PhreshPhish once."""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from phishing.ml.canonical import MODELS, build_model
from phishing.ml.evaluation import scores, choose_threshold, evaluate
from phishing.splitting.strategies import holdout_once
from phishing.splitting.cleaning import clean_dataset, remove_overlap
from phishing.ml.registry import sha256_file

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    folder = a.input / 'final_confirmation'
    folder.mkdir(exist_ok=True)
    if (folder / 'metrics.json').exists():
        print('Final result already exists; refusing repeated final evaluation')
        return
    manifest = json.loads((a.input / 'campaign_manifest.json').read_text())
    if not manifest['arguments'].get('reserve_final'):
        raise SystemExit('Campaign did not reserve the official test')
    frame = pd.read_csv(a.input / 'analysis/comparison.csv')
    candidates = frame.loc[frame.model.isin(MODELS) & frame.dataset.eq('combined') & frame.strategy.eq('S06') & frame.cleaning.eq('deduplicated') & frame.profile.eq('R01') & frame.selection.eq('F00') & frame.optimization_id.eq('H00') & frame.learning_id.eq('L00') & frame.sampling_id.eq('P00') & frame.balance_id.eq('B00') & frame.seed.eq(42) & frame.ratio.eq('70-15-15') & frame.reserve_final.eq('phreshphish') & ~frame.subsampled.astype(bool)]
    candidates = candidates.loc[candidates.actual_train_size.eq(candidates.actual_train_size.max())].sort_values(['validation_f1', 'model'], ascending=[False, True])
    if candidates.empty:
        raise SystemExit('No matching full-data validation cohort for final confirmation')
    chosen = candidates.iloc[0]
    mid = chosen.model
    frozen = {'selection_rule': 'Maximum validation F1, fixed S06 combined/deduplicated/R01/F00/H00/L00/P00/B00 seed42; tie by model ID', 'selected_model': mid, 'development_fingerprint': chosen.fingerprint, 'validation_f1': float(chosen.validation_f1), 'official_test': 'phreshphish'}
    path = folder / 'frozen_selection.json'
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise SystemExit('A different candidate was already frozen; refusing replacement')
    path.write_text(json.dumps(frozen, indent=2))
    data = []
    for source, meta in manifest['datasets'].items():
        pth = Path(meta['path'])
        if sha256_file(pth) != meta['sha256']:
            raise SystemExit(f'Input changed: {pth}')
        data.append(pd.read_csv(pth, low_memory=False))
    all_data = pd.concat(data, ignore_index=True)
    test = all_data.loc[all_data.source.eq('phreshphish') & all_data.source_split.eq('test')]
    pool = all_data.loc[~all_data.source_split.eq('test')]
    pool, _ = remove_overlap(pool, test)
    pool, _ = clean_dataset(pool, 'deduplicated')
    train, val = holdout_once(pool, 'stratified_grouped', 0.15, 42)
    if any((x.label.nunique() != 2 for x in [train, val, test])):
        raise SystemExit('Invalid final partitions')
    estimator = build_model(mid, MODELS[mid], 42, a.jobs)
    start = time.perf_counter()
    estimator.fit(train.url.to_numpy(), train.label)
    v, kind = scores(estimator, val.url.to_numpy())
    threshold = choose_threshold(val.label.to_numpy(), v, kind, 'validation_f1')
    t, _ = scores(estimator, test.url.to_numpy())
    metrics = {**frozen, **evaluate(test.label.to_numpy(), t, threshold), 'train_rows': len(train), 'validation_rows': len(val), 'test_rows': len(test), 'training_and_eval_seconds': time.perf_counter() - start, 'training_domain_overlap': len(set(train.domain_group) & set(test.domain_group)), 'validation_domain_overlap': len(set(val.domain_group) & set(test.domain_group))}
    joblib.dump({'estimator': estimator, 'threshold': threshold, 'score_kind': kind, 'config': frozen}, folder / 'model.joblib')
    tmp = folder / 'metrics.part'
    tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False))
    tmp.replace(folder / 'metrics.json')
    print('Final reserved result:', metrics['f1'])
if __name__ == '__main__':
    main()
