"""Evidence from actual registry-confirmed runs; no imputed scores."""
import argparse
import itertools
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AXES = ['model', 'dataset', 'strategy', 'cleaning', 'profile', 'selection',
        'optimization_id', 'learning_id', 'sampling_id', 'balance_id']
METRICS = ['f1', 'validation_f1', 'recall', 'precision', 'accuracy', 'mcc',
           'balanced_accuracy', 'roc_auc', 'average_precision', 'fpr',
           'training_time_s', 'inference_ms_per_url', 'optimization_time_s']
BASELINE = dict(profile='R01', selection='F00', optimization_id='H00',
                learning_id='L00', sampling_id='P00', balance_id='B00')
PROTOCOL = ['cohort_fingerprint', 'dataset', 'target', 'strategy', 'cleaning',
            'seed', 'outer_fold', 'outer_folds', 'ratio', 'overlap_policy',
            'sampling_seed', 'validation_partition_fingerprint',
            'test_partition_fingerprint']


def load_runs(root):
    with sqlite3.connect(root / 'experiments.sqlite') as con:
        registry = pd.read_sql_query('select * from experiments', con)
    rows = []
    for fp in registry.loc[registry.status.eq('completed'), 'fingerprint']:
        p = root / 'runs' / fp / 'metrics.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r.get('fingerprint') != fp or r.get('data_kind') != 'real':
            continue
        row = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        for k in ['feature_config', 'representation_config', 'optimization_config']:
            row[k] = json.dumps(r.get(k, {}), sort_keys=True)
        row['fixed_f1'] = r.get('fixed_threshold_metrics', {}).get('f1')
        rows.append(row)
    return registry, pd.DataFrame(rows)


def baseline(df):
    mask = pd.Series(True, index=df.index)
    for k, v in BASELINE.items():
        mask &= df[k].eq(v)
    if {'effective_train_size', 'train_rows'} <= set(df):
        mask &= df.effective_train_size.eq(df.train_rows)
    return df[mask].copy()


def pareto(df):
    # Maximize validation F1; minimize train and inference cost.
    cols = ['validation_f1', 'training_time_s', 'inference_ms_per_url']
    d = df.dropna(subset=cols).copy()
    v = d[cols].to_numpy(float) * np.array([-1, 1, 1])
    keep = [not np.any(np.all(v <= x, axis=1) & np.any(v < x, axis=1)) for x in v]
    return d.loc[keep]


def pair_summary(df, axis):
    # Exact matching on every other experimental axis and evaluation partition.
    keys = list(dict.fromkeys(PROTOCOL + AXES + ['actual_train_hash', 'epochs',
        'threshold_policy', 'scoring', 'trials', 'folds', 'diagnostics',
        'feature_config', 'representation_config', 'optimization_config']))
    remove = {axis}
    remove.update({'selection': ['feature_config'], 'profile': ['representation_config'],
                   'optimization_id': ['optimization_config'],
                   'learning_id': ['actual_train_hash'], 'sampling_id': ['actual_train_hash']}.get(axis, []))
    keys = [k for k in keys if k in df and k not in remove]
    rows = []
    required = {'validation_partition_fingerprint', 'test_partition_fingerprint', 'actual_train_hash'}
    if not required <= set(df):
        return pd.DataFrame(columns=['a','b','fingerprint_a','fingerprint_b','dataset','strategy','delta_f1','delta_validation_f1','delta_training_s'])
    df = df.dropna(subset=list(required))
    for _, g in df.groupby(keys, dropna=False, sort=False):
        # Do not silently choose among multiple runs of the same option.
        g = g.drop_duplicates(axis, keep=False)
        for a, b in itertools.combinations(g.sort_values(axis).to_dict('records'), 2):
            if pd.isna(a['f1']) or pd.isna(b['f1']):
                continue
            rows.append({'a': a[axis], 'b': b[axis], 'fingerprint_a': a['fingerprint'],
                         'fingerprint_b': b['fingerprint'], 'dataset': a['dataset'],
                         'strategy': a['strategy'], 'delta_f1': b['f1']-a['f1'],
                         'delta_validation_f1': b['validation_f1']-a['validation_f1'],
                         'delta_training_s': b['training_time_s']-a['training_time_s']})
    return pd.DataFrame(rows, columns=['a','b','fingerprint_a','fingerprint_b','dataset','strategy','delta_f1','delta_validation_f1','delta_training_s'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); out = a.output; out.mkdir(parents=True, exist_ok=True)
    registry, df = load_runs(a.input)
    registry.to_csv(out/'registry.csv', index=False)
    issues = a.input/'issues.jsonl'
    if issues.exists():
        pd.read_json(issues, lines=True).to_csv(out/'issues.csv', index=False)
    if df.empty:
        (out/'REPORT.md').write_text('# Evidence\nNo completed real experiments. No conclusions.\n')
        return 1
    cohort = json.loads((a.input/'current_cohort.json').read_text())['cohort_fingerprint']
    df = df[df.cohort_fingerprint.eq(cohort)].copy()
    if df.empty:
        raise SystemExit('No real results in current cohort')
    df.to_csv(out/'all_results.csv', index=False)
    b = baseline(df)
    b.to_csv(out/'baseline.csv', index=False)
    fixed = b.dropna(subset=['fixed_f1']).copy()
    fixed['f1'] = fixed['fixed_f1']
    fixed['threshold_policy'] = 'fixed'
    pair_summary(fixed, 'model').to_csv(out/'paired_model_fixed_threshold.csv', index=False)
    split_rows = [json.loads(p.read_text()) for p in (a.input/'splits').glob('*/summary.json')]
    pd.DataFrame(split_rows).to_csv(out/'split_diagnostics.csv', index=False)
    for filename in ['campaign_manifest.json', 'campaign_status.json']:
        p = a.input/filename
        if p.exists():
            (out/filename).write_bytes(p.read_bytes())
    dims = ['dataset','strategy','cleaning','target','model']
    metrics = [m for m in METRICS if m in df]
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors='coerce')
        b[m] = pd.to_numeric(b[m], errors='coerce')
    if b.empty:
        (out/'REPORT.md').write_text('# Evidence\nNo full-training baseline results in this cohort.\n')
        return 1
    summary = b.groupby(dims, dropna=False)[metrics].agg(['count','mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(out/'baseline_by_protocol.csv', index=False)
    # Select only using validation within each exact partition, then report test.
    groups = [k for k in PROTOCOL if k in b] + ['threshold_policy']
    winners = []; fronts = []
    for _, g in b.groupby(groups, dropna=False):
        g = g.dropna(subset=['validation_f1']).sort_values(['validation_f1','model'], ascending=[False,True])
        if not g.empty:
            winners.append(g.iloc[0]); fronts.append(pareto(g))
    pd.DataFrame(winners).to_csv(out/'validation_winners_per_partition.csv', index=False)
    if fronts: pd.concat(fronts).to_csv(out/'validation_pareto.csv', index=False)
    for axis in AXES:
        df.groupby([axis,'dataset','strategy'] if axis not in ['dataset','strategy'] else [axis], dropna=False)[metrics].agg(['count','mean','std']).to_csv(out/f'descriptive_{axis}.csv')
        if axis not in ['dataset','strategy','cleaning']:
            pairs = pair_summary(df, axis)
            pairs.to_csv(out/f'paired_{axis}.csv', index=False)
            pairs.groupby(['a','b']).delta_f1.agg(['count','mean','median','std']).to_csv(out/f'paired_summary_{axis}.csv')
    # All model x dataset x strategy coverage, missing != zero score.
    from phishing.ml.canonical import MODELS
    from phishing.ml.deep import DEEP_MODELS
    from phishing.ml.nlp import NLP_MODELS, PRETRAINED_MODELS
    from phishing.ml.extended import EXTENDED_MODELS
    models = sorted(set(MODELS)|set(DEEP_MODELS)|set(NLP_MODELS)|set(PRETRAINED_MODELS)|set(EXTENDED_MODELS)|{'Q00','Q01','Q02','Q03'})
    config = json.loads((Path(__file__).resolve().parents[1]/'configs/experiments.json').read_text())
    expected = pd.MultiIndex.from_product([models,config['datasets']+['combined'],list(config['strategies'])],names=['model','dataset','strategy'])
    coverage = b.groupby(['model','dataset','strategy']).size().reindex(expected,fill_value=0).rename('completed_baseline_runs').reset_index()
    coverage.to_csv(out/'coverage.csv',index=False)
    for dimension in ['strategy','dataset']:
        mat = b.pivot_table(index='model',columns=dimension,values='f1').reindex(models)
        mat.to_csv(out/f'heatmap_model_{dimension}.csv')
        if mat.shape[1]:
            fig, ax = plt.subplots(figsize=(max(8,mat.shape[1]*.65),max(6,len(mat)*.24)))
            im=ax.imshow(mat.to_numpy(float),aspect='auto',vmin=0,vmax=1)
            ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=45,ha='right')
            ax.set_yticks(range(len(mat)),mat.index); fig.colorbar(im,ax=ax,label='Mean test F1 (descriptive)')
            fig.tight_layout(); fig.savefig(out/f'heatmap_model_{dimension}.png',dpi=180); plt.close(fig)
    status = registry.status.value_counts().to_dict()
    (out/'REPORT.md').write_text(f'# Real benchmark evidence\n\nCurrent cohort: `{cohort}`\n\nCompleted real runs: {len(df)}. Full-training baseline runs: {len(b)}.\n\nRegistry status (all cohorts): `{status}`.\n\nCoverage: {(coverage.completed_baseline_runs>0).sum()} / {len(coverage)} theoretical model/dataset/strategy cells have at least one baseline result. Missing cells may be inapplicable, failed or not run; see issues.csv and campaign logs.\n\nValidation winners are selected within exact partitions, not by test scores. Descriptive averages across strategies are not causal comparisons. Paired differences are descriptive, not independent statistical tests. No missing score is treated as zero.\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
