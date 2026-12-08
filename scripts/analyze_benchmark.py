"""Export only completed, registry-confirmed metrics and figures."""
import argparse
import json
import sqlite3
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def export_paired_model_comparison(df, out):
    """Paired out-of-sample deltas on identical evaluation and training protocols.

    Per-pair delta = F1(model B) - F1(model A). It does not imply statistical
    independence when repeated outer folds share underlying samples.
    """
    from itertools import combinations
    from scipy.stats import t as student_t

    keys = [x for x in (
        'cohort_fingerprint', 'dataset', 'cleaning', 'strategy', 'target',
        'outer_fold', 'seed', 'ratio', 'overlap_policy', 'sampling_seed',
        'learning_id', 'sampling_id', 'balance_id', 'profile', 'selection',
        'optimization_id', 'threshold_policy', 'scoring', 'trials', 'folds',
        'feature_config', 'representation_config', 'optimization_config',
        'validation_partition_fingerprint', 'test_partition_fingerprint',
        'effective_train_size', 'actual_train_hash',
    ) if x in df.columns]
    if not {'model', 'f1', 'test_partition_fingerprint'} <= set(df):
        pd.DataFrame().to_csv(out / 'matched_model_pairs.csv', index=False)
        return 0
    rows = []
    for _, group in df.groupby(keys, dropna=False, sort=False):
        # Guard against duplicate/repeated runs in the same model/protocol.
        group = group.drop_duplicates(subset=['model'], keep=False)
        for (_, a), (_, b) in combinations(group.sort_values('model').iterrows(), 2):
            if not (np.isfinite(a['f1']) and np.isfinite(b['f1'])):
                continue
            rows.append({**{k: a[k] for k in keys}, 'model_a': a['model'],
                         'model_b': b['model'], 'delta_f1_b_minus_a': float(b['f1'] - a['f1']),
                         'f1_a': float(a['f1']), 'f1_b': float(b['f1']),
                         'training_time_s_a': a.get('training_time_s'),
                         'training_time_s_b': b.get('training_time_s')})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / 'matched_model_pairs.csv', index=False)
    if pairs.empty:
        return 0
    summaries = []
    for (a, b), chunk in pairs.groupby(['model_a', 'model_b']):
        delta = chunk.delta_f1_b_minus_a.to_numpy(dtype=float)
        n = len(delta)
        mean = float(delta.mean())
        sem = float(delta.std(ddof=1) / np.sqrt(n)) if n >= 2 else np.nan
        margin = float(student_t.ppf(0.975, df=n-1) * sem) if n >= 2 else np.nan
        summaries.append({'model_a': a, 'model_b': b, 'n_paired_runs': n,
                          'mean_delta_f1_b_minus_a': mean,
                          'median_delta_f1_b_minus_a': float(np.median(delta)),
                          'ci95_low_descriptive': mean - margin,
                          'ci95_high_descriptive': mean + margin,
                          'b_wins': int((delta > 0).sum()), 'ties': int((delta == 0).sum()),
                          'warning': 'CIs assume independent pairs; shared-fold results may violate this assumption'})
    pd.DataFrame(summaries).sort_values('mean_delta_f1_b_minus_a', ascending=False).to_csv(out / 'matched_model_summary.csv', index=False)
    return len(pairs)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=Path('results/benchmark'))
    p.add_argument('--output', type=Path, default=Path('results/analysis'))
    p.add_argument('--kind', choices=['synthetic', 'real'], default='synthetic')
    p.add_argument('--cohort')
    a = p.parse_args()
    out = a.output
    figures = out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    records = []
    full = []
    with sqlite3.connect(a.input / 'experiments.sqlite') as con:
        status = pd.read_sql_query('select fingerprint,status,error,metrics_path from experiments', con)
        status.to_csv(out / 'registry_status.csv', index=False)
    for _, row in status[status.status.eq('completed')].iterrows():
        path = a.input / 'runs' / row.fingerprint / 'metrics.json'
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        if r.get('data_kind') != a.kind or r.get('catalog_version') != 'canonical-v3':
            continue
        if a.cohort and r.get('cohort_fingerprint') != a.cohort:
            continue
        full.append(r)
        records.append({**{k: v for k, v in r.items() if not isinstance(v, (dict, list))}, **{k: json.dumps(r.get(k, {}), sort_keys=True) for k in ['representation_config', 'feature_config', 'optimization_config']}})
    if not records:
        raise SystemExit('No matching completed results')
    df = pd.DataFrame(records)
    for key in ('roc_auc','average_precision','validation_roc_auc','tpr_at_fpr_1pct'):
        if key in df: df[key] = pd.to_numeric(df[key], errors='coerce')
    df.to_csv(out / 'all_results.csv', index=False)
    if 'cohort_fingerprint' in df and df.cohort_fingerprint.notna().any():
        cohort = a.cohort or (json.loads((a.input / 'current_cohort.json').read_text())['cohort_fingerprint'] if (a.input / 'current_cohort.json').exists() else df.cohort_fingerprint.dropna().iloc[-1])
        df = df.loc[df.cohort_fingerprint.eq(cohort)].copy()
        full = [r for r in full if r.get('cohort_fingerprint') == cohort]
    if df.empty:
        raise SystemExit('No completed results for the current cohort')
    df.to_csv(out / 'comparison.csv', index=False)
    matched_count = export_paired_model_comparison(df, out)
    fixed = df.copy()
    fixed_map = {r['fingerprint']: r.get('fixed_threshold_metrics', {}).get('f1') for r in full}
    fixed['f1'] = pd.to_numeric(fixed['fingerprint'].map(fixed_map), errors='coerce')
    fixed['threshold_policy'] = 'fixed'
    fixed_out = out / 'fixed_threshold_comparison'
    fixed_out.mkdir(exist_ok=True)
    fixed.to_csv(fixed_out / 'comparison.csv', index=False)
    export_paired_model_comparison(fixed, fixed_out)
    print(f'[MATCHED] {matched_count} controlled model pairs')
    df.sort_values(['validation_f1', 'model'], ascending=[False, True]).to_csv(out / 'validation_ranking_descriptive.csv', index=False)
    metrics = ['f1', 'f2', 'recall', 'precision', 'accuracy', 'balanced_accuracy', 'roc_auc', 'average_precision', 'mcc', 'fpr', 'fnr', 'training_time_s', 'inference_time_s', 'optimization_time_s', 'peak_ram_mb', 'inference_ms_per_url', 'total_fit_seconds', 'tpr_at_fpr_1pct']
    metrics = [m for m in metrics if m in df]
    dims = ['dataset', 'cleaning', 'strategy', 'model', 'profile', 'selection', 'optimization_id', 'learning_id', 'sampling_id', 'balance_id']
    dims = [d for d in dims if d in df]

    def save(name):
        plt.tight_layout()
        plt.savefig(figures / f'{name}.png', dpi=180)
        plt.close()
    for dim in dims:
        summary = df.groupby(dim)[metrics].agg(['count', 'mean', 'std', 'median'])
        summary.columns = ['_'.join(x) for x in summary.columns]
        summary.to_csv(out / f'by_{dim}.csv')
        s = df.groupby(dim).f1.mean().sort_values()
        plt.figure(figsize=(8, 4))
        s.plot.barh()
        plt.xlabel('Mean F1 (descriptive)')
        plt.title(f'{a.kind}: {dim}')
        save(f'f1_by_{dim}')
    controls = ['dataset', 'cleaning', 'strategy', 'outer_fold', 'seed', 'profile', 'selection', 'model', 'optimization_id', 'sampling_id', 'sampling_seed', 'validation_partition_fingerprint', 'test_partition_fingerprint', 'threshold_policy', 'scoring', 'trials', 'folds', 'preserve_original_order', 'balance_id', 'cohort_fingerprint', 'ratio', 'outer_folds', 'target', 'representation_config', 'feature_config', 'optimization_config']
    controls = [k for k in controls if k in df]
    curves = df.groupby(controls + ['effective_train_size'], dropna=False)[metrics].mean().reset_index()
    curves.to_csv(out / 'learning_curves.csv', index=False)
    plt.figure(figsize=(8, 5))
    count = 0
    for key, g in curves.groupby(controls, dropna=False):
        if len(g) < 2:
            continue
        if count >= 12:
            break
        g = g.sort_values('effective_train_size')
        plt.plot(g.effective_train_size, g.f1, marker='o', label=f'cohort {count + 1}')
        count += 1
    plt.xscale('log')
    plt.xlabel('Effective training samples')
    plt.ylabel('F1')
    plt.title(f'{a.kind}: fixed evaluation partitions')
    if count:
        plt.legend(fontsize=7)
    else:
        plt.text(0.5, 0.5, 'No matched curves', transform=plt.gca().transAxes, ha='center')
    save('learning_curves')
    plt.figure(figsize=(8, 5))
    for model, g in df.groupby('model'):
        plt.scatter(g.training_time_s, g.f1, label=model, alpha=0.7)
    plt.xlabel('Training seconds')
    plt.ylabel('F1')
    plt.legend(fontsize=7)
    plt.title(f'{a.kind}: training cost')
    save('cost_vs_f1')
    matrix = df.pivot_table(index='model', columns='strategy', values='f1')
    plt.figure(figsize=(max(7, len(matrix.columns) * 0.6), max(4, len(matrix.index) * 0.35)))
    plt.imshow(matrix, aspect='auto', vmin=0, vmax=1)
    plt.xticks(range(len(matrix.columns)), matrix.columns, rotation=45)
    plt.yticks(range(len(matrix.index)), matrix.index)
    plt.colorbar(label='Mean F1')
    plt.title(f'{a.kind}: descriptive heatmap')
    save('heatmap_model_split')
    r = sorted(full, key=lambda x: (x.get('roc_auc') is None, x['fingerprint']))[0]
    (out / 'representative_run.json').write_text(json.dumps(r, indent=2))
    plt.figure(figsize=(6, 5))
    if r.get('roc') is not None:
        plt.plot(r['roc']['fpr'], r['roc']['tpr'], label=f"AUC={r['roc_auc']:.3f}")
    else:
        plt.text(.2,.6,'No continuous scores available')
    plt.plot([0, 1], [0, 1], '--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.legend()
    plt.title(f'{a.kind}: ROC representative run')
    save('roc')
    plt.figure(figsize=(6, 5))
    if r.get('pr') is not None:
        plt.plot(r['pr']['recall'], r['pr']['precision'], label=f"AP={r['average_precision']:.3f}")
    else:
        plt.text(.2,.6,'No continuous scores available')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.title(f'{a.kind}: PR representative run')
    save('precision_recall')
    cm = np.array([[r['tn'], r['fp']], [r['fn'], r['tp']]])
    plt.figure(figsize=(5, 4))
    plt.imshow(cm)
    plt.xticks([0, 1], ['Legit', 'Phishing'])
    plt.yticks([0, 1], ['Legit', 'Phishing'])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] < cm.max() / 2 else 'black')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{a.kind}: confusion matrix')
    save('confusion_matrix')
    split_rows = []
    for path in sorted((a.input / 'splits').glob('*/summary.json')):
        item = json.loads(path.read_text())
        split_rows.append({k: v for k, v in item.items() if not isinstance(v, (dict, list))})
    pd.DataFrame(split_rows).to_csv(out / 'split_diagnostics.csv', index=False)
    selected = []
    explanations = []
    robust = []
    prevalence = []
    thresholds = []
    histories = []
    for r in full:
        meta = {k: r.get(k) for k in ['fingerprint', 'dataset', 'model', 'strategy', 'cleaning', 'profile', 'selection', 'optimization_id', 'balance_id', 'seed']}
        for feature in r.get('feature_selection_report', {}).get('selected_features') or []:
            selected.append({**meta, 'feature': feature})
        for kind, entries in r.get('explanations', {}).items():
            for entry in entries:
                if isinstance(entry, dict):
                    explanations.append({**meta, 'method': kind, **entry})
                else:
                    explanations.append({**meta, 'method': kind, 'feature': str(entry[0]), 'mean': entry[1]})
        for kind, entry in r.get('robustness', {}).items():
            robust.append({**meta, 'perturbation': kind, **entry})
        for entry in r.get('prevalence_scenarios', []):
            prevalence.append({**meta, **entry})
        for policy in ['fixed_threshold_metrics', 'validation_fpr1_threshold_metrics']:
            if policy in r:
                thresholds.append({**meta, 'policy': policy, **r[policy]})
        path = a.input / 'runs' / r['fingerprint'] / 'search_history.json'
        if path.exists():
            for i, h in enumerate(json.loads(path.read_text())):
                v = h.get('score', h.get('value'))
                if v is None and h.get('values'):
                    v = h['values'][0]
                histories.append({**meta, 'candidate': i + 1, 'score': v, 'resource': h.get('resources'), 'state': h.get('state'), 'params': json.dumps(h.get('params', {}), sort_keys=True)})
    for name, rows in [('selected_features', selected), ('explanations', explanations), ('robustness', robust), ('prevalence', prevalence), ('threshold_comparison', thresholds), ('optimization_history', histories)]:
        if rows:
            pd.DataFrame(rows).to_csv(out / f'{name}.csv', index=False)
    if explanations:
        x = pd.DataFrame(explanations)
        x = x[x.method.eq('permutation')]
        if not x.empty:
            plt.figure(figsize=(8, 7))
            x.groupby('feature')['mean'].mean().sort_values().tail(15).plot.barh()
            plt.xlabel('Mean validation F1 decrease')
            plt.title('Permutation importance (descriptive)')
            save('permutation_importance')
    if prevalence:
        x = pd.DataFrame(prevalence)
        plt.figure(figsize=(7, 5))
        x.groupby('prevalence').expected_precision.mean().plot(marker='o')
        plt.xscale('log')
        plt.xlabel('Assumed phishing prevalence')
        plt.ylabel('Expected precision')
        plt.title('Prior-shift scenario, not observed traffic')
        save('prevalence')
    if 'peak_ram_mb' in df:
        plt.figure(figsize=(8, 5))
        plt.scatter(df.peak_ram_mb, df.validation_f1)
        plt.xlabel('Observed peak RSS MiB')
        plt.ylabel('Validation F1')
        plt.title('Resource trade-off')
        save('memory_vs_validation_f1')
    if 'balance_id' in df:
        table = df.groupby(['dataset', 'cleaning', 'strategy', 'model', 'balance_id'], dropna=False)[['validation_f1', 'f1', 'fpr', 'recall']].agg(['count', 'mean', 'std'])
        table.to_csv(out / 'matched_balance_summary.csv')
    summary = {'data_kind': a.kind, 'completed_reported_runs': len(df), 'all_registry_status': status.status.value_counts().to_dict(), 'cohort': df.cohort_fingerprint.iloc[0] if 'cohort_fingerprint' in df else None, 'warning': 'Descriptive means across mixed configurations are not controlled estimates. Use matched cohorts and validation for selection.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    print(f"{len(df)} completed {a.kind} runs; {len(list(figures.glob('*.png')))} figures")
if __name__ == '__main__':
    main()
