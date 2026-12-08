"""Canonical S01–S18 definitions from the original project configuration."""
import pandas as pd
from phishing.splitting.cleaning import clean_dataset, remove_overlap
from phishing.splitting.strategies import create_holdout, create_kfold, holdout_once, build_manifest
from phishing.splitting.temporal import temporal_holdout, rolling_temporal
from phishing.splitting.external import external_split

def outer_protocol(datasets, name, strategy, policy, seed, ratios=(0.7, 0.15, 0.15), folds=5, gap=7, overlap='independent'):
    if strategy in {'S17', 'S18'}:
        if strategy == 'S18' and name != 'combined' or (strategy == 'S17' and name == 'combined'):
            return
        for target in datasets:
            if target == name:
                continue
            if strategy == 'S17':
                training = datasets[name]
            else:
                others = [v for k, v in datasets.items() if k != target]
                if not others:
                    continue
                training = pd.concat(others, ignore_index=True)
            if target == 'phreshphish':
                evaluation = datasets[target].loc[lambda d: d.source_split.eq('test')]
            else:
                evaluation = datasets[target].loc[lambda d: ~d.source_split.eq('test')]
            training = training.loc[~training.source_split.eq('test')]
            try:
                yield (target, 0, external_split(training, evaluation, seed=seed, cleaning=policy, independent_domains=overlap == 'independent'))
            except ValueError as exc:
                yield (target, 0, exc)
        return
    df = pd.concat(list(datasets.values()), ignore_index=True) if name == 'combined' else datasets[name]
    if strategy == 'S16':
        if name not in {'phreshphish', 'synthetic'}:
            return
        test = df.loc[df.source_split.eq('test')]
        pool = df.loc[df.source_split.eq('train')]
        if overlap == 'independent':
            pool, _ = remove_overlap(pool, test)
        pool, _ = clean_dataset(pool, policy)
        train, val = holdout_once(pool, 'stratified_grouped', 0.15, seed)
        yield (None, 0, build_manifest(train, val, test))
        return
    df = df.loc[~df.source_split.eq('test')].copy()
    if strategy in {'S13', 'S14', 'S15'}:

        def causal_clean(manifest):
            train, _ = clean_dataset(manifest.loc[manifest.split.eq('train')], policy)
            return build_manifest(train, manifest.loc[manifest.split.eq('validation')], manifest.loc[manifest.split.eq('test')])
        if strategy == 'S14':
            for i, m in rolling_temporal(df, folds=folds, gap_days=gap):
                yield (None, i, causal_clean(m))
        else:
            yield (None, 0, causal_clean(temporal_holdout(df, ratios, gap_days=gap, independent_domains=strategy == 'S15')))
        return
    df, _ = clean_dataset(df, policy)
    hold = {'S01': 'random', 'S02': 'stratified', 'S03': 'url_grouped', 'S04': 'hostname_grouped', 'S05': 'domain_grouped', 'S06': 'stratified_grouped', 'S11': 'stratified', 'S12': 'domain_grouped'}
    cv = {'S07': 'kfold', 'S08': 'stratified_kfold', 'S09': 'group_kfold', 'S10': 'stratified_group_kfold'}
    if strategy in hold:
        if strategy in {'S11', 'S12'}:
            for i in range(3):
                yield (None, i, create_holdout(df, hold[strategy], ratios, seed + i * 101))
        else:
            yield (None, 0, create_holdout(df, hold[strategy], ratios, seed))
    elif strategy in cv:
        for i, m in create_kfold(df, cv[strategy], folds, seed):
            yield (None, i, m)
    else:
        raise ValueError(strategy)
