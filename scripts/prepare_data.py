"""Reuse local standardized data or known raw files. No downloads."""
import argparse, json
from pathlib import Path
import pandas as pd
from phishing.data import synthetic, standardize, audit
from phishing.url_utils import normalize_url
from phishing.ml.registry import sha256_file
ROOT = Path(__file__).resolve().parents[1]

def canonical(df, name):
    aliases = {'url_raw': 'url', 'url_original': 'url', 'url_normalized': 'normalized_url', 'collected_at': 'collection_date'}
    for old, new in aliases.items():
        if old in df and new not in df:
            df = df.rename(columns={old: new})
    required = {'sample_id', 'url', 'label', 'source', 'source_split', 'domain_group', 'url_hash'}
    if not required <= set(df):
        raise ValueError(f'{name}: missing {required - set(df)}')
    if not df.label.isin([0, 1]).all() or not df.sample_id.is_unique:
        raise ValueError(f'{name}: invalid labels or IDs')
    if 'collection_date' not in df:
        df['collection_date'] = None
    df['collected_at'] = df['collection_date']
    if 'hostname' not in df:
        df['hostname'] = [normalize_url(str(u))['hostname'] for u in df.url]
    return df

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', nargs='+', default=['all'])
    p.add_argument('--demo', action='store_true')
    p.add_argument('--samples', type=int, default=600)
    p.add_argument('--require-all', action='store_true')
    a = p.parse_args()
    out = ROOT / 'data/interim'
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / 'configs/datasets.json').read_text())
    frames = {}
    missing = []
    provenance = {}
    for name in ['synthetic'] if a.demo else list(cfg) if a.dataset == ['all'] else a.dataset:
        target = out / f'{name}.csv'
        parquet = out / name / 'standardized.parquet'
        if a.demo:
            df = synthetic(a.samples)
            inputs = []
        elif parquet.is_file():
            df = pd.read_parquet(parquet)
            inputs = [parquet]
        elif target.is_file():
            df = pd.read_csv(target, low_memory=False)
            inputs = [target]
        else:
            spec = cfg[name]
            if not all(((ROOT / f['path']).is_file() for f in spec['files'])):
                missing.append(name)
                print('[MISSING]', name)
                continue
            inputs = [ROOT / f['path'] for f in spec['files']]
            df, rejected = standardize(ROOT, name, spec)
            rejected.to_csv(out / f'{name}_rejected.csv', index=False)
        input_hashes = {str(x.relative_to(ROOT)): sha256_file(x) for x in inputs}
        df = canonical(df, name)
        temp = target.with_suffix('.part')
        df.to_csv(temp, index=False)
        temp.replace(target)
        frames[name] = df
        provenance[name] = {'inputs': input_hashes, 'canonical_sha256': sha256_file(target), 'rows': len(df), 'class_counts': {str(k): int(v) for k, v in df.label.value_counts().items()}, 'date_coverage': float(pd.to_datetime(df.collection_date, errors='coerce', utc=True, format='mixed').notna().mean())}
        print('[DATA]', name, len(df))
    if not frames or (missing and a.require_all):
        raise SystemExit(f'Missing datasets: {missing}')
    folder = ROOT / 'results/audit'
    folder.mkdir(parents=True, exist_ok=True)
    counts, overlap, summary = audit(pd.concat(list(frames.values()), ignore_index=True))
    counts.to_csv(folder / 'class_distribution.csv')
    overlap.to_csv(folder / 'overlap.csv', index=False)
    (folder / 'summary.json').write_text(json.dumps({**summary, 'missing': missing, 'data_kind': 'synthetic' if a.demo else 'real', 'source_provenance': provenance}, indent=2))
if __name__ == '__main__':
    main()
