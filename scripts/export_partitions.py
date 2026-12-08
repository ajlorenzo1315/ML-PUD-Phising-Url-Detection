import argparse
from pathlib import Path
import pandas as pd
from phishing.ml.protocols import outer_protocol
ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='synthetic')
    p.add_argument('--strategy', default='S06')
    p.add_argument('--cleaning', default='deduplicated')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--target')
    p.add_argument('--output', type=Path, default=Path('data/processed/exported_partitions'))
    a = p.parse_args()
    d = {f.stem: pd.read_csv(f, low_memory=False) for f in (ROOT / 'data/interim').glob('*.csv') if not f.stem.endswith('_rejected') and (f.stem == 'synthetic') == (a.dataset == 'synthetic')}
    for target, fold, manifest in outer_protocol(d, a.dataset, a.strategy, a.cleaning, a.seed):
        if isinstance(manifest, Exception):
            continue
        if fold == a.fold and target == a.target:
            a.output.mkdir(parents=True, exist_ok=True)
            manifest.to_csv(a.output / 'manifest.csv', index=False)
            for name in ['train', 'validation', 'test']:
                manifest.loc[manifest.split.eq(name)].to_csv(a.output / f'{name}.csv', index=False)
            return
    raise SystemExit('Compatible fold/target not found')
if __name__ == '__main__':
    main()
