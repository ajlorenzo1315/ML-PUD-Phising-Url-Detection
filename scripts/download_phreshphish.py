"""Export URL/label/date fields only. Streams remote dataset shards, never opens listed URLs."""
import argparse
import csv
import itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    from datasets import load_dataset
    p=argparse.ArgumentParser(); p.add_argument('--revision',required=True,help='Pin an exact Hugging Face dataset commit'); p.add_argument('--limit',type=int,default=1000,help='Rows per partition; 0 means full stream'); a=p.parse_args()
    if a.limit<0: p.error('Invalid limit')
    out=ROOT/'data/raw/phreshphish'; out.mkdir(parents=True,exist_ok=True)
    for split in ('train','test'):
        data=load_dataset('phreshphish/phreshphish',split=split,streaming=True,revision=a.revision)
        rows=itertools.islice(data,a.limit) if a.limit else iter(data)
        path=out/(f'{split}_full.csv' if not a.limit else f'{split}_preview_{a.limit}.csv'); temp=path.with_suffix('.tmp')
        with temp.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=['url','label','date']); writer.writeheader(); writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
        temp.replace(path); print(path)
    (out/'provenance.txt').write_text(f'revision={a.revision}\nlimit_per_split={a.limit}\n')
if __name__=='__main__': main()
