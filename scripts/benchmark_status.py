import argparse, sqlite3, json
from pathlib import Path
import pandas as pd
from phishing.ml.registry import ExperimentRegistry

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('results/benchmark_gpu'))
    p.add_argument('--status')
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--recover-dead', action='store_true')
    a = p.parse_args()
    db = a.output / 'experiments.sqlite'
    if not db.is_file():
        raise SystemExit(f'Registry not found: {db}')
    reg = ExperimentRegistry(db)
    if a.recover_dead:
        print('Recovered:', reg.recover_dead())
    print(json.dumps(reg.summary(), indent=2))
    with sqlite3.connect(db) as con:
        query = 'select fingerprint,status,error,updated_at,config_json from experiments'
        args = []
        if a.status:
            query += ' where status=?'
            args.append(a.status)
        frame = pd.read_sql_query(query + ' order by updated_at desc limit ?', con, params=[*args, a.limit])
    for _, row in frame.iterrows():
        params = json.loads(row.config_json).get('params', {})
        print(row.status, params.get('dataset'), params.get('strategy'), params.get('model'), row.fingerprint[:12], row.error or '')
if __name__ == '__main__':
    main()
