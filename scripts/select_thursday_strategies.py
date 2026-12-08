#!/usr/bin/env python3
"""Select up to three eligible holdout protocols from Thursday pilot evidence."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

REFS = {'S01','S02','S03','S04','S05','S06','S13','S15'}
CONTROLS = {'M01','N04'}
PAIRS = ('train_validation', 'train_test', 'validation_test')

def num(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except (KeyError, ValueError, TypeError):
        return None

def rank(path, focus):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    base = {'scope':'pilot','cleaning':'deduplicated','seed':'42','ratio':'70-15-15',
            'outer_fold':'0','profile':'R01','selection':'F00','optimization_id':'H00',
            'balance_id':'B00','learning_id':'L00','sampling_id':'P00','threshold_policy':'validation_f1'}
    groups = {}
    for r in rows:
        if r.get('model') not in CONTROLS or r.get('target','') or any(r.get(k)!=v for k,v in base.items()):
            continue
        if r.get('subsampled','').lower() != 'false' or not r.get('split_fingerprint'):
            continue
        groups.setdefault((r['strategy'],r['dataset'],r['split_fingerprint']), {}).setdefault(r['model'], []).append(r)
    valid = {}
    for (sid, dataset, split), models in groups.items():
        if set(models) != CONTROLS or any(len(x)!=1 for x in models.values()):
            continue
        pair = [models[m][0] for m in sorted(CONTROLS)]
        keys = [f'{p}_{kind}_overlap' for p in PAIRS for kind in ('url_hash','domain_group')]
        keys += [f'{p}_phishing_ratio' for p in ('train','validation','test')]
        keys += [f'{p}_rows' for p in ('train','validation','test')]
        if any(num(r,k) is None for r in pair for k in keys+['validation_f1','training_time_s']):
            continue
        if any(num(r,f'{p}_url_hash_overlap') != 0 for r in pair for p in PAIRS):
            continue
        if any(not 0 < num(r,f'{p}_phishing_ratio') < 1 or num(r,f'{p}_rows') <= 0 for r in pair for p in ('train','validation','test')):
            continue
        # Domain overlaps normalized by the smaller group count per pair.
        ratios=[]
        for p in PAIRS:
            a,b=p.split('_')
            counts=[num(pair[0],f'{x}_unique_domains') for x in (a,b)]
            if any(x is None or x<=0 for x in counts): break
            ratios.append(num(pair[0],f'{p}_domain_group_overlap')/min(counts))
        if len(ratios)!=3: continue
        drift=max(abs(num(pair[0],f'{p}_phishing_ratio')-num(pair[0],'train_phishing_ratio')) for p in ('validation','test'))
        valid.setdefault(sid,{}).setdefault(dataset,[]).append(dict(domain_overlap=max(ratios),class_drift=drift,validation_f1=mean(num(r,'validation_f1') for r in pair),training_seconds=sum(num(r,'training_time_s') for r in pair)))
    result=[]
    for sid in [f'S{i:02d}' for i in range(1,19)]:
        data=valid.get(sid,{})
        entry={'strategy':sid,'eligible':False,'reason':'','sources_with_valid_controls':len(data)}
        if sid not in REFS: entry['reason']='not_supported_as_thursday_reference'
        elif focus not in data: entry['reason']='missing_valid_matched_controls_on_focus'
        elif len(data[focus])!=1: entry['reason']='ambiguous_focus_partitions'
        else:
            entry.update(data[focus][0]); entry['eligible']=True; entry['reason']='eligible'
        result.append(entry)
    # Prefer domain independence, source coverage, class balance, then validation and cost.
    candidates=sorted((r for r in result if r['eligible']),key=lambda r:(r['domain_overlap'], -r['sources_with_valid_controls'],r['class_drift'],-r['validation_f1'],r['training_seconds'],r['strategy']))
    for i,r in enumerate(candidates,1): r['rank']=i
    return result,[r['strategy'] for r in candidates[:3]]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--focus',default='hannousse'); a=p.parse_args()
    rows, selected=rank(a.input,a.focus)
    a.output.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (a.output/'strategy_ranking.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(sorted(rows,key=lambda r:r.get('rank',999)))
    (a.output/'selected_strategies.json').write_text(json.dumps({'focus':a.focus,'selected':selected,'rule':'Zero URL overlap and both classes in all partitions; rank by normalized domain overlap, source coverage, class drift, validation F1, training time. Test scores unused. Only supported holdout references eligible.','ranking':rows},indent=2)+'\n')
    print('\n'.join(selected))
    return 0 if selected else 2
if __name__=='__main__': raise SystemExit(main())
