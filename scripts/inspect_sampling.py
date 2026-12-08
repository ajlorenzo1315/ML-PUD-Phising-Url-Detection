"""Inspect learning configurations on a user-supplied outer train partition."""
import argparse
from pathlib import Path
import pandas as pd
from phishing.data import read_table
from phishing.ml.learning import load_learning_configurations,load_sampling_policies,sample_training_partition,describe_training_subset,IncompatibleLearningSize,IncompatibleSamplingPolicy
from phishing.ml.learning.planning import select_configurations,build_learning_experiments
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--train-parquet','--train-file',type=Path,required=True); p.add_argument('--learning',nargs='+',default=['all']); p.add_argument('--sampling',nargs='+',default=['all']); p.add_argument('--seeds',nargs='+',type=int,default=[42]); p.add_argument('--output',type=Path,default=ROOT/'results/learning_curves/sampling'); a=p.parse_args(); df=read_table(a.train_parquet)
    if 'partition' not in df or not df.partition.eq('train').all(): raise SystemExit('Require explicit partition=train on every supplied row; export only the outer training partition')
    lc=select_configurations(load_learning_configurations(ROOT/'configs/learning_curves.json'),a.learning); sp=select_configurations(load_sampling_policies(ROOT/'configs/sampling.json'),a.sampling); a.output.mkdir(parents=True,exist_ok=True); rows=[]
    for exp in build_learning_experiments(lc,sp,a.seeds):
        row={'learning_id':exp.learning.id,'sampling_id':exp.sampling.id,'sampling_seed':exp.sampling_seed}
        try: subset,meta=sample_training_partition(df,exp.learning,exp.sampling,exp.sampling_seed); row.update(meta); row.update(describe_training_subset(df,subset)); row['status']='completed'
        except (IncompatibleLearningSize,IncompatibleSamplingPolicy) as exc: row.update(status='skipped',reason=str(exc))
        rows.append(row)
    result=pd.DataFrame(rows); result.to_csv(a.output/'sampling_results.csv',index=False); print(result.status.value_counts())
if __name__=='__main__': main()
