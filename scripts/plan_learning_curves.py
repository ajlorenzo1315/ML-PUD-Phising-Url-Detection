"""Preliminary compatibility planner for one outer training partition."""
import argparse
from pathlib import Path
from phishing.data import read_table
from phishing.ml.learning import load_learning_configurations,load_sampling_policies
from phishing.ml.learning.planning import select_configurations,build_learning_experiments,plan_learning_experiments,planning_dataframe
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--train-parquet','--train-file',type=Path,required=True); p.add_argument('--learning',nargs='+',default=['all']); p.add_argument('--sampling',nargs='+',default=['all']); p.add_argument('--sampling-seeds',nargs='+',type=int,default=[42]); p.add_argument('--models-count',type=int,default=16); p.add_argument('--optimization-count',type=int,default=1); p.add_argument('--output',type=Path,default=ROOT/'results/learning_curves/planning'); a=p.parse_args(); df=read_table(a.train_parquet)
    if 'partition' not in df or not df.partition.eq('train').all(): raise SystemExit('Expected explicit outer partition=train')
    exps=build_learning_experiments(select_configurations(load_learning_configurations(ROOT/'configs/learning_curves.json'),a.learning),select_configurations(load_sampling_policies(ROOT/'configs/sampling.json'),a.sampling),a.sampling_seeds); result=planning_dataframe(plan_learning_experiments(df,exps)); a.output.mkdir(parents=True,exist_ok=True); result.to_csv(a.output/'experiment_plan.csv',index=False); print(result.status.value_counts()); print('Upper bound',int(result.status.eq('eligible').sum())*a.models_count*a.optimization_count)
if __name__=='__main__': main()
