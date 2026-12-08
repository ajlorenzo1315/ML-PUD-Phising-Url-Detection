"""Export matched baseline comparisons; never choose configurations by test F1."""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('results/analysis/all_results.csv')); p.add_argument('--output',type=Path,default=Path('results/analysis/optimization_comparison.csv')); a=p.parse_args(); df=pd.read_csv(a.input); keys=['dataset','cleaning','strategy','outer_fold','seed','profile','selection','model','learning_id','sampling_id','sampling_seed','training_subset_fingerprint','validation_partition_fingerprint','test_partition_fingerprint','threshold_policy','trials','folds','scoring']; cols=['validation_f1','f1','training_time_s','optimization_time_s']; baseline=df[df.optimization_id.eq('H00')].groupby(keys,dropna=False)[cols].mean().add_suffix('_baseline').reset_index(); matched=df[~df.optimization_id.eq('H00')].merge(baseline,on=keys,how='inner'); matched['delta_validation_f1']=matched.validation_f1-matched.validation_f1_baseline; matched['delta_test_f1']=matched.f1-matched.f1_baseline; a.output.parent.mkdir(parents=True,exist_ok=True); matched.to_csv(a.output,index=False); print('Matched comparisons',len(matched))
if __name__=='__main__': main()
