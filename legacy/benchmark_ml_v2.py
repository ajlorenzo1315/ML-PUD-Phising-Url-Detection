"""Unified benchmark. Run from repository root after installing the package."""
import argparse
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path
import joblib
import pandas as pd
from phishing.data import clean
from phishing.ml.splits import SPLITS, outer_splits, inner_splits, IncompatibleSplit
from phishing.ml.models import MODELS, PROFILES, SELECTION, make_pipeline
from phishing.ml.deep import DEEP_MODELS, CharacterClassifier
from phishing.ml.nlp import NLP_MODELS, PRETRAINED_MODELS, make_nlp_pipeline, make_pretrained_pipeline
from phishing.ml.optimization import METHODS, optimize
from phishing.ml.evaluation import scores, choose_threshold, evaluate
from phishing.ml.learning import load_learning_configurations, load_sampling_policies, prepare_learning_partitions
from phishing.ml.learning.planning import LearningExperiment
from phishing.ml.learning.fingerprints import build_learning_fingerprints
from phishing.ml.registry import ExperimentRegistry, fingerprint
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT_HASHES = {}

def pick(values,selection):
    if selection==['all']: return list(values)
    unknown=set(selection)-set(values)
    if unknown: raise ValueError(f'Unknown identifiers: {unknown}')
    return list(dict.fromkeys(selection))

def atomic_json(path,obj):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)); temp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',nargs='+',default=['all']); p.add_argument('--cleaning',nargs='+',default=['baseline']); p.add_argument('--profiles',nargs='+',default=['baseline']); p.add_argument('--strategies',nargs='+',default=['S02','S06']); p.add_argument('--models',nargs='+',default=['M00','M02']); p.add_argument('--selection',nargs='+',default=['F00']); p.add_argument('--methods','--optimization',nargs='+',default=['H00']); p.add_argument('--learning',nargs='+',default=['L00']); p.add_argument('--sampling',nargs='+',default=['P00']); p.add_argument('--seeds',nargs='+',type=int,default=[42]); p.add_argument('--sampling-seeds',nargs='+',type=int,default=[42]); p.add_argument('--trials',type=int,default=5); p.add_argument('--folds',type=int,default=3); p.add_argument('--jobs',type=int,default=1); p.add_argument('--scoring',choices=['f1','f2','balanced_accuracy','roc_auc','average_precision','mcc'],default='f1'); p.add_argument('--threshold',choices=['fixed','validation_f1'],default='validation_f1'); p.add_argument('--max-runs',type=int,default=0); p.add_argument('--dry-run','--learning-dry-run',action='store_true'); p.add_argument('--force',action='store_true'); p.add_argument('--output',type=Path,default=ROOT/'results/benchmark'); p.add_argument('--save-models',action='store_true'); p.add_argument('--encoder-checkpoint',type=Path); p.add_argument('--llm-checkpoint',type=Path); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a=p.parse_args()
    if min(a.folds-1,a.trials,a.jobs)<1 or a.max_runs<0: p.error('Invalid budgets')
    files={x.stem:x for x in (ROOT/'data/interim').glob('*.csv') if not x.stem.endswith('_rejected')}; real_files={k:v for k,v in files.items() if k!='synthetic'}; available=list(files)+(['combined'] if len(real_files)>1 else [])
    if a.dataset==['all'] and real_files: a.dataset=list(real_files)+(['combined'] if len(real_files)>1 else [])
    ds=pick(available,a.dataset); cl=pick(['baseline','deduplicated','strict'],a.cleaning); pr=pick(PROFILES,a.profiles); st=pick(SPLITS,a.strategies); mo=pick({**MODELS,**DEEP_MODELS,**NLP_MODELS,**PRETRAINED_MODELS} if a.models!=['all'] else {**MODELS,**NLP_MODELS},a.models); se=pick(SELECTION,a.selection); op=pick(METHODS,a.methods)
    lc=load_learning_configurations(ROOT/'configs/learning_curves.json'); sp=load_sampling_policies(ROOT/'configs/sampling.json'); ls=pick(lc,a.learning); ps=pick(sp,a.sampling)
    output=a.output.resolve(); output.mkdir(parents=True,exist_ok=True); registry=ExperimentRegistry(output/'experiments.sqlite'); attempts=0; issues=[]; planned=0
    def issue(config,error):
        issues.append({**config,'reason':str(error)}); pd.DataFrame(issues).to_csv(output/'issues_latest.csv',index=False); print('[SKIP/ERROR]',config,str(error),flush=True)
    if not ds: raise SystemExit('Run prepare_data.py first')
    for name in ds:
        paths=list(real_files.values()) if name=='combined' else [files[name]]
        raw=pd.concat([pd.read_csv(x,low_memory=False) for x in paths],ignore_index=True)
        for cleaning,strategy,seed in itertools.product(cl,st,a.seeds):
            cfg=dict(dataset=name,cleaning=cleaning,strategy=strategy,seed=seed)
            df=raw
            # Official test data is reserved; only S10 may evaluate it. Other protocols use development rows.
            if strategy!='S10': df=df[~df.source_split.eq('test')]
            df=clean(df,cleaning)
            try:
                for fold,(train,val,test) in enumerate(outer_splits(df,strategy,seed)):
                    base={**cfg,'outer_fold':fold}; overlap={f'{part}_{key}_overlap':len(set(x[key])&set(y[key])) for part,x,y in [('train_test',train,test),('train_val',train,val),('val_test',val,test)] for key in ('url_hash','domain_group')}
                    for l,pid,ss in itertools.product(ls,ps,a.sampling_seeds):
                        exp=LearningExperiment(lc[l],sp[pid],ss); current={**base,'learning_id':l,'sampling_id':pid,'sampling_seed':ss}
                        try: partitions=prepare_learning_partitions(train,val,test,exp)
                        except ValueError as exc: issue(current,exc); continue
                        sample=partitions.train
                        for profile,selection,model,method in itertools.product(pr,se,mo,op):
                            config={**current,'profile':profile,'selection':selection,'model':model,'optimization_id':method,'trials':a.trials,'folds':a.folds,'scoring':a.scoring,'threshold_policy':a.threshold,'save_models':a.save_models,'jobs':a.jobs,'platform':platform.platform()}
                            planned+=1
                            if a.dry_run: print('[PLAN]',config); continue
                            if a.max_runs and attempts>=a.max_runs: print('[LIMIT]',attempts); return
                            try:
                                if model in NLP_MODELS or model in PRETRAINED_MODELS:
                                    if profile!='baseline' or selection!='F00' or method!='H00': raise ValueError('Text models require baseline/F00/H00; representation is model-specific')
                                    if model in NLP_MODELS:
                                        pipeline=make_nlp_pipeline(model,seed); config['representation']=NLP_MODELS[model][1]
                                    else:
                                        checkpoint=a.encoder_checkpoint if model=='T00' else a.llm_checkpoint
                                        if checkpoint is None or not checkpoint.is_dir(): raise ValueError('Local checkpoint required')
                                        checkpoint=checkpoint.resolve()
                                        config['checkpoint']=str(checkpoint); config['device']=a.device
                                        if checkpoint not in CHECKPOINT_HASHES:
                                            h=hashlib.sha256()
                                            for file in sorted(checkpoint.rglob('*')):
                                                if file.is_file():
                                                    h.update(str(file.relative_to(checkpoint)).encode())
                                                    with file.open('rb') as f:
                                                        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
                                            CHECKPOINT_HASHES[checkpoint]=h.hexdigest()
                                        config['checkpoint_sha256']=CHECKPOINT_HASHES[checkpoint]
                                        pipeline=make_pretrained_pipeline(model,str(checkpoint),seed,a.device); config['representation']=PRETRAINED_MODELS[model][1]
                                elif model in DEEP_MODELS:
                                    if profile!='baseline' or selection!='F00' or method!='H00': raise ValueError('Deep models require baseline/F00/H00; input is raw bytes, not lexical features')
                                    pipeline=CharacterClassifier(DEEP_MODELS[model][1],seed,device=a.device)
                                    config['representation']='raw_utf8_bytes'; config['device']=a.device
                                else:
                                    pipeline=make_pipeline(model,profile,selection,seed)
                                    config['representation']=profile
                                cv=inner_splits(sample,strategy,a.folds,seed) if method!='H00' else None
                            except ValueError as exc: issue(config,exc); continue
                            hashes=build_learning_fingerprints({k:v for k,v in config.items() if k not in ('learning_id','sampling_id','sampling_seed')},exp,partitions)
                            config.update(hashes)
                            digest,payload=fingerprint(ROOT,config,features=[str(x) for x in paths],code=['scripts/benchmark_ml.py','src/phishing'],dependency_files=['pyproject.toml','configs/learning_curves.json','configs/sampling.json'])
                            # Optional optimizer version is not in legacy registry's package list.
                            import importlib.metadata as md
                            versions={}
                            for dep in ('optuna','cmaes','scipy','tldextract','joblib','torch','transformers','safetensors','tokenizers','peft'):
                                try: versions[dep]=md.version(dep)
                                except md.PackageNotFoundError: versions[dep]=None
                            payload['extra_versions']=versions; digest=hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()
                            claim=registry.claim(digest,config,payload,force=a.force)
                            if claim!='execute': print('[REGISTRY]',claim,digest[:12]); continue
                            attempts+=1; folder=output/'runs'/digest; folder.mkdir(parents=True,exist_ok=True)
                            try:
                                gpu_run = config.get('device') == 'cuda'
                                if gpu_run:
                                    import torch
                                    torch.cuda.reset_peak_memory_stats()
                                X=sample.url.to_numpy(); y=sample.label.to_numpy(); estimator,history,params,opt_time=optimize(pipeline,model,method,X,y,cv,seed,a.trials,a.jobs,a.scoring)
                                t=time.perf_counter(); estimator.fit(X,y); train_time=time.perf_counter()-t
                                v,kind=scores(estimator,val.url.to_numpy()); threshold=choose_threshold(val.label.to_numpy(),v,kind,a.threshold)
                                t=time.perf_counter(); ts,_=scores(estimator,test.url.to_numpy()); inference=time.perf_counter()-t
                                metrics=evaluate(test.label.to_numpy(),ts,threshold); vm=evaluate(val.label.to_numpy(),v,threshold)
                                actual_overlap={f'sampled_train_{part}_{key}_overlap':len(set(sample[key])&set(y[key])) for part,y in [('test',test),('val',val)] for key in ('url_hash','domain_group')}
                                record={**config,**partitions.metadata,**overlap,**actual_overlap,**metrics,'fingerprint':digest,'origin':'current','data_kind':'synthetic' if name=='synthetic' or any('synthetic' in x.stem for x in paths) else 'real','training_time_s':train_time,'inference_time_s':inference,'optimization_time_s':opt_time,'evaluated_candidates':len(history),'best_params':params,'validation_f1':vm['f1'],'validation_roc_auc':vm['roc_auc'],'score_kind':kind,'inference_ms_per_url':1000*inference/len(test),'model_name':({**MODELS,**DEEP_MODELS,**NLP_MODELS,**PRETRAINED_MODELS})[model][0],'status':'completed'}
                                if gpu_run: record['gpu_peak_allocated_mib']=torch.cuda.max_memory_allocated()/1024**2
                                if hasattr(estimator,'loss_history_'): record['loss_history']=estimator.loss_history_
                                atomic_json(folder/'search_history.json',history); atomic_json(folder/'metrics.json',record)
                                if a.save_models: joblib.dump({'estimator':estimator,'threshold':threshold,'score_kind':kind,'config':config},folder/'model.joblib')
                                registry.finish(digest,folder/'metrics.json'); print('[COMPLETED]',name,strategy,model,method,l,pid,round(metrics['f1'],4),flush=True)
                            except KeyboardInterrupt:
                                registry.stop(digest,'interrupted','KeyboardInterrupt'); raise
                            except Exception as exc:
                                registry.stop(digest,'failed',repr(exc)); issue(config,exc)
            except (ValueError,IncompatibleSplit) as exc: issue(cfg,exc)
    print('[SUMMARY]',registry.summary(),'planned',planned,'attempted',attempts)
if __name__=='__main__': main()
