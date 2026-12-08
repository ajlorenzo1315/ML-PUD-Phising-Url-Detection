"""Fold-local optimization with explicit method compatibility and budgets."""
import time
import numpy as np
from sklearn.base import clone
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, HalvingRandomSearchCV, cross_val_score, ParameterGrid
from sklearn.metrics import make_scorer, fbeta_score, matthews_corrcoef
from .models import SPACES, RESOURCES

METHODS={'H00':'baseline','H01':'predefined candidates','H02':'grid','H03':'random','H04':'halving grid','H05':'halving random','H06':'Gaussian process','H07':'TPE','H08':'CMA-ES','H09':'multiobjective','H10':'Hyperband'}

def scorer(name):
    return {'f2':make_scorer(fbeta_score,beta=2,zero_division=0),'mcc':make_scorer(matthews_corrcoef)}.get(name,name)

def optimize(estimator,model,method,X,y,cv,seed,trials=10,jobs=1,objective='f1'):
    start=time.perf_counter(); score=scorer(objective); history=[]
    if method=='H00': return clone(estimator),history,{},0.
    space={'classifier__'+k:v for k,v in SPACES[model].items()}
    common=dict(estimator=estimator,scoring=score,cv=cv,n_jobs=jobs,refit=False,error_score='raise')
    if method in ('H01','H02','H03','H04','H05'):
        if method=='H01': search=GridSearchCV(param_grid=[{k:[v] for k,v in x.items()} for x in list(ParameterGrid(space))[:trials]],**common)
        elif method=='H02': search=GridSearchCV(param_grid=space,**common)
        elif method=='H03': search=RandomizedSearchCV(param_distributions=space,n_iter=min(trials,len(ParameterGrid(space))),random_state=seed,**common)
        else:
            if model not in RESOURCES: raise ValueError('Resource-based method requires compatible estimator')
            resource='classifier__'+RESOURCES[model]; kwargs=dict(resource=resource,min_resources=10,max_resources=60,factor=2,random_state=seed,**common)
            if method=='H04': search=HalvingGridSearchCV(param_grid=space,**kwargs)
            else: search=HalvingRandomSearchCV(param_distributions=space,n_candidates=min(trials,len(ParameterGrid(space))),**kwargs)
        search.fit(X,y)
        for i,p in enumerate(search.cv_results_['params']): history.append({'params':p,'score':float(search.cv_results_['mean_test_score'][i]),'fit_time_s':float(search.cv_results_['mean_fit_time'][i])})
        params=search.best_params_
    else:
        import optuna
        if method=='H06': sampler=optuna.samplers.GPSampler(seed=seed)
        elif method=='H07': sampler=optuna.samplers.TPESampler(seed=seed)
        elif method=='H08': sampler=optuna.samplers.CmaEsSampler(seed=seed,warn_independent_sampling=False)
        elif method=='H09': sampler=optuna.samplers.NSGAIISampler(seed=seed)
        elif method=='H10': sampler=optuna.samplers.TPESampler(seed=seed)
        else: raise ValueError(method)
        if method=='H08' and (len(space)<2 or not all(all(isinstance(x,(int,float)) and not isinstance(x,bool) for x in values) for values in space.values())): raise ValueError('CMA-ES requires at least two numeric dimensions')
        if method=='H10' and model not in RESOURCES: raise ValueError('Hyperband requires compatible resource')
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        options={'sampler':sampler}
        if method=='H09': options['directions']=['maximize','minimize']
        else: options['direction']='maximize'
        if method=='H10': options['pruner']=optuna.pruners.HyperbandPruner(min_resource=10,max_resource=60,reduction_factor=2)
        study=optuna.create_study(**options)
        def evaluate(trial):
            params={}
            for k,values in space.items():
                if method=='H08': params[k]=trial.suggest_int(k,min(values),max(values)) if all(isinstance(v,int) for v in values) else trial.suggest_float(k,min(values),max(values),log=min(values)>0)
                else: params[k]=trial.suggest_categorical(k,values)
            t=time.perf_counter(); scores=[]
            for resource in ([10,20,40,60] if method=='H10' else [None]):
                effective=dict(params)
                if resource is not None: effective['classifier__'+RESOURCES[model]]=resource
                scores=cross_val_score(clone(estimator).set_params(**effective),X,y,cv=cv,scoring=score,n_jobs=jobs,error_score='raise')
                value=float(np.mean(scores))
                if resource is not None:
                    trial.report(value,resource)
                    if trial.should_prune(): raise optuna.TrialPruned()
            elapsed=time.perf_counter()-t
            return (value,elapsed) if method=='H09' else value
        study.optimize(evaluate,n_trials=trials)
        for t in study.trials: history.append({'params':t.params,'values':t.values,'state':t.state.name,'duration_s':t.duration.total_seconds() if t.duration else None})
        best=max(study.best_trials,key=lambda t:(t.values[0],-t.values[1])) if method=='H09' else study.best_trial
        params=dict(best.params)
        if method=='H10': params['classifier__'+RESOURCES[model]]=60
    return clone(estimator).set_params(**params),history,params,time.perf_counter()-start
