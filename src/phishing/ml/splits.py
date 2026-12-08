"""Outer protocols. All returned rows are disjoint by sample ID."""
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, GroupShuffleSplit, KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit)

SPLITS={
'S01':'random 60/20/20','S02':'stratified 60/20/20','S03':'random 80/10/10','S04':'stratified 80/10/10','S05':'URL group holdout','S06':'domain group holdout','S07':'stratified URL groups 5-fold','S08':'stratified domain groups 5-fold','S09':'temporal 60/20/20','S10':'official holdout','S11':'external source holdout','S12':'leave-one-source-out','S13':'random 5-fold','S14':'stratified 5-fold','S15':'URL group 5-fold','S16':'domain group 5-fold','S17':'rolling temporal 4-fold','S18':'external source holdout purged by domain'}
class IncompatibleSplit(ValueError): pass

def holdout(df,seed,ratio=.2,stratified=False,group=None):
    ids=np.arange(len(df))
    if group:
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=ratio,random_state=seed).split(ids,groups=df[group]))
    else:
        a,b=train_test_split(ids,test_size=ratio,random_state=seed,stratify=df.label if stratified else None)
    return df.iloc[np.sort(a)],df.iloc[np.sort(b)]

def dates(df):
    d=pd.to_datetime(df.collection_date,errors='coerce',utc=True,format='mixed')
    if d.isna().any(): raise IncompatibleSplit('Missing reliable collection dates')
    return df.assign(_date=d).sort_values('_date',kind='stable')

def check(a,b,c,group=None,temporal=False):
    for part in (a,b,c):
        if part.empty or part.label.nunique()!=2: raise IncompatibleSplit('Empty or single-class partition')
    for first,second in ((a,b),(a,c),(b,c)):
        if set(first.sample_id)&set(second.sample_id): raise IncompatibleSplit('Sample overlap')
        if group and set(first[group])&set(second[group]): raise IncompatibleSplit('Group overlap')
    if temporal and not (pd.to_datetime(a.collection_date,utc=True,format='mixed').max()<pd.to_datetime(b.collection_date,utc=True,format='mixed').min() and pd.to_datetime(b.collection_date,utc=True,format='mixed').max()<pd.to_datetime(c.collection_date,utc=True,format='mixed').min()): raise IncompatibleSplit('Timestamps overlap at boundary')
    return tuple(x.drop(columns='_date',errors='ignore').copy() for x in (a,b,c))

def outer_splits(df,strategy,seed):
    if strategy not in SPLITS: raise ValueError(strategy)
    if strategy in ('S01','S02','S03','S04','S05','S06'):
        ratio=.1 if strategy in ('S03','S04') else .2
        group={'S05':'url_hash','S06':'domain_group'}.get(strategy)
        strat=strategy in ('S02','S04')
        rest,test=holdout(df,seed,ratio,strat,group)
        train,val=holdout(rest,seed+1,ratio/(1-ratio),strat,group)
        yield check(train,val,test,group)
    elif strategy=='S09':
        d=dates(df); n=len(d); yield check(d.iloc[:int(.6*n)],d.iloc[int(.6*n):int(.8*n)],d.iloc[int(.8*n):],temporal=True)
    elif strategy=='S10':
        test=df[df.source_split.eq('test')]; rest=df[df.source_split.eq('train')]
        if test.empty or rest.empty or len(test)+len(rest)!=len(df): raise IncompatibleSplit('Official train/test required for every row')
        train,val=holdout(rest,seed,.2,True); yield check(train,val,test)
    elif strategy in ('S11','S12','S18'):
        sources=sorted(df.source.unique())
        if len(sources)<2: raise IncompatibleSplit('At least two sources required')
        for source in (sources if strategy=='S12' else sources[-1:]):
            test=df[df.source.eq(source)]; rest=df[~df.source.eq(source)]
            group=None
            if strategy=='S18': rest=rest[~rest.domain_group.isin(test.domain_group)]; group='domain_group'
            train,val=holdout(rest,seed,.2,True if not group else False,group); yield check(train,val,test,group)
    elif strategy=='S17':
        d=dates(df)
        for a,b in TimeSeriesSplit(n_splits=4).split(d):
            rest=d.iloc[a]; k=int(.8*len(rest)); yield check(rest.iloc[:k],rest.iloc[k:],d.iloc[b],temporal=True)
    else:
        group={'S07':'url_hash','S08':'domain_group','S15':'url_hash','S16':'domain_group'}.get(strategy)
        if strategy in ('S07','S08'): cv=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
        elif group: cv=GroupKFold(5)
        elif strategy=='S14': cv=StratifiedKFold(5,shuffle=True,random_state=seed)
        else: cv=KFold(5,shuffle=True,random_state=seed)
        for a,b in cv.split(df,df.label,groups=df[group] if group else None):
            rest=df.iloc[a]; train,val=holdout(rest,seed,.2,strategy=='S14',group); yield check(train,val,df.iloc[b],group)

def inner_splits(train,strategy,folds,seed):
    group={'S05':'url_hash','S07':'url_hash','S15':'url_hash','S06':'domain_group','S08':'domain_group','S16':'domain_group','S18':'domain_group','S11':'source','S12':'source'}.get(strategy)
    if strategy in ('S09','S17'):
        order=np.argsort(pd.to_datetime(train.collection_date,utc=True,format='mixed').to_numpy(),kind='stable'); cv=[(order[a],order[b]) for a,b in TimeSeriesSplit(n_splits=folds).split(order)]
        stamps=pd.to_datetime(train.collection_date,utc=True,format='mixed').to_numpy()
        if any(stamps[a].max()>=stamps[b].min() for a,b in cv): raise IncompatibleSplit('Inner temporal boundary overlaps')
    elif group:
        cv=list(StratifiedGroupKFold(folds,shuffle=True,random_state=seed).split(train,train.label,train[group]))
    else: cv=list(StratifiedKFold(folds,shuffle=True,random_state=seed).split(train,train.label))
    if any(train.iloc[a].label.nunique()!=2 or train.iloc[b].label.nunique()!=2 for a,b in cv): raise IncompatibleSplit('Inner CV lacks both classes')
    return cv
