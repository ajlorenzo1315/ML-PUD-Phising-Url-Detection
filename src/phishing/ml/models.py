"""Model catalogue and fold-local feature pipelines."""
import math
import re
from collections import Counter
from urllib.parse import urlsplit
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier, RidgeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

class Lexical(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X):
        rows=[]
        for u in X:
            u=str(u); p=urlsplit(u if '://' in u else 'http://'+u); host=p.hostname or ''; n=max(len(u),1); counts=Counter(u)
            row=[len(u),len(host),len(p.path),len(p.query),len(p.fragment),len(p.netloc),int(p.scheme=='https'),int('://' in u),int('@' in p.netloc),int(p.port is not None),host.count('.'),int(bool(re.fullmatch(r'[0-9.]+',host))),int('xn--' in host),sum(c.isdigit() for c in u)/n,sum(c.isalpha() for c in u)/n,sum(c.isupper() for c in u)/n,-sum(v/n*math.log2(v/n) for v in counts.values()),len(set(u))/n]
            row.extend(u.count(c) for c in '.-_/=?&%#@+!:~')
            row.extend(int(t in u.lower()) for t in ('login','verify','account','secure','update','password'))
            rows.append(row)
        return np.asarray(rows,dtype=float)

MODELS={
'M00':('Logistic regression',lambda s:LogisticRegression(max_iter=1000,random_state=s)),
'M01':('Decision tree',lambda s:DecisionTreeClassifier(random_state=s)),
'M02':('Random forest',lambda s:RandomForestClassifier(n_estimators=60,n_jobs=1,random_state=s)),
'M03':('Extra trees',lambda s:ExtraTreesClassifier(n_estimators=60,n_jobs=1,random_state=s)),
'M04':('Gradient boosting',lambda s:GradientBoostingClassifier(random_state=s)),
'M05':('Histogram gradient boosting',lambda s:HistGradientBoostingClassifier(random_state=s)),
'M06':('AdaBoost',lambda s:AdaBoostClassifier(random_state=s)),
'M07':('Bagging',lambda s:BaggingClassifier(random_state=s,n_jobs=1)),
'M08':('Linear SVM',lambda s:LinearSVC(random_state=s)),
'M09':('RBF SVM',lambda s:SVC(random_state=s)),
'M10':('k-nearest neighbors',lambda s:KNeighborsClassifier(n_neighbors=5)),
'M11':('Gaussian naive Bayes',lambda s:GaussianNB()),
'M12':('Bernoulli naive Bayes',lambda s:BernoulliNB()),
'M13':('SGD logistic',lambda s:SGDClassifier(loss='log_loss',random_state=s)),
'M14':('Ridge classifier',lambda s:RidgeClassifier()),
'M15':('MLP',lambda s:MLPClassifier(hidden_layer_sizes=(32,),max_iter=150,random_state=s))}
SPACES={
'M00':{'C':[.1,1.,10.]},'M01':{'max_depth':[3,8,15,None]},'M02':{'max_depth':[5,12,None],'min_samples_leaf':[1,3]},'M03':{'max_depth':[5,12,None]},'M04':{'learning_rate':[.03,.1,.2],'max_depth':[2,3]},'M05':{'learning_rate':[.03,.1,.2],'max_leaf_nodes':[15,31]},'M06':{'learning_rate':[.1,.5,1.]},'M07':{'max_samples':[.5,.8,1.]},'M08':{'C':[.1,1.,10.]},'M09':{'C':[.1,1.,10.],'gamma':['scale','auto']},'M10':{'n_neighbors':[1,3,5]},'M11':{'var_smoothing':[1e-10,1e-9,1e-8]},'M12':{'alpha':[.1,1.,10.]},'M13':{'alpha':[1e-5,1e-4,1e-3]},'M14':{'alpha':[.1,1.,10.]},'M15':{'alpha':[.0001,.001,.01]}}
RESOURCES={'M02':'n_estimators','M03':'n_estimators','M04':'n_estimators','M05':'max_iter','M06':'n_estimators','M07':'n_estimators'}
PROFILES=['baseline','char_tfidf','hybrid']
SELECTION=['F00','F01','F02']
class Dense(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X): return X.toarray() if hasattr(X,'toarray') else X

def make_pipeline(model,profile,selection,seed):
    lex=Pipeline([('lex',Lexical()),('scale',StandardScaler())]); text=TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=3000,min_df=1,dtype=np.float64)
    if profile=='baseline': features=lex
    elif profile=='char_tfidf': features=text
    elif profile=='hybrid': features=FeatureUnion([('lexical',lex),('text',text)])
    else: raise ValueError(profile)
    if profile!='baseline' and model in ('M05','M11'): raise ValueError('Dense-only estimator disabled for sparse profiles')
    selector={'F00':'passthrough','F01':SelectPercentile(f_classif,percentile=50),'F02':SelectPercentile(f_classif,percentile=75)}[selection]
    return Pipeline([('features',features),('selection',selector),('classifier',MODELS[model][1](seed))])
