import json
import numpy as np
import pytest
from sklearn.base import clone
from phishing.ml import extended
from phishing.ml.evaluation import scores, choose_threshold


def test_catalog():
    assert len(extended.EXTENDED_MODELS)==38
    assert len(extended.HF_MODELS)==14
    assert len(extended.OLLAMA_MODELS)==24


@pytest.mark.parametrize('mode',['zero','few','rag'])
def test_ollama_labels(monkeypatch,mode):
    calls=[]
    def request(path,payload=None):
        calls.append((path,payload))
        return {'message':{'content':'{"label":1}'}} if path=='/api/chat' else {}
    monkeypatch.setattr(extended,'ollama_request',request)
    model=extended.OllamaClassifier('test',mode).fit(['https://good.test','http://bad.test'],[0,1])
    s,kind=scores(model,['http://new.test'])
    assert s.tolist()==[1] and kind=='hard_label'
    assert choose_threshold([1],s,kind,'validation_f1')==.5
    prompt=json.loads(calls[0][1]['messages'][1]['content'])
    assert all(x[0] in ['https://good.test','http://bad.test'] for x in prompt['examples'])
    assert calls[-1][1]['keep_alive']==0


def test_invalid_label(monkeypatch):
    monkeypatch.setattr(extended,'ollama_request',lambda *a,**k:{'message':{'content':'{"label":true}'}})
    with pytest.raises(ValueError):
        extended.OllamaClassifier('test').fit(['a','b'],[0,1]).predict(['c'])


def test_hf_clone():
    m=extended.ExtendedHFClassifier('local','qlora')
    assert clone(m).method=='qlora'


def test_ollama_clone():
    assert clone(extended.OllamaClassifier('test')).checkpoint=='test'
