import numpy as np
import pytest
from sklearn.base import clone
from phishing.ml.nlp import NLP_MODELS, make_nlp_pipeline, LoRAClassifier

@pytest.mark.parametrize('identifier', list(NLP_MODELS))
def test_text_classifier(identifier):
    urls = ['https://shop.example/home', 'https://news.example/article', 'http://verify.example/login', 'http://account.example/password']
    model = make_nlp_pipeline(identifier, 42).fit(urls, [0,0,1,1])
    assert np.asarray(model.predict(urls)).shape == (4,)

def test_lora_clone():
    assert clone(LoRAClassifier('local')).checkpoint == 'local'
