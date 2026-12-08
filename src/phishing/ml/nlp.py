"""Text models and offline pretrained language model representations."""
import re
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import ExtraTreesClassifier

def inference_dtype(device):
    import torch
    if device == 'cuda':
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def url_tokens(text):
    return re.findall('[A-Za-z]+|[0-9]+|[^A-Za-z0-9\\s]', str(text).lower())
NLP_MODELS = {'N00': ('Word TF-IDF + logistic regression', 'word', LogisticRegression), 'N01': ('Character TF-IDF + complement NB', 'char', ComplementNB), 'N02': ('Word TF-IDF + multinomial NB', 'word', MultinomialNB), 'N03': ('Word and character TF-IDF + linear SVM', 'union', LinearSVC), 'N04': ('Character hashing + SGD', 'hash', SGDClassifier), 'N05': ('Word and character TF-IDF + logistic regression', 'union', LogisticRegression), 'N06': ('Character TF-IDF + Extra Trees', 'char', ExtraTreesClassifier)}
PRETRAINED_MODELS = {'T00': ('Frozen pretrained Transformer + logistic regression', 'encoder'), 'G00': ('Frozen causal LLM + logistic regression', 'causal')}

def make_nlp_pipeline(model, seed):
    _, representation, classifier = NLP_MODELS[model]
    word = TfidfVectorizer(tokenizer=url_tokens, token_pattern=None, ngram_range=(1, 2), max_features=20000)
    char = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=20000)
    features = {'word': word, 'char': char, 'union': FeatureUnion([('word', word), ('char', char)]), 'hash': HashingVectorizer(analyzer='char', ngram_range=(2, 5), n_features=2 ** 16, alternate_sign=False)}[representation]
    if classifier is LogisticRegression:
        clf = classifier(max_iter=1000, random_state=seed)
    elif classifier is SGDClassifier:
        clf = classifier(loss='log_loss', random_state=seed)
    elif classifier is LinearSVC:
        clf = classifier(random_state=seed)
    elif classifier is ExtraTreesClassifier:
        clf = classifier(n_estimators=60, random_state=seed, n_jobs=1)
    else:
        clf = classifier()
    return Pipeline([('features', features), ('classifier', clf)])

class FrozenLanguageFeatures(TransformerMixin, BaseEstimator):
    """Use local trusted weights only; no URL fetching or generation."""

    def __init__(self, checkpoint, architecture='encoder', device='cpu', max_length=128, batch_size=8):
        self.checkpoint = checkpoint
        self.architecture = architecture
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

    def fit(self, X, y=None):
        if not Path(self.checkpoint).is_dir():
            raise ValueError('A local pretrained checkpoint directory is required')
        return self

    def transform(self, X):
        import torch
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True, trust_remote_code=False)
        model = AutoModel.from_pretrained(self.checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True, torch_dtype=inference_dtype(self.device)).to(self.device).eval()
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is None:
                raise ValueError('Checkpoint needs a pad or EOS token')
            tokenizer.pad_token = tokenizer.eos_token
        values = list(map(str, X))
        output = []
        with torch.inference_mode():
            for i in range(0, len(values), self.batch_size):
                tokens = tokenizer(values[i:i + self.batch_size], padding=True, truncation=True, max_length=self.max_length, return_tensors='pt').to(self.device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens['attention_mask'].unsqueeze(-1)
                pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp(min=1)
                output.append(pooled.cpu().numpy())
        return np.concatenate(output)

def make_pretrained_pipeline(model, checkpoint, seed, device, epochs=1, batch_size=8, max_length=128):
    if model in {'G01', 'T01'}:
        return LoRAClassifier(checkpoint, seed=seed, device=device, epochs=epochs, batch_size=batch_size, max_length=max_length)
    return Pipeline([('features', FrozenLanguageFeatures(checkpoint, PRETRAINED_MODELS[model][1], device, max_length, batch_size)), ('classifier', LogisticRegression(max_iter=1000, random_state=seed))])

class LoRAClassifier(ClassifierMixin, BaseEstimator):
    """Supervised adapter tuning of a local causal language model."""

    def __init__(self, checkpoint, seed=42, device='cpu', epochs=1, max_length=128, batch_size=4):
        self.checkpoint = checkpoint
        self.seed = seed
        self.device = device
        self.epochs = epochs
        self.max_length = max_length
        self.batch_size = batch_size

    def _load(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from peft import LoraConfig, TaskType, get_peft_model
        import torch
        torch.manual_seed(self.seed)
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            raise ValueError('Checkpoint needs pad or EOS token')
        model = AutoModelForSequenceClassification.from_pretrained(self.checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True, num_labels=2, torch_dtype=inference_dtype(self.device) if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32)
        model.config.pad_token_id = tokenizer.pad_token_id
        targets = ['q_lin', 'v_lin'] if model.config.model_type == 'distilbert' else ['q_proj', 'v_proj']
        model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=targets, modules_to_save=['pre_classifier', 'classifier'] if model.config.model_type == 'distilbert' else ['score']))
        return (tokenizer, model.to(self.device))

    def fit(self, X, y):
        import torch
        from peft import get_peft_model_state_dict
        tokenizer, model = self._load()
        values, labels = (list(map(str, X)), np.asarray(y))
        rng = np.random.default_rng(self.seed)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0002)
        self.loss_history_ = []
        for _ in range(self.epochs):
            model.train()
            losses = []
            order = rng.permutation(len(values))
            for i in range(0, len(order), self.batch_size):
                ids = order[i:i + self.batch_size]
                batch = tokenizer([values[j] for j in ids], padding=True, truncation=True, max_length=self.max_length, return_tensors='pt').to(self.device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device == "cuda" and torch.cuda.is_bf16_supported()):
                    loss = model(**batch, labels=torch.tensor(labels[ids], dtype=torch.long, device=self.device)).loss
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            self.loss_history_.append(float(np.mean(losses)))
        self.adapter_state_ = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch
        from peft import set_peft_model_state_dict
        tokenizer, model = self._load()
        set_peft_model_state_dict(model, self.adapter_state_)
        model.eval()
        values = list(map(str, X))
        result = []
        with torch.inference_mode():
            for i in range(0, len(values), self.batch_size):
                batch = tokenizer(values[i:i + self.batch_size], padding=True, truncation=True, max_length=self.max_length, return_tensors='pt').to(self.device)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.device == 'cuda' and torch.cuda.is_bf16_supported()):
                    logits = model(**batch).logits.float()
                result.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(result)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
PRETRAINED_MODELS['T01'] = ('Supervised encoder with LoRA adapters', 'encoder_lora')
PRETRAINED_MODELS['G01'] = ('Causal LLM with supervised LoRA adapters', 'lora')
