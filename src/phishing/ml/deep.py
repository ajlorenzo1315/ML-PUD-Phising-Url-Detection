"""Optional CPU/CUDA character-level CNN, BiGRU and Transformer; no external model or URL access."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

def encode(values, length):
    arr = np.zeros((len(values), length), dtype=np.int64)
    for i, value in enumerate(values):
        data = np.frombuffer(str(value).encode('utf-8')[:length], dtype=np.uint8).astype(np.int64) + 1
        arr[i, :len(data)] = data
    return arr

def network(architecture, length):
    import torch
    from torch import nn

    class Net(nn.Module):

        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(257, 32, padding_idx=0)
            if architecture == 'cnn':
                self.layer = nn.Conv1d(32, 32, 5, padding=2)
            elif architecture in ('gru', 'lstm'):
                self.layer = (nn.GRU if architecture == 'gru' else nn.LSTM)(32, 24, batch_first=True, bidirectional=True)
            elif architecture == 'mlp':
                self.layer = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
            else:
                self.pos = nn.Embedding(length, 32)
                self.layer = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, dropout=0.1), num_layers=1)
            self.output = nn.Linear(48 if architecture in ('gru', 'lstm') else 32, 1)

        def forward(self, x):
            mask = x.eq(0)
            z = self.emb(x)
            if architecture == 'cnn':
                z = torch.relu(self.layer(z.transpose(1, 2))).transpose(1, 2)
            elif architecture in ('gru', 'lstm'):
                packed = nn.utils.rnn.pack_padded_sequence(z, (~mask).sum(1).clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
                packed, _ = self.layer(packed)
                z, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
            elif architecture == 'mlp':
                z = self.layer(z)
            else:
                z = self.layer(z + self.pos(torch.arange(x.shape[1], device=x.device)), src_key_padding_mask=mask)
            z = z.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1).clamp(min=1).unsqueeze(-1)
            return self.output(z).squeeze(1)
    return Net()

class CharacterClassifier(ClassifierMixin, BaseEstimator):

    def __init__(self, architecture='cnn', seed=42, epochs=3, length=128, batch_size=64, device='cpu'):
        self.architecture = architecture
        self.seed = seed
        self.epochs = epochs
        self.length = length
        self.batch_size = batch_size
        self.device = device

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        self.classes_ = np.array([0, 1])
        model = network(self.architecture, self.length).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        loss = nn.BCEWithLogitsLoss()
        values = np.asarray(X, dtype=str)
        target = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        rng = np.random.default_rng(self.seed)
        self.loss_history_ = []
        for _ in range(self.epochs):
            model.train()
            losses = []
            for i in np.array_split(rng.permutation(len(values)), max(1, int(np.ceil(len(values) / self.batch_size)))):
                opt.zero_grad()
                value = loss(model(torch.from_numpy(encode(values[i], self.length)).to(self.device)), target[i].to(self.device))
                value.backward()
                opt.step()
                losses.append(float(value.detach()))
            self.loss_history_.append(float(np.mean(losses)))
        self.state_ = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        return self

    def predict_proba(self, X):
        import torch
        model = network(self.architecture, self.length)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in self.state_.items()})
        model.to(self.device).eval()
        urls = np.asarray(X, dtype=str)
        values = []
        with torch.no_grad():
            for i in range(0, len(urls), self.batch_size):
                values.extend(torch.sigmoid(model(torch.from_numpy(encode(urls[i:i + self.batch_size], self.length)).to(self.device))).cpu().numpy())
        p = np.asarray(values, dtype=float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
DEEP_MODELS = {'D00': ('Character CNN', 'cnn'), 'D01': ('Character BiGRU', 'gru'), 'D02': ('Character Transformer', 'transformer')}
DEEP_MODELS.update({'D03': ('Character BiLSTM', 'lstm'), 'D04': ('Character MLP', 'mlp')})
