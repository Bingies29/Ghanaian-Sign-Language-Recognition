"""SPOTER model, training loop and evaluation.

backend spoter_local: a clean-room build from the paper (Boháček & Hrúz, 2022, Table 3 and Section 4.4)
and the released code's behaviour (one positional vector, decoder without self-attention). Used in the demo
and the tests. backend spoter_official: imports SPOTER from the cloned repository (real study, Appendix A).
"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import ROOT


class DecoderLayer(nn.Module):
    """Class query attends to the encoded frames. No self-attention (one query only)."""

    def __init__(self, d, heads, ff, dropout=0.1):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, memory):
        a, _ = self.cross(q, memory, memory)
        q = self.n1(q + self.drop(a))
        return self.n2(q + self.drop(self.ff(q)))


class SPOTERLocal(nn.Module):
    def __init__(self, num_classes, hidden_dim=108, heads=9, enc_layers=6, dec_layers=6, ff_dim=2048,
                 pos_mode="single", max_frames=1024):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError(f"hidden_dim {hidden_dim} must divide by heads {heads}")
        self.pos_mode = pos_mode
        rows = 1 if pos_mode == "single" else max_frames
        self.pos = nn.Parameter(torch.rand(rows, 1, hidden_dim))
        self.class_query = nn.Parameter(torch.rand(1, 1, hidden_dim))
        layer = nn.TransformerEncoderLayer(hidden_dim, heads, ff_dim, dropout=0.1)
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.decoder = nn.ModuleList([DecoderLayer(hidden_dim, heads, ff_dim) for _ in range(dec_layers)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):  # x: (B, T, 54, 2)
        h = x.flatten(2).transpose(0, 1)  # (T, B, 108)
        pos = self.pos if self.pos_mode == "single" else self.pos[: h.shape[0]]
        memory = self.encoder(h + pos)
        q = self.class_query.expand(1, h.shape[1], -1)
        for layer in self.decoder:
            q = layer(q, memory)
        return self.head(q[0])

    def replace_head(self, num_classes):
        self.head = nn.Linear(self.head.in_features, num_classes)

    def encoder_parameters(self):
        return list(self.encoder.parameters()) + [self.pos]


def build_model(cfg, num_classes):
    m = cfg["model"]
    if m["backend"] == "spoter_official":
        # NOT TESTED HERE: needs the cloned repository (04_src/01_get_data.py --code).
        sys.path.insert(0, str(ROOT / "02_data" / "external" / "spoter-pose"))
        from spoter.spoter_model import SPOTER  # noqa: E402
        return SPOTER(num_classes=num_classes, hidden_dim=m["hidden_dim"])
    return SPOTERLocal(num_classes, m["hidden_dim"], m["heads"], m["enc_layers"], m["dec_layers"], m["ff_dim"], m["pos_mode"])


def _batches(n, size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def predict_logits(model, X, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch])).numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def accuracy(model, X, y):
    if len(X) == 0:
        return float("nan")
    return float((predict_logits(model, X).argmax(1) == y).mean())


def make_optimizer(cfg, params, lr):
    if cfg["train"].get("optimizer", "sgd") == "adam":
        return torch.optim.Adam(params, lr=lr)
    return torch.optim.SGD(params, lr=lr)  # SPOTER: plain SGD, no momentum, no weight decay


def fit(cfg, model, X, y, epochs, lr, seed, Xval=None, yval=None, freeze_epochs=0, lr_factor=1.0):
    """Train; keep the checkpoint with the best accuracy on the inner (validation) signer.

    With freeze_epochs > 0: the encoder is frozen for those epochs, then everything trains at lr x lr_factor.
    The test signer never enters this function.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    bs = int(cfg["train"]["batch_size"])
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.long)
    best, best_acc = copy.deepcopy(model.state_dict()), -1.0
    total = freeze_epochs + epochs
    for ep in range(total):
        frozen = ep < freeze_epochs
        for p in model.encoder_parameters():
            p.requires_grad = not frozen
        cur_lr = lr if (frozen or freeze_epochs == 0) else lr * lr_factor
        if ep == 0 or ep == freeze_epochs:
            opt = make_optimizer(cfg, [p for p in model.parameters() if p.requires_grad], cur_lr)
        model.train()
        for b in _batches(len(Xt), bs, rng):
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        if Xval is not None and len(Xval):
            acc = accuracy(model, Xval, yval)
            if acc > best_acc:  # strict: the earliest best epoch wins ties
                best, best_acc = copy.deepcopy(model.state_dict()), acc
    for p in model.parameters():
        p.requires_grad = True
    if Xval is not None and len(Xval):
        model.load_state_dict(best)
    return model, best_acc


def adapt(cfg, model, X, y, seed):
    """k-shot adaptation for a new signer: encoder frozen, a fixed number of steps, no early stopping."""
    m = copy.deepcopy(model)
    if len(X) == 0:
        return m
    torch.manual_seed(seed)
    for p in m.encoder_parameters():
        p.requires_grad = False
    opt = make_optimizer(cfg, [p for p in m.parameters() if p.requires_grad], float(cfg["train"]["lr"]))
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.long)
    m.train()
    for _ in range(int(cfg["train"]["adapt_steps"])):
        opt.zero_grad()
        loss_fn(m(Xt), yt).backward()
        opt.step()
    for p in m.parameters():
        p.requires_grad = True
    return m
