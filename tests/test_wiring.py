"""Wiring tests: each claimed component changes the output. A failing wiring test is reported, never silenced."""
import copy

import numpy as np
import pytest
import torch

from common import mask_joints
from model import SPOTERLocal, adapt

CFG = {"train": {"optimizer": "adam", "lr": 0.01, "adapt_steps": 5, "batch_size": 4}}


def tiny(pos_mode="single", seed=0):
    torch.manual_seed(seed)
    return SPOTERLocal(4, hidden_dim=108, heads=2, enc_layers=1, dec_layers=1, ff_dim=32, pos_mode=pos_mode).eval()


def x(seed=1, n=3, t=10):
    return torch.as_tensor(np.random.default_rng(seed).normal(0, 0.3, (n, t, 54, 2)).astype(np.float32))


def test_pretrained_init_differs_from_scratch():
    with torch.no_grad():
        assert not torch.allclose(tiny(seed=0)(x()), tiny(seed=1)(x()))


def test_hand_mask_changes_output():
    m, inp = tiny(), x()
    masked = torch.as_tensor(np.stack([mask_joints(a, "body") for a in inp.numpy()]))
    with torch.no_grad():
        assert not torch.allclose(m(inp), m(masked))


def test_k_shot_adaptation_changes_output():
    m, inp = tiny(), x()
    m2 = adapt(CFG, m, inp.numpy(), np.array([0, 1, 2]), seed=0)
    with torch.no_grad():
        assert not torch.allclose(m.eval()(inp), m2.eval()(inp))


def test_frame_order_single_vector_positional_encoding():
    """Documents a known difference: with one positional vector (as in SPOTER's released code, INFERRED),
    shuffling frames does not change the output. With per-frame encodings it does."""
    inp = x()
    perm = torch.randperm(inp.shape[1], generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        single = tiny("single")
        assert torch.allclose(single(inp), single(inp[:, perm]), atol=1e-5)
        per = tiny("per_frame")
        assert not torch.allclose(per(inp), per(inp[:, perm]), atol=1e-5)


def test_freeze_keeps_encoder_fixed():
    m, inp = tiny(), x()
    before = copy.deepcopy([p.detach().clone() for p in m.encoder_parameters()])
    m2 = adapt(CFG, m, inp.numpy(), np.array([0, 1, 2]), seed=0)
    for a, b in zip(before, m2.encoder_parameters()):
        assert torch.equal(a, b)


def test_heads_must_divide_hidden():
    with pytest.raises(ValueError):
        SPOTERLocal(4, hidden_dim=108, heads=5)
