"""The one scorer, the decision rules and the leakage rules the study depends on."""
import numpy as np
import pandas as pd
import pytest

import scorer
from common import N_POINTS, load_config, loso_folds, mask_joints, normalise_sequence, rep_roles, summary_features


def toy_log(preds, signs, signers, seed=1, top5=None):
    n = len(preds)
    return pd.DataFrame({"method": "m", "seed": seed, "held_signer": signers, "k": 0, "instance": range(n),
                         "signer": signers, "sign": signs, "rep": 1, "pred": preds,
                         "top5": top5 or [f"{p} 9 8 7 6" for p in preds]})


def test_scorer_micro_macro_and_dont_know():
    log = toy_log([0, 1, -1, 1], [0, 1, 1, 0], ["A", "A", "B", "B"])
    s = scorer.summary(log)
    assert s["top1_micro"] == pytest.approx(0.5)
    assert s["top1_macro"] == pytest.approx(0.5)   # sign 0: 1/2, sign 1: 1/2
    assert scorer.per_signer(log)["B"] == pytest.approx(0.0)  # "don't know" (-1) counts as wrong


def test_top5():
    log = toy_log([3], [2], ["A"], top5=["3 2 1 0 4"])
    assert scorer.summary(log)["top5_micro"] == 1.0


def test_paired_refuses_different_instances():
    a = toy_log([0, 1], [0, 1], ["A", "B"])
    b = a.iloc[:1]
    with pytest.raises(ValueError):
        scorer.paired(a, b)


def test_floor_values():
    assert scorer.floor(40) == (0.025, 0.125)


def test_rep_split_fixed_and_complete():
    cfg = load_config("03_configs/config_demo.yaml")
    r1 = rep_roles(cfg, {"S01", "S02"}, {0, 1, 2})
    r2 = rep_roles(cfg, {"S02", "S01"}, {2, 1, 0})
    assert r1 == r2  # same seed, same split, whatever the input order
    for s in ("S01", "S02"):
        for g in (0, 1, 2):
            roles = [r1[(s, g, r)] for r in range(1, 6)]
            assert roles.count("test") == 2 and roles.count("adapt") == 3


def test_loso_never_trains_on_held_or_inner():
    folds = loso_folds(["S03", "S01", "S02", "S04"])
    assert len(folds) == 4
    for held, inner in folds:
        assert held != inner
    assert {h for h, _ in folds} == {"S01", "S02", "S03", "S04"}


def test_normalisation_keeps_missing_zero_and_is_scale_free():
    rng = np.random.default_rng(0)
    seq = rng.uniform(0.3, 0.7, size=(5, N_POINTS, 2)).astype(np.float32)
    seq[2, 12:33] = 0.0  # left hand missing in frame 2
    a = normalise_sequence(seq)
    b = normalise_sequence((seq - 0.5) * 0.5 + 0.5 + 0.1 * (seq != 0))  # same signer, smaller and shifted
    assert np.all(a[2, 12:33] == 0)
    assert np.allclose(a[0, 33:54], b[0, 33:54], atol=1e-4)  # hand shape survives scale and shift


def test_mask_and_features_shapes():
    seq = np.ones((4, N_POINTS, 2), dtype=np.float32)
    assert mask_joints(seq, "hands")[:, :12].sum() == 0
    assert mask_joints(seq, "body")[:, 12:].sum() == 0
    assert summary_features(seq, "all").shape == (4 * N_POINTS * 2,)
