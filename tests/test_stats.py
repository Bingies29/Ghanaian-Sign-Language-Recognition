"""Statistics checked against textbook values."""
import numpy as np
import pytest

import stats


def test_holm_textbook():
    # p = .01, .04, .03, .005 -> Holm: .03, .06, .06, .02
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one():
    assert stats.holm([0.6, 0.7])[0] == pytest.approx(1.0)


def test_wilcoxon_exact_minimum():
    # all 8 differences positive: exact two-sided p = 2/2^8 = 0.0078125
    assert stats.wilcoxon_p(np.arange(1, 9)) == pytest.approx(0.0078125)
    assert stats.min_wilcoxon_p(10) == pytest.approx(0.001953125)


def test_floor_cannot_pass_holm_with_8_signers():
    assert stats.min_wilcoxon_p(8) > 0.05 / 7
    assert stats.min_wilcoxon_p(10) < 0.05 / 7


def test_wilcoxon_all_zero():
    assert stats.wilcoxon_p([0, 0, 0]) == 1.0


def test_bootstrap_contains_mean_and_is_ordered():
    m, lo, hi = stats.bootstrap_ci([1, 2, 3, 4, 5], n_boot=2000, seed=1)
    assert m == pytest.approx(3.0) and lo < m < hi


def test_tost_t_textbook():
    # mean 0, sd 1, n 30, margin 0.5: t = 0.5/(1/sqrt(30)) = 2.739, df 29, one-sided p about .0052
    rng = np.random.default_rng(0)
    d = rng.normal(0, 1, 30)
    d = (d - d.mean()) / d.std(ddof=1)
    assert stats.tost_t(d, 0.5) == pytest.approx(0.0052, abs=0.0005)


def test_tost_bootstrap_equivalence_and_not():
    assert stats.tost_bootstrap([0.1, -0.1, 0.05, -0.05, 0.0] * 4, margin=1.0, n_boot=1000)["equivalent"]
    assert not stats.tost_bootstrap([3, 4, 5, 6] * 3, margin=1.0, n_boot=1000)["equivalent"]


@pytest.mark.parametrize("args,expected", [
    ((8, 2, 14, 1, 13), "gain"),
    ((-6, -10, -2, -9, -3), "worse"),
    ((0.5, -1, 2, -0.8, 1.8), "equivalent"),
    ((3, -2, 8, -1, 7), "inconclusive"),
])
def test_outcome_rule(args, expected):
    mean, lo95, hi95, lo90, hi90 = args
    assert stats.classify(mean, lo95, hi95, lo90, hi90, margin=5.0, family_pass=True) == expected
