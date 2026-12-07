"""Statistics on the replicate unit (signer): bootstrap intervals, Wilcoxon, equivalence (TOST) and Holm.

Each function is tested against textbook values in tests/test_stats.py.
"""
import numpy as np
from scipy import stats as st


def bootstrap_ci(diffs, n_boot=10000, level=0.95, seed=0):
    """Percentile interval of the mean difference, resampling signers with replacement."""
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(d.mean()), float(lo), float(hi)


def wilcoxon_p(diffs):
    """Two-sided Wilcoxon signed-rank p over signers. Exact when possible. All-zero differences give p = 1."""
    d = np.asarray(diffs, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    return float(st.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def min_wilcoxon_p(n):
    """Smallest two-sided exact p with n signers: 2 / 2^n."""
    return 2.0 / (2 ** n)


def tost_bootstrap(diffs, margin, n_boot=10000, seed=0):
    """Equivalence: the 90% bootstrap interval lies inside plus or minus the margin."""
    _, lo, hi = bootstrap_ci(diffs, n_boot, level=0.90, seed=seed)
    return {"lo90": lo, "hi90": hi, "equivalent": bool(lo > -margin and hi < margin)}


def tost_t(diffs, margin):
    """Textbook two one-sided t-tests (Schuirmann, 1987). Returns the larger one-sided p."""
    d = np.asarray(diffs, dtype=float)
    n, m, s = len(d), d.mean(), d.std(ddof=1)
    se = s / np.sqrt(n)
    p_low = 1 - st.t.cdf((m + margin) / se, n - 1)
    p_up = st.t.cdf((m - margin) / se, n - 1)
    return float(max(p_low, p_up))


def holm(pvals):
    """Holm (1979) step-down adjusted p-values, in the original order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def classify(mean, lo95, hi95, lo90, hi90, margin, family_pass):
    """Pre-committed outcome rule (proposal 6.5b)."""
    if hi95 < 0:
        return "worse"
    if lo95 > 0 and mean >= margin and family_pass:
        return "gain"
    if lo90 > -margin and hi90 < margin:
        return "equivalent"
    return "inconclusive"
