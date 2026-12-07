"""The one scorer. Every metric for every method comes from the per-instance logs, here and nowhere else.

A log row holds: method, seed, held_signer, k, instance, signer, sign, rep, pred, top5.
A prediction of -1 means "don't know" (hearing-teacher rung) and counts as wrong.
"""
import numpy as np
import pandas as pd


def add_hits(log):
    log = log.copy()
    log["hit1"] = (log["pred"].astype(int) == log["sign"].astype(int)).astype(float)
    log["hit5"] = [float(str(int(s)) in str(t).split()) for s, t in zip(log["sign"], log["top5"])]
    return log


def per_signer(log, metric="hit1"):
    """Accuracy per signer: averaged within each seed first, then over seeds (the replicate unit is the signer)."""
    log = add_hits(log)
    by_seed = log.groupby(["signer", "seed"])[metric].mean()
    return by_seed.groupby(level=0).mean()


def macro(log, metric="hit1"):
    """Mean over signs of per-sign accuracy (the 'macro' figure), averaged over seeds."""
    log = add_hits(log)
    return float(log.groupby(["seed", "sign"])[metric].mean().groupby(level=0).mean().mean())


def summary(log):
    log = add_hits(log)
    ps = per_signer(log)
    return {"n_rows": int(len(log)), "signers": int(log.signer.nunique()), "seeds": int(log.seed.nunique()),
            "top1_micro": float(log.groupby("seed").hit1.mean().mean()),
            "top1_macro": macro(log), "top5_micro": float(log.groupby("seed").hit5.mean().mean()),
            "top1_per_signer_mean": float(ps.mean()), "top1_per_signer_min": float(ps.min()), "top1_per_signer_max": float(ps.max())}


def paired(log_a, log_b, metric="hit1"):
    """Per-signer accuracies of two methods on identical instances. Fails loudly if instances differ."""
    kb_inst = set(log_b.instance)
    if set(log_a.instance) != kb_inst:
        missing = len(set(log_a.instance) ^ kb_inst)
        raise ValueError(f"The two methods were not scored on identical instances ({missing} differ).")
    a, b = per_signer(log_a, metric), per_signer(log_b, metric)
    common = a.index.intersection(b.index)
    return pd.DataFrame({"a": a[common], "b": b[common]})


def restrict(log, instances):
    return log[log.instance.isin(set(instances))]


def correct_per_20(acc):
    return 20.0 * float(acc)


def counts(log):
    log = add_hits(log)
    return int(log.hit1.sum()), int(len(log))


def floor(k_signs):
    return 1.0 / k_signs, min(5, k_signs) / k_signs


def as_points(x):
    return 100.0 * np.asarray(x, dtype=float)
