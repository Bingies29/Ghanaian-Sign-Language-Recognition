"""Run the simple rungs of the ladder on the leave-one-signer-out test instances.

L1 constant floor, L2 hearing teacher (from the sheet), L2b nearest match by dynamic time warping
(lexicon references, and device references from training signers plus the new signer's k samples),
L3 logistic regression on per-joint summaries (hands only, all joints).

Run: python 04_src/03_ladder_simple.py <settings.yaml>
Output: one per-instance log per rung in 05_experiments/logs/
Next: python 04_src/04_train_spoter.py <settings.yaml>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, loso_folds, path, say, top5_string, write_log  # noqa: E402

PROC = ROOT / "02_data" / "processed"


def dtw(a, b, max_frames=32):
    """Dynamic time warping distance between two sequences (T, 54, 2), frames thinned to max_frames."""
    def thin(x):
        x = x.reshape(x.shape[0], -1)
        if len(x) > max_frames:
            x = x[np.linspace(0, len(x) - 1, max_frames).astype(int)]
        return x
    a, b = thin(a), thin(b)
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return acc[n, m] / (n + m)


def adapt_samples(meta, held, k):
    """The first k adaptation repetitions of each sign for the held-out signer (fixed rule)."""
    a = meta[(meta.signer == held) & (meta.role == "adapt")].sort_values(["sign", "rep"])
    return a.groupby("sign").head(k) if k > 0 else a.iloc[0:0]


def row(method, seed, held, k, m, pred, top5, conf):
    return {"method": method, "seed": seed, "held_signer": held, "k": k, "instance": int(m.instance),
            "signer": m.signer, "sign": int(m.sign), "rep": int(m.rep), "pred": int(pred), "top5": top5, "conf": round(float(conf), 5)}


def main():
    cfg = load_config()
    seed = int(cfg["seed"])
    meta = pd.read_csv(PROC / "meta.csv")
    X = np.load(PROC / "ghsl_norm.npz")["X"]
    lex = np.load(PROC / "lexicon_norm.npz")
    labels = sorted(meta.sign.unique().tolist())
    K = len(labels)
    teacher = pd.read_csv(path(cfg, "teacher_csv"))
    feats = {j: np.load(PROC / f"features_{j}.npy") for j in ("all", "hands")}
    logs = {n: [] for n in ("L1_floor", "L2_teacher", "L2b_lexicon_dtw", "L2b_device_dtw", "L3_all_joints", "L3_hands_only")}
    ks = [int(k) for k in cfg["train"]["k_values"]]

    for held, inner in loso_folds(meta.signer.unique()):
        test = meta[(meta.signer == held) & (meta.role == "test")]
        train = meta[~meta.signer.isin([held, inner])]
        for _, m in test.iterrows():
            logs["L1_floor"].append(row("L1_floor", seed, held, 0, m, labels[0], " ".join(map(str, labels[:5])), 1.0 / K))
            t = teacher[teacher.instance == m.instance]
            if len(t):  # coverage: only instances a teacher judged
                g = t.iloc[0].guess
                pred = int(g) if str(g).lstrip("-").isdigit() else -1
                logs["L2_teacher"].append(row("L2_teacher", seed, held, 0, m, pred, str(pred), 1.0))
            d = np.array([dtw(X[m.instance], lex["X"][i]) for i in range(len(lex["sign"]))])
            logs["L2b_lexicon_dtw"].append(row("L2b_lexicon_dtw", seed, held, 0, m, lex["sign"][d.argmin()], top5_string(-d, lex["sign"]), 0.0))
        # device references: one reference per sign per training signer (first adaptation rep), plus k from the new signer
        refs = train[train.role == "adapt"].sort_values(["signer", "sign", "rep"]).groupby(["signer", "sign"]).head(1)
        for k in ks:
            ref_k = pd.concat([refs, adapt_samples(meta, held, k)])
            for _, m in test.iterrows():
                d = np.array([dtw(X[m.instance], X[i]) for i in ref_k.instance])
                best = pd.Series(d, index=ref_k.sign.values).groupby(level=0).min().reindex(labels)
                logs["L2b_device_dtw"].append(row("L2b_device_dtw", seed, held, k, m, best.idxmin(), top5_string(-best.values, labels), 0.0))
            fit_rows = pd.concat([train, adapt_samples(meta, held, k)])
            for joints, name in (("all", "L3_all_joints"), ("hands", "L3_hands_only")):
                F = feats[joints]
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
                clf.fit(F[fit_rows.instance], fit_rows.sign)  # scaler fitted inside the training signers only
                P = clf.predict_proba(F[test.instance])
                cls = clf.classes_
                for (_, m), pr in zip(test.iterrows(), P):
                    logs[name].append(row(name, seed, held, k, m, cls[pr.argmax()], top5_string(pr, cls), pr.max()))
        say(f"Fold done: held-out signer {held} (inner signer {inner}).")

    for name, rows in logs.items():
        out = write_log(rows, name, cfg)
        say(f"Wrote {out.relative_to(ROOT)} ({len(rows)} rows)")
    say("Next: python 04_src/04_train_spoter.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
