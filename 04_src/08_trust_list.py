"""Per-sign trust list (Table 5) with a calibrated "not sure" option.

Temperature is fitted on the inner signers only (main_inner log). The threshold for "trusted" is the teacher's
rule from the settings file (for example 18 correct in 20). Accuracy per sign comes from held-out signers at k = 0.

Run: python 04_src/08_trust_list.py <settings.yaml>
Output: 06_results/tables/table5_trust_list.csv, calibration.json
Next: python 04_src/09_integrity_report.py <settings.yaml>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer  # noqa: E402
from common import WATERMARK, is_demo, load_config, path, save_json, say  # noqa: E402


def logits_of(log):
    return np.stack([np.array(s.split(), dtype=float) for s in log.logits])


def nll(T, L, y):
    z = L / T
    z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y].mean()


def fit_temperature(L, y):
    return float(minimize_scalar(lambda T: nll(T, L, y), bounds=(0.05, 20), method="bounded").x)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def main():
    cfg = load_config()
    logs = path(cfg, "logs_dir")
    inner = pd.read_csv(logs / "main_inner.csv")
    test = pd.read_csv(logs / "main_pretrained.csv").query("k == 0")
    labels = sorted(test.sign.unique().tolist())
    idx = {g: i for i, g in enumerate(labels)}
    T = fit_temperature(logits_of(inner), np.array([idx[g] for g in inner.sign]))
    Lt = logits_of(test) / T
    pt = np.exp(Lt - Lt.max(1, keepdims=True))
    test = test.assign(conf_cal=(pt / pt.sum(1, keepdims=True)).max(1))
    test = scorer.add_hits(test)
    thr = float(cfg["trust"]["threshold_correct_of_20"]) / 20.0
    rows = []
    for g, d in test.groupby("sign"):
        k, n = int(d.hit1.sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append({"sign": g, "correct": k, "attempts": n, "correct_per_20": round(20 * k / n, 1),
                     "wilson95_lo": round(lo, 3), "wilson95_hi": round(hi, 3), "mean_calibrated_conf": round(d.conf_cal.mean(), 3),
                     "trusted": bool(k / n >= thr), "signers": d.signer.nunique()})
    t5 = pd.DataFrame(rows).sort_values("correct_per_20", ascending=False)
    if is_demo(cfg):
        t5["note"] = WATERMARK
    t5.to_csv(path(cfg, "tables_dir") / "table5_trust_list.csv", index=False)
    save_json({"temperature_fitted_on_inner_signers": round(T, 4), "threshold": thr,
               "trusted_share": round(float(t5.trusted.mean()), 3), "note": WATERMARK if is_demo(cfg) else ""},
              path(cfg, "tables_dir") / "calibration.json")
    say(f"Temperature {T:.2f} (fitted on inner signers only). Trusted signs at {thr:.0%}: {int(t5.trusted.sum())} of {len(t5)}.")
    say("Next: python 04_src/09_integrity_report.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
