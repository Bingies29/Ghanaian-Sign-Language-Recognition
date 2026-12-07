"""Positive control: show the planned test can see an effect of the margin's size before any null verdict.

Part 1 (simulation): per-signer gains drawn around the margin, with the signer spread measured in the logs,
for the planned number of signers. Reports how often the primary test and the interval both detect it.
Part 2 (planted copy): the matched model's log with wrong answers turned right until each signer gains the margin.
The primary comparison on this planted copy must come out detected.

Run: python 04_src/06_positive_control.py <settings.yaml>
Output: 06_results/tables/positive_control.json
Next: python 04_src/07_cost.py <settings.yaml>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer  # noqa: E402
import stats  # noqa: E402
from common import WATERMARK, is_demo, load_config, margin_points, path, save_json, say  # noqa: E402


def plant(log, margin_pts, seed):
    """Turn wrong answers right, per signer and seed, until accuracy rises by the margin."""
    rng = np.random.default_rng(seed)
    out = scorer.add_hits(log)
    for (_, _), g in out.groupby(["signer", "seed"]):
        need = int(np.ceil(margin_pts / 100 * len(g)))
        wrong = g.index[g.hit1 == 0].to_numpy()
        flip = rng.choice(wrong, size=min(need, len(wrong)), replace=False) if len(wrong) else []
        out.loc[flip, "pred"] = out.loc[flip, "sign"]
    return out.drop(columns=["hit1", "hit5"])


def main():
    cfg = load_config()
    margin = margin_points(cfg)
    st_cfg = cfg["stats"]
    n_fam = len(st_cfg["family_p"])
    alpha = float(st_cfg["alpha"])
    matched = pd.read_csv(path(cfg, "logs_dir") / "L5_matched.csv")
    m0 = matched[matched.k == 0]
    main0 = pd.read_csv(path(cfg, "logs_dir") / "main_pretrained.csv").query("k == 0")
    spread = float(((scorer.per_signer(main0) - scorer.per_signer(m0)) * 100).std(ddof=1))
    n_sig = int(st_cfg["positive_control_signers"])
    rng = np.random.default_rng(int(cfg["seed"]))
    sims, hits = int(st_cfg["positive_control_sims"]), 0
    for i in range(sims):
        d = rng.normal(margin, spread, n_sig)
        p = stats.wilcoxon_p(d)
        _, lo, _ = stats.bootstrap_ci(d, 1000, seed=i)
        hits += int(p <= alpha / n_fam and lo > 0)  # strictest Holm step: alpha over the family size
    rate = hits / sims

    planted = plant(m0, margin, int(cfg["seed"]))
    pair = scorer.paired(planted, m0)
    d = (pair.a - pair.b) * 100
    mean, lo, hi = stats.bootstrap_ci(d, int(st_cfg["bootstrap"]), seed=int(cfg["seed"]))
    detected = bool(lo > 0)
    res = {"margin_points": margin, "signer_spread_points_from_logs": round(spread, 2), "signers_simulated": n_sig,
           "simulations": sims, "detection_rate_strictest_holm_step": round(rate, 3),
           "min_possible_wilcoxon_p": stats.min_wilcoxon_p(n_sig), "strictest_holm_threshold": alpha / n_fam,
           "planted_copy_mean_gain": round(mean, 2), "planted_copy_ci95": [round(lo, 2), round(hi, 2)],
           "planted_copy_detected": detected, "note": WATERMARK if is_demo(cfg) else ""}
    save_json(res, path(cfg, "tables_dir") / "positive_control.json")
    say(f"Positive control: planted gain {mean:.1f} points, 95% interval [{lo:.1f}, {hi:.1f}], detected = {detected}.")
    say(f"Simulated detection rate with {n_sig} signers and spread {spread:.1f} points: {rate:.0%}.")
    if not detected:
        say("WARNING: the planted effect was not detected. Do not print any null verdict until this is fixed.")
    say("Next: python 04_src/07_cost.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
