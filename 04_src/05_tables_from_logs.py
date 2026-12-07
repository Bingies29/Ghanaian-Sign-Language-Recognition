"""Make every ladder table and figure from the per-instance logs, using the one scorer and stats.py.

Run: python 04_src/05_tables_from_logs.py <settings.yaml>
Outputs: 06_results/tables/table2_data.csv, table3_ladder_familyP.csv, table3b_familyS.csv,
         table1_rebuild.csv, outcome.json, figures/figure2_per_signer.png/.pdf, figure3_k_curve.png/.pdf
Next: python 04_src/06_positive_control.py <settings.yaml>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorer  # noqa: E402
import stats  # noqa: E402
from common import ROOT, WATERMARK, is_demo, load_config, margin_points, path, save_json, say  # noqa: E402

OLIVE, GREY = "#556B2F", "#7F7F7F"


def load(cfg, name):
    p = path(cfg, "logs_dir") / f"{name}.csv"
    if not p.exists():
        sys.exit(f"Missing log {p}. Run the earlier scripts first (see README step table).")
    return pd.read_csv(p)


def at_k(log, k):
    return log[log.k == k]


def compare(main, rung, cfg, margin):
    """Main minus rung on identical instances. Rungs with partial coverage (L2) restrict the main log."""
    main_r = scorer.restrict(main, rung.instance.unique())
    # average the rung over seeds when it has one seed (deterministic rungs) - per_signer handles this
    pair = scorer.paired(main_r, rung)
    d = (pair.a - pair.b) * 100
    mean, lo, hi = stats.bootstrap_ci(d, int(cfg["stats"]["bootstrap"]), 0.95, seed=int(cfg["seed"]))
    t = stats.tost_bootstrap(d, margin, int(cfg["stats"]["bootstrap"]), seed=int(cfg["seed"]))
    return {"main_top1": 100 * pair.a.mean(), "rung_top1": 100 * pair.b.mean(), "diff_points": mean,
            "ci95_lo": lo, "ci95_hi": hi, "ci90_lo": t["lo90"], "ci90_hi": t["hi90"], "p_raw": stats.wilcoxon_p(d),
            "n_signers": len(d), "coverage_instances": int(main_r.instance.nunique())}, d


def family_table(rows, names):
    df = pd.DataFrame(rows, index=names)
    df["p_holm"] = stats.holm(df.p_raw.values)
    return df


def main():
    cfg = load_config()
    tdir, fdir = path(cfg, "tables_dir"), path(cfg, "figures_dir")
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    demo = is_demo(cfg)
    margin = margin_points(cfg)
    main = load(cfg, "main_pretrained")
    main0 = at_k(main, 0)

    # Table 2: data profile
    meta = pd.read_csv(ROOT / "02_data" / "processed" / "meta.csv")
    t2 = meta.groupby("signer").agg(instances=("instance", "count"), test_instances=("role", lambda r: (r == "test").sum()),
                                     missing_landmark_rate=("missing_rate", "mean")).round(3)
    # Family P (confirmatory) at k = 0
    rungs = {}
    for name in cfg["stats"]["family_p"]:
        rungs[name] = at_k(load(cfg, name), 0)
    rowsP, diffsP = [], {}
    for name, log in rungs.items():
        r, d = compare(main0, log, cfg, margin)
        rowsP.append(r)
        diffsP[name] = d
    tP = family_table(rowsP, list(rungs))
    alpha = float(cfg["stats"]["alpha"])
    family_pass = bool((tP.p_holm <= alpha).all() and (tP.ci95_lo > 0).all())

    # Family S (supporting)
    rowsS, namesS = [], []
    matched = load(cfg, "L5_matched")
    for spec in cfg["stats"]["family_s"]:
        name, _, k = spec.partition("@k")
        k = int(k) if k else 0
        comp = at_k(matched, k) if name == "L5_matched" else at_k(load(cfg, name), 0)
        r, _ = compare(at_k(main, k), comp, cfg, margin)
        rowsS.append(r)
        namesS.append(spec)
    tS = family_table(rowsS, namesS)

    prim = tP.loc["L5_matched"]
    outcome = stats.classify(prim.diff_points, prim.ci95_lo, prim.ci95_hi, prim.ci90_lo, prim.ci90_hi, margin, family_pass)
    titles = {"gain": "Cross-Lingual Pretraining Lifts Recognition of Ghanaian Sign Language Classroom Signs on Unseen Signers",
              "equivalent": "American Sign Language Pretraining Adds No Practical Gain for Ghanaian Classroom Signs on a Low-Cost Device",
              "inconclusive": "A Signer-Level Benchmark for Ghanaian Sign Language Classroom Signs and the Evidence Needed to Judge Pretraining",
              "worse": "When American Sign Language Pretraining Hurts: Negative Transfer to Ghanaian Classroom Signs"}

    # Table 1: WLASL100 rebuild, if run (04_src/04b_rebuild_wlasl.py writes 05_experiments/wlasl_rebuild.csv)
    reb = ROOT / "05_experiments" / "wlasl_rebuild.csv"
    if reb.exists():
        r = pd.read_csv(reb)
        r["top1"] = 100 * r.test_correct / r.test_n
        t1 = r.groupby("selection").top1.agg(["mean", "std", "count"]).round(2)
        t1.loc["reported_by_paper"] = [63.18, np.nan, 1]
    else:
        t1 = pd.DataFrame({"status": ["NOT RUN: the WLASL100 rebuild runs in the real study (Appendix A, A10)"]})

    for df, name in ((t2, "table2_data"), (tP.round(3), "table3_ladder_familyP"), (tS.round(3), "table3b_familyS"), (t1, "table1_rebuild")):
        if demo:
            df = df.copy()
            df["note"] = WATERMARK
        df.to_csv(tdir / f"{name}.csv")
    save_json({"margin_points": margin, "primary_comparison": "main_pretrained vs L5_matched at k = 0",
               "family_p_all_pass": family_pass, "outcome": outcome, "title_for_outcome": titles[outcome],
               "strongest_rung": tP.rung_top1.idxmax(), "note": WATERMARK if demo else ""}, tdir / "outcome.json")

    # Figure 2: per-signer differences, main minus matched
    d = diffsP["L5_matched"].sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.axhspan(-margin, margin, color="#F2F2F2", label=f"plus or minus margin ({margin:.1f} points)")
    ax.axhline(0, color="black", lw=0.8)
    ax.scatter(range(len(d)), d.values, color=OLIVE, zorder=3, label="one signer")
    ax.set_xticks(range(len(d)), d.index, rotation=45, fontsize=7)
    ax.set_ylabel("Top-1 difference (points)")
    ax.set_title("Figure 2. Pretrained minus matched model, per held-out signer" + ("\n" + WATERMARK if demo else ""), fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"figure2_per_signer.{ext}", dpi=200)
    plt.close(fig)

    # Figure 3: new-signer curve
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    styles = {"main_pretrained": (OLIVE, "-", "o"), "L5_matched": ("black", "--", "s"),
              "L2b_device_dtw": (GREY, ":", "^"), "L3_all_joints": (GREY, "-.", "d")}
    curve = []
    for name, (col, ls, mk) in styles.items():
        log = load(cfg, name)
        ys, los, his = [], [], []
        for k in sorted(log.k.unique()):
            ps = scorer.per_signer(at_k(log, k)) * 100
            m, lo, hi = stats.bootstrap_ci(ps.values, int(cfg["stats"]["bootstrap"]), seed=int(cfg["seed"]))
            ys.append(m), los.append(lo), his.append(hi)
            curve.append({"method": name, "k": int(k), "top1": round(m, 2), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2)})
        kk = sorted(log.k.unique())
        ax.errorbar(kk, ys, yerr=[np.array(ys) - los, np.array(his) - ys], color=col, ls=ls, marker=mk, capsize=3, label=name)
    ax.set_xticks([int(k) for k in cfg["train"]["k_values"]])
    ax.set_xlabel("Samples per sign from the new signer (k)")
    ax.set_ylabel("Top-1 on held-out signers (%)")
    ax.set_title("Figure 3. New-signer curve" + ("\n" + WATERMARK if demo else ""), fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fdir / f"figure3_k_curve.{ext}", dpi=200)
    plt.close(fig)
    cdf = pd.DataFrame(curve)
    if demo:
        cdf["note"] = WATERMARK
    cdf.to_csv(tdir / "figure3_k_curve_data.csv", index=False)

    say(tP[["main_top1", "rung_top1", "diff_points", "ci95_lo", "ci95_hi", "p_raw", "p_holm"]].round(2).to_string())
    say(f"Margin {margin:.1f} points. Pre-committed outcome: {outcome.upper()}" + (f"  [{WATERMARK}]" if demo else ""))
    say("Next: python 04_src/06_positive_control.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
