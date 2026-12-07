"""Integrity report for the supervisor. It makes copied, invented or edited data visible.

Checks: recordings per day and hour, exact and near-duplicate keypoint sequences (within and across signers),
teacher sheets with the same answer every time or answers that are too fast, and a summary per signer.

Run: python 04_src/09_integrity_report.py <settings.yaml>
Output: 06_results/tables/integrity_report.csv and integrity_flags.csv
Next: bash run_demo.sh finishes here. For the real study see Appendix A, A12b.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WATERMARK, is_demo, load_config, load_live, path, say  # noqa: E402


def seq_hash(x):
    return hashlib.sha256(np.round(np.asarray(x), 4).tobytes()).hexdigest()


def near_duplicates(X, meta, thr=0.9995, max_pairs=200000):
    """Pairs of different instances whose flattened sequences correlate above thr."""
    flat = X.reshape(len(X), -1)
    flat = (flat - flat.mean(1, keepdims=True)) / (flat.std(1, keepdims=True) + 1e-9)
    flags = []
    n = len(flat)
    for i in range(n):
        if i * n > max_pairs * 50:
            break
        c = flat[i + 1:] @ flat[i] / flat.shape[1]
        for j in np.where(c > thr)[0]:
            a, b = meta.iloc[i], meta.iloc[i + 1 + j]
            flags.append({"check": "near_duplicate_sequence", "detail": f"{a.signer}/{a.sign}/{a.rep} ~ {b.signer}/{b.sign}/{b.rep} r={c[j]:.5f}"})
    return flags


def main():
    cfg = load_config()
    X, meta = load_live(cfg)
    flags = []
    h = pd.Series([seq_hash(x) for x in X])
    for hv, grp in h.groupby(h):
        if len(grp) > 1:
            flags.append({"check": "exact_duplicate_sequence", "detail": ", ".join(f"{meta.signer[i]}/{meta.sign[i]}/{meta.rep[i]}" for i in grp.index)})
    flags += near_duplicates(X, meta)

    tsheet = pd.read_csv(path(cfg, "teacher_csv"))
    for tid, g in tsheet.groupby("teacher_id"):
        if g.guess.astype(str).nunique() == 1 and len(g) > 5:
            flags.append({"check": "teacher_same_answer_every_time", "detail": f"{tid}: {len(g)} answers"})
        fast = (g.seconds_to_answer < 1.0).mean()
        if fast > 0.2:
            flags.append({"check": "teacher_answers_too_fast", "detail": f"{tid}: {fast:.0%} under 1 second"})
    per_day = tsheet.groupby("session_date").size().rename("teacher_answers")

    summary = meta.groupby("signer").agg(instances=("instance", "count"), signs=("sign", "nunique"), reps=("rep", "max"))
    summary["expected_instances"] = summary.signs * summary.reps
    for s, r in summary.iterrows():
        if r.instances != r.expected_instances:
            flags.append({"check": "unexpected_instance_count", "detail": f"{s}: {r.instances} vs {r.expected_instances}"})
    out = path(cfg, "tables_dir")
    out.mkdir(parents=True, exist_ok=True)
    rep = summary.join(pd.Series(dtype=float, name="note"))
    if is_demo(cfg):
        rep["note"] = WATERMARK
    rep.to_csv(out / "integrity_report.csv")
    per_day = per_day.to_frame()
    fl = pd.DataFrame(flags, columns=["check", "detail"])
    if is_demo(cfg):
        per_day["note"] = WATERMARK
        fl.loc[len(fl)] = ["note", WATERMARK]
    per_day.to_csv(out / "integrity_answers_per_day.csv")
    fl.to_csv(out / "integrity_flags.csv", index=False)
    say(f"Integrity report: {len(flags)} flag(s) found. Read 06_results/tables/integrity_flags.csv with your supervisor.")
    say("Demo complete. Delete 02_data/synthetic, 05_experiments and 06_results before the real run (see README).")


if __name__ == "__main__":
    main()
