"""Content validity of the sign list (file 07): I-CVI per sign, S-CVI/Ave and modified kappa.

I-CVI = share of experts rating 3 or 4 on the 4-point relevance scale (Lynn, 1986).
Keep a sign at I-CVI of .78 or more when 6 or more experts rate it (convention).
Modified kappa adjusts I-CVI for chance agreement (Polit, Beck & Owen, 2007).

Run: python 04_src/icvi.py path/to/panel_ratings.csv   (columns: expert_id, sign, relevance)
Output: 06_results/tables/icvi.csv
"""
import sys
from math import comb
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, say  # noqa: E402


def icvi_table(df, cut=0.78):
    rows = []
    for sign, g in df.groupby("sign"):
        n = g.expert_id.nunique()
        a = int((g.relevance >= 3).sum())
        i_cvi = a / n
        pc = comb(n, a) * 0.5 ** n
        kappa = (i_cvi - pc) / (1 - pc) if pc < 1 else float("nan")
        rows.append({"sign": sign, "experts": n, "agree_3_or_4": a, "I_CVI": round(i_cvi, 3),
                     "modified_kappa": round(kappa, 3), "keep": bool(i_cvi >= cut and n >= 6)})
    t = pd.DataFrame(rows)
    return t, float(t.I_CVI.mean())


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python 04_src/icvi.py panel_ratings.csv")
    t, s_cvi = icvi_table(pd.read_csv(sys.argv[1]))
    out = ROOT / "06_results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "icvi.csv", index=False)
    say(f"S-CVI/Ave = {s_cvi:.3f} (convention: .90 or more). Signs kept: {int(t.keep.sum())} of {len(t)}.")


if __name__ == "__main__":
    main()
