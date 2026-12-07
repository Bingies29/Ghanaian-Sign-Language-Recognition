"""Import exported form data. Rule 0 comes first: consent.

Signer form (file 09): a row enters only if consent1 to consent5 are all ticked. A file with only some of the
five consent columns is refused. share6 is kept as a sharing flag and never removes a row.

Run: python 04_src/import_forms.py signer path/to/export.csv
     python 04_src/import_forms.py teacher path/to/teacher_sheet.csv
Output: 02_data/human/<kind>_clean.csv and a screening summary on screen
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, say  # noqa: E402

CONSENT = [f"consent{i}" for i in range(1, 6)]
TRUE = {"1", "yes", "true", "ticked", "y", "x"}


def ticked(v):
    return str(v).strip().lower() in TRUE


def apply_consent(df):
    have = [c for c in CONSENT if c in df.columns]
    if 0 < len(have) < 5:
        raise ValueError(f"Partial consent columns {have}. All five (consent1 to consent5) are required. Fix the export.")
    if not have:
        raise ValueError("No consent columns found. Every form must carry consent1 to consent5.")
    keep = df[CONSENT].apply(lambda col: col.map(ticked)).all(axis=1)
    out = df[keep].copy()
    out["share6"] = out["share6"].map(ticked) if "share6" in out.columns else False
    return out, int((~keep).sum())


def screen_teacher(df, labels=None):
    df = df.copy()
    df["guess"] = df["guess"].astype(str).str.strip()
    dupes = df.duplicated(subset=["teacher_id", "instance"]).sum()
    df = df.drop_duplicates(subset=["teacher_id", "instance"], keep="first")
    return df, int(dupes)


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python 04_src/import_forms.py signer|teacher <file.csv>")
    kind, f = sys.argv[1], Path(sys.argv[2])
    df = pd.read_csv(f)
    out = ROOT / "02_data" / "human"
    out.mkdir(parents=True, exist_ok=True)
    if kind == "signer":
        clean, dropped = apply_consent(df)
        say(f"Consent rule: kept {len(clean)} rows, set aside {dropped} without all five consent ticks. "
            f"Archive sharing ticked: {int(clean.share6.sum())}.")
    elif kind == "teacher":
        clean, dupes = screen_teacher(df)
        say(f"Teacher sheet: {len(clean)} answers kept, {dupes} duplicate rows removed (first kept).")
    else:
        sys.exit("Kind must be signer or teacher.")
    clean.to_csv(out / f"{kind}_clean.csv", index=False)


if __name__ == "__main__":
    main()
