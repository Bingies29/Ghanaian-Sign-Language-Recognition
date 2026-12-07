"""Normalise every sign, record missing-landmark rates, assign repetition roles and build L3 features.

Run: python 04_src/02_prepare.py <settings.yaml>
Outputs: 02_data/processed/ghsl_norm.npz, meta.csv, source_norm.npz, lexicon_norm.npz
Next: python 04_src/03_ladder_simple.py <settings.yaml>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, load_live, missing_rate, normalise_sequence, path, rep_roles, say, summary_features  # noqa: E402


def main():
    cfg = load_config()
    out = ROOT / "02_data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    X, meta = load_live(cfg)
    Xn = np.stack([normalise_sequence(x) for x in X])
    meta["missing_rate"] = [missing_rate(x) for x in X]
    roles = rep_roles(cfg, set(meta.signer), set(meta.sign.tolist()))
    meta["role"] = [roles[(s, int(g), int(r))] for s, g, r in zip(meta.signer, meta.sign, meta.rep)]
    np.savez_compressed(out / "ghsl_norm.npz", X=Xn)
    meta.to_csv(out / "meta.csv", index=False)
    for joints in ("all", "hands"):
        F = np.stack([summary_features(x, joints) for x in Xn])
        np.save(out / f"features_{joints}.npy", F)

    zs = np.load(path(cfg, "source_npz"))
    np.savez_compressed(out / "source_norm.npz", X=np.stack([normalise_sequence(x) for x in zs["X"]]), sign=zs["sign"], signer=zs["signer"])
    zl = np.load(path(cfg, "lexicon_npz"))
    np.savez_compressed(out / "lexicon_norm.npz", X=np.stack([normalise_sequence(x) for x in zl["X"]]), sign=zl["sign"])

    per = meta.groupby("signer").missing_rate.mean().round(3)
    say(f"Prepared {len(meta)} instances from {meta.signer.nunique()} signers. Test reps: {(meta.role == 'test').sum()}.")
    say("Missing-landmark rate per signer: " + ", ".join(f"{k} {v}" for k, v in per.items()))
    say("Next: python 04_src/03_ladder_simple.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
