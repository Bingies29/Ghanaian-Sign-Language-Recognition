"""Build 02_data/live/ghsl_live.npz from the Pi's keypoint files and device log (Appendix A, A12).

Only rows with phase = measure enter. Each keypoint file name is <signer>_g<gloss>_r<rep>.npy.
Sequences are resampled to a common length only if the settings ask for it (frames), as in the demo.

Run: python 08_device/device_app/build_live_npz.py 02_data/live [frames]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def resample(seq, frames):
    idx = np.linspace(0, len(seq) - 1, frames).round().astype(int)
    return seq[idx]


def build(live_dir, frames=None):
    live_dir = Path(live_dir)
    log = pd.read_csv(live_dir / "device_log.csv")
    log = log[(log.phase == "measure") & log.keypoint_file.notna()]
    X, signer, sign, rep = [], [], [], []
    for _, r in log.iterrows():
        seq = np.load(live_dir / r.keypoint_file).astype(np.float32)
        if seq.ndim != 3 or seq.shape[1:] != (54, 2):
            raise ValueError(f"{r.keypoint_file} has shape {seq.shape}, expected (T, 54, 2)")
        X.append(resample(seq, frames) if frames else seq)
        signer.append(r.signer), sign.append(int(r.prompt_gloss)), rep.append(int(r.rep))
    if frames is None and len({len(x) for x in X}) > 1:
        raise ValueError("Sequences differ in length. Set frames, or use batch size 1 with the official backend.")
    out = live_dir / "ghsl_live.npz"
    np.savez_compressed(out, X=np.stack(X), signer=np.array(signer), sign=np.array(sign), rep=np.array(rep),
                        instance=np.arange(len(X)))
    return out, len(X)


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "02_data/live"
    fr = int(sys.argv[2]) if len(sys.argv) > 2 else None
    out, n = build(d, fr)
    print(f"Wrote {out} with {n} measure-phase instances. Alpha and beta rows were left out.")
