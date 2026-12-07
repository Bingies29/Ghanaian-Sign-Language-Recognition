"""Shared helpers: settings, seeds, paths, keypoint layout, normalisation and logging.

Every script imports from here, so no setting is hard-coded anywhere else.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
WATERMARK = "SYNTHETIC DEMO DATA - not a result"

# The 54-point layout used by SPOTER: 12 body points, then 21 left-hand and 21 right-hand points.
BODY_NAMES = ["nose", "neck", "rightEye", "leftEye", "rightEar", "leftEar",
              "rightShoulder", "leftShoulder", "rightElbow", "leftElbow", "rightWrist", "leftWrist"]
N_BODY, N_HAND = 12, 21
N_POINTS = N_BODY + 2 * N_HAND  # 54
BODY_IDX = list(range(0, N_BODY))
LHAND_IDX = list(range(N_BODY, N_BODY + N_HAND))
RHAND_IDX = list(range(N_BODY + N_HAND, N_POINTS))


def load_config(path=None):
    """Read the settings file named on the command line, or the demo settings."""
    if path is None:
        path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".yaml") else "03_configs/config_demo.yaml"
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        sys.exit(f"Settings file not found: {p}. Pass the path, for example 03_configs/config_demo.yaml")
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(p)
    return cfg


def path(cfg, key):
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def is_demo(cfg):
    return cfg.get("mode") == "demo"


def margin_points(cfg):
    """Margin = max(decision floor, 2 x seed SD of the WLASL100 rebuild). Fixed before GhSL data exist."""
    floor = float(cfg["stats"]["margin_floor_points"])
    sd = cfg["stats"].get("wlasl_seed_sd_points")
    return max(floor, 2.0 * float(sd)) if sd is not None else floor


# ---------------------------------------------------------------- normalisation
def normalise_sequence(seq):
    """SPOTER-style normalisation of one sign, frame by frame (Boháček & Hrúz, 2022, Section 4.3).

    seq: array (T, 54, 2) in image coordinates (x right, y down), zeros where a point is missing.
    Body points go into a signing space 6 head units wide and 7 high. Each hand goes into its own
    square box with a one-tenth margin. Coordinates are shifted by -0.5. Missing points stay at 0.
    """
    seq = np.asarray(seq, dtype=np.float32)
    out = np.zeros_like(seq)
    for t in range(seq.shape[0]):
        f = seq[t]
        missing = np.all(f == 0, axis=1)
        out[t] = _normalise_body(f, missing)
        for idx in (LHAND_IDX, RHAND_IDX):
            out[t, idx] = _normalise_hand(f[idx], missing[idx])
    return out


def _normalise_body(f, missing):
    o = np.zeros_like(f)
    rs, ls, nose, leye = f[6], f[7], f[0], f[3]
    if missing[6] or missing[7] or missing[0] or missing[3]:
        return o  # cannot place the signing space: keep zeros, the logs count this frame as missing
    head = np.linalg.norm(rs - ls) / 2.0
    if head <= 1e-6:
        return o
    left, width = nose[0] - 3 * head, 6 * head
    top, height = leye[1] - 0.5 * head, 7 * head
    for i in BODY_IDX:
        if not missing[i]:
            o[i, 0] = (f[i, 0] - left) / width - 0.5
            o[i, 1] = (f[i, 1] - top) / height - 0.5
    return o


def _normalise_hand(h, missing):
    o = np.zeros_like(h)
    pts = h[~missing]
    if len(pts) == 0:
        return o
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    side = max(hi - lo) * 1.2  # one-tenth margin each side
    if side <= 1e-6:
        return o
    centre = (lo + hi) / 2.0
    start = centre - side / 2.0
    for i in range(len(h)):
        if not missing[i]:
            o[i] = (h[i] - start) / side - 0.5
    return o


def missing_rate(seq):
    seq = np.asarray(seq)
    return float(np.mean(np.all(seq == 0, axis=2)))


def summary_features(seq, joints="all"):
    """Per-joint mean, SD, minimum and maximum over frames (the L3 rung's input)."""
    seq = np.asarray(seq)
    if joints == "hands":
        seq = seq[:, LHAND_IDX + RHAND_IDX]
    elif joints == "body":
        seq = seq[:, BODY_IDX]
    flat = seq.reshape(seq.shape[0], -1)
    return np.concatenate([flat.mean(0), flat.std(0), flat.min(0), flat.max(0)])


def mask_joints(seq, keep):
    """Set every joint outside `keep` to zero (hands-only and body-only components)."""
    seq = np.array(seq, copy=True)
    idx = {"hands": LHAND_IDX + RHAND_IDX, "body": BODY_IDX, "all": list(range(N_POINTS))}[keep]
    drop = [i for i in range(N_POINTS) if i not in idx]
    seq[:, drop] = 0.0
    return seq


# ---------------------------------------------------------------- data access
def load_live(cfg):
    """Live (or synthetic) GhSL keypoints: arrays X (N,T,54,2) and a metadata table."""
    import pandas as pd
    z = np.load(path(cfg, "live_npz"), allow_pickle=False)
    meta = pd.DataFrame({"instance": z["instance"], "signer": z["signer"], "sign": z["sign"], "rep": z["rep"]})
    return z["X"], meta


def rep_roles(cfg, signers, signs):
    """Seeded split of each signer's repetitions into adaptation and test. Fixed before collection."""
    rng = np.random.default_rng(int(cfg["seed"]) + 7919)
    reps = list(range(1, int(cfg["data"]["reps"]) + 1))
    n_test = int(cfg["data"]["test_reps"])
    roles = {}
    for s in sorted(signers):
        for g in sorted(signs):
            test = set(rng.choice(reps, size=n_test, replace=False).tolist())
            for r in reps:
                roles[(s, g, r)] = "test" if r in test else "adapt"
    return roles


def loso_folds(signers):
    """Leave one signer out. The next signer in the list is the inner signer for early stopping."""
    s = sorted(signers)
    return [(held, s[(i + 1) % len(s)]) for i, held in enumerate(s)]


def write_log(rows, name, cfg):
    import pandas as pd
    d = path(cfg, "logs_dir")
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    out = d / f"{name}.csv"
    df.to_csv(out, index=False)
    return out


def top5_string(scores, labels):
    order = np.argsort(-np.asarray(scores))[:5]
    return " ".join(str(labels[i]) for i in order)


def save_json(obj, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def say(msg):
    print(msg, flush=True)
