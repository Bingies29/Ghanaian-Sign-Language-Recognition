"""Make synthetic data for the demo: GhSL-like signs, an ASL-like source set, lexicon references,
a hearing-teacher sheet and a device log. Nothing here is real. Every table made from it is a rehearsal.

Run: python 04_src/make_demo_data.py 03_configs/config_demo.yaml
Next: python 04_src/02_prepare.py 03_configs/config_demo.yaml
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import N_POINTS, BODY_IDX, LHAND_IDX, RHAND_IDX, load_config, path, rep_roles, save_json, say  # noqa: E402


def base_skeleton(rng):
    """A rough upright signer in image coordinates (x right, y down), frame 0 to 1."""
    sk = np.zeros((N_POINTS, 2), dtype=np.float32)
    body = {0: (0.50, 0.25), 1: (0.50, 0.36), 2: (0.47, 0.23), 3: (0.53, 0.23), 4: (0.45, 0.24), 5: (0.55, 0.24),
            6: (0.40, 0.38), 7: (0.60, 0.38), 8: (0.36, 0.52), 9: (0.64, 0.52), 10: (0.40, 0.62), 11: (0.60, 0.62)}
    for i, xy in body.items():
        sk[i] = xy
    for idx, wrist in ((LHAND_IDX, 11), (RHAND_IDX, 10)):
        offs = rng.normal(0, 0.02, size=(len(idx), 2))
        sk[idx] = sk[wrist] + offs
    return sk


def sign_template(rng, frames):
    """A sign = a hand trajectory plus a hand shape, as offsets over time."""
    t = np.linspace(0, 1, frames)[:, None]
    a, b = rng.normal(0, 0.05, 2), rng.normal(0, 0.04, 2)
    traj = a * np.sin(np.pi * t * rng.uniform(1, 3)) + b * t
    shape = rng.normal(0, 0.006, size=(2 * 21, 2))  # small sign-specific hand shape: signs are confusable
    return traj.astype(np.float32), shape.astype(np.float32)


def render(sk, traj, shape, signer_style, rng, noise=0.015, p_missing=0.06):
    frames = traj.shape[0]
    seq = np.repeat(sk[None], frames, axis=0)
    hands = LHAND_IDX + RHAND_IDX
    traj = traj + signer_style.get("drift", 0) * np.linspace(0, 1, frames)[:, None]
    seq[:, RHAND_IDX] += traj[:, None, :]
    seq[:, [10]] += traj[:, None, :]
    seq[:, hands] += shape[None] * signer_style["shape_gain"] + rng.normal(0, 0.006, size=(len(hands), 2))
    seq += signer_style["shift"]
    seq = (seq - 0.5) * signer_style["scale"] + 0.5
    seq += rng.normal(0, noise, size=seq.shape).astype(np.float32)
    for t in range(frames):  # hands drop out now and then, as on a real camera
        if rng.random() < p_missing:
            seq[t, LHAND_IDX if rng.random() < 0.5 else RHAND_IDX] = 0.0
    return seq


def make_set(rng, n_signers, templates, reps, frames, sk):
    X, signer, sign, rep = [], [], [], []
    for s in range(n_signers):
        style = {"shift": rng.normal(0, 0.03, 2).astype(np.float32), "scale": float(rng.uniform(0.85, 1.15)),
                 "shape_gain": float(rng.uniform(0.4, 1.6)), "drift": rng.normal(0, 0.04, 2).astype(np.float32)}
        for g, (traj, shape) in enumerate(templates):
            for r in range(1, reps + 1):
                X.append(render(sk, traj * rng.uniform(0.85, 1.15), shape, style, rng))
                signer.append(f"S{s + 1:02d}"), sign.append(g), rep.append(r)
    return np.stack(X).astype(np.float32), np.array(signer), np.array(sign), np.array(rep)


def main():
    cfg = load_config()
    d = cfg["data"]
    rng = np.random.default_rng(int(cfg["seed"]))
    out = path(cfg, "data_dir")
    out.mkdir(parents=True, exist_ok=True)
    frames, sk = int(d["frames"]), base_skeleton(rng)

    # Source language: its own signs. The first half are related to target signs (shared links, as GhSL has with ASL).
    tgt = [sign_template(rng, frames) for _ in range(int(d["n_signs"]))]
    for i in range(1, len(tgt), 2):  # pairs share a movement and differ mainly in hand shape, as real confusable signs do
        tgt[i] = (tgt[i - 1][0] + rng.normal(0, 0.012, tgt[i - 1][0].shape).astype(np.float32), tgt[i][1])
    src = []
    for i in range(int(d["source_signs"])):
        if i < len(tgt) // 2:
            traj, shape = tgt[i]
            src.append((traj + rng.normal(0, 0.03, traj.shape).astype(np.float32), shape))
        else:
            src.append(sign_template(rng, frames))
    Xs, ss, gs, rs = make_set(rng, int(d["source_signers"]), src, 4, frames, sk)
    np.savez_compressed(path(cfg, "source_npz"), X=Xs, signer=ss, sign=gs, rep=rs, instance=np.arange(len(Xs)))

    X, signer, sign, rep = make_set(rng, int(d["n_signers"]), tgt, int(d["reps"]), frames, sk)
    np.savez_compressed(path(cfg, "live_npz"), X=X, signer=signer, sign=sign, rep=rep, instance=np.arange(len(X)))

    # Lexicon: one reference per sign from a different "estimator" (extra noise), as with OpenPose.
    ref = np.stack([render(sk, traj, shape, {"shift": np.zeros(2, np.float32), "scale": 1.0, "shape_gain": 1.0}, rng, noise=0.02)
                    for traj, shape in tgt])
    np.savez_compressed(path(cfg, "lexicon_npz"), X=ref, sign=np.arange(len(tgt)))

    # Hearing-teacher sheet: one guess per test repetition. Right about a third of the time, often "don't know".
    roles = rep_roles(cfg, set(signer), set(sign.tolist()))
    rows = []
    for i in range(len(X)):
        if roles[(signer[i], int(sign[i]), int(rep[i]))] != "test":
            continue
        u = rng.random()
        guess = int(sign[i]) if u < 0.33 else ("dont_know" if u < 0.7 else int(rng.integers(0, len(tgt))))
        rows.append({"instance": int(i), "signer": signer[i], "sign": int(sign[i]), "rep": int(rep[i]),
                     "teacher_id": f"T{int(rng.integers(1, 4))}", "guess": guess,
                     "session_date": "2027-03-1" + str(int(rng.integers(0, 9))), "seconds_to_answer": round(float(rng.uniform(2, 9)), 1)})
    pd.DataFrame(rows).to_csv(path(cfg, "teacher_csv"), index=False)

    # Device log: per-recognition cost rows with a phase tag. Only "measure" rows may reach results.
    dev = []
    for model in ("main_pretrained", "L5_matched", "L3_all_joints", "L2b_device_dtw"):
        for setting in ("lite", "full"):
            for run in range(1, 31):
                phase = "alpha" if run <= 5 else "measure"
                lat = rng.normal(2.1 if setting == "lite" else 4.6, 0.3)
                watts = rng.normal(6.5 if setting == "lite" else 8.2, 0.4)
                dev.append({"phase": phase, "model": model, "capture_setting": setting, "run": run,
                            "warmup": run <= 2, "latency_s": round(lat, 3), "mean_power_w": round(watts, 3),
                            "cpu_temp_c": round(float(rng.normal(62, 4)), 1), "throttled": False})
    pd.DataFrame(dev).to_csv(path(cfg, "device_log_csv"), index=False)

    save_json({"note": "hidden truth for the demo", "source_related_signs": list(range(len(tgt) // 2))}, out / "demo_truth.json")
    say(f"Synthetic data written to {out}: {len(X)} GhSL instances, {len(Xs)} source instances.")
    say("Next: python 04_src/02_prepare.py 03_configs/config_demo.yaml")


if __name__ == "__main__":
    main()
