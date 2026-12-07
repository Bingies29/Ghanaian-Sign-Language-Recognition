"""Session app on the Raspberry Pi 5: prompt a sign, capture keypoints, classify, show and speak the answer.

Started at power-on by services/ghsl-recogniser.service, or by hand:
  python 08_device/device_app/recogniser_app.py --signer S01 --plan 08_device/session_plan_S01.csv

The functions above main() are tested on any computer (tests/test_device_app.py).
The camera, MediaPipe and speech parts are NOT TESTED HERE (they need the Pi).
"""
import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np

DEVICE = Path(__file__).resolve().parents[1]


def session_plan(signs, reps, seed, adapt_reps=3):
    """Prompt order for one signer: every sign x every repetition, shuffled with a fixed seed.

    The roles of repetitions (adapt or test) follow 04_src/common.rep_roles. They are not decided here.
    """
    rng = np.random.default_rng(seed)
    rows = [(int(g), r) for g in signs for r in range(1, reps + 1)]
    order = rng.permutation(len(rows))
    return [{"order": i + 1, "gloss_id": rows[j][0], "rep": rows[j][1]} for i, j in enumerate(order)]


def write_plan(plan, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["order", "gloss_id", "rep"])
        w.writeheader()
        w.writerows(plan)


def decide(probs, labels, threshold):
    """Top gloss, or 'not sure' when the calibrated confidence is below the threshold."""
    probs = np.asarray(probs, dtype=float)
    i = int(probs.argmax())
    top5 = [labels[j] for j in np.argsort(-probs)[:5]]
    return (labels[i] if probs[i] >= threshold else "not sure"), float(probs[i]), top5


def speak(text):
    """Offline speech with espeak-ng if installed. Returns False when no speech engine is present."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return False
    subprocess.run([exe, text], check=False, timeout=10)
    return True


def main():  # NOT TESTED HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--setting", choices=["lite", "full"], default="lite")
    a = ap.parse_args()
    with open(a.plan) as f:
        plan = list(csv.DictReader(f))
    for row in plan:
        input(f"[{row['order']}/{len(plan)}] Show the prompt for gloss {row['gloss_id']}, rep {row['rep']}. Press Enter to record...")
        subprocess.run(["python", str(Path(__file__).parent / "capture.py"), "--signer", a.signer,
                        "--gloss", row["gloss_id"], "--rep", row["rep"], "--setting", a.setting], check=True)
    print("Session complete. Keypoints and the device log are in 02_data/live.")


if __name__ == "__main__":
    main()
