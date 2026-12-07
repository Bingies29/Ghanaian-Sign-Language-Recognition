"""Capture one sign on the Raspberry Pi 5, keep keypoints only, then classify (capture-then-classify).

Run on the Pi: python 08_device/device_app/capture.py --signer S01 --gloss 7 --rep 3 --setting lite
Frames are processed in memory and never written to storage. Only the 54-point keypoints are saved.
NOT TESTED HERE: needs the Pi, Camera Module 3, picamera2 and mediapipe (Appendix B, Part 2).
"""
import argparse
import time
from pathlib import Path

import numpy as np

from device_log import DeviceLog, health_row
from keypoints54 import from_mediapipe

OUT = Path(__file__).resolve().parents[2] / "02_data" / "live"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True)
    ap.add_argument("--gloss", required=True, type=int)
    ap.add_argument("--rep", required=True, type=int)
    ap.add_argument("--setting", choices=["lite", "full"], default="lite")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()

    import mediapipe as mp  # installed on the Pi only
    from picamera2 import Picamera2

    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    complexity = 0 if a.setting == "lite" else 1
    frames = []
    t0 = time.time()
    with mp.solutions.holistic.Holistic(model_complexity=complexity, refine_face_landmarks=False) as hol:
        while time.time() - t0 < a.seconds:
            frame = cam.capture_array()
            frames.append(from_mediapipe(hol.process(frame)))  # the frame itself is dropped here
    cam.stop()
    kp = np.stack(frames)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a.signer}_g{a.gloss:03d}_r{a.rep}.npy"
    np.save(OUT / name, kp)
    h = health_row()
    log = DeviceLog(OUT / "device_log.csv")
    log.write(signer=a.signer, prompt_gloss=a.gloss, rep=a.rep, capture_setting=a.setting, latency_s=round(time.time() - t0, 3),
              cpu_temp_c=h["cpu_temp_c"], throttled=h["throttled"], missing_rate=float(np.mean(np.all(kp == 0, axis=2))), keypoint_file=name)
    log.close()
    print(f"Saved {name}: {len(kp)} frames of keypoints. No video was stored.")


if __name__ == "__main__":
    main()
