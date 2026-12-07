"""Device logs with a phase tag (alpha, beta, measure) and a health logger. No user data in health rows.

Only rows tagged measure can reach results (04_src/07_cost.py filters them). The phase comes from the file
08_device/PHASE, which the device lead sets at each gate. Never edit, invent or top up a log row.
"""
import csv
import subprocess
import time
from pathlib import Path

PHASES = ("alpha", "beta", "measure")
DEVICE_DIR = Path(__file__).resolve().parents[1]


def current_phase(phase_file=None):
    f = Path(phase_file) if phase_file else DEVICE_DIR / "PHASE"
    phase = f.read_text().strip() if f.exists() else "alpha"
    if phase not in PHASES:
        raise ValueError(f"Unknown phase '{phase}' in {f}. Use one of {PHASES}.")
    return phase


def read_temp_c(thermal="/sys/class/thermal/thermal_zone0/temp"):
    try:
        return round(int(Path(thermal).read_text().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def read_throttled():
    """Raspberry Pi firmware flag. Returns None off the Pi."""
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1] != "0x0"
    except (OSError, subprocess.SubprocessError):
        return None


def health_row():
    load1 = None
    try:
        import os
        load1 = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        pass
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "cpu_temp_c": read_temp_c(), "throttled": read_throttled(), "load1": load1}


class DeviceLog:
    FIELDS = ["time", "phase", "session_id", "signer", "prompt_gloss", "rep", "role", "model", "capture_setting",
              "run", "warmup", "latency_s", "mean_power_w", "cpu_temp_c", "throttled", "top5", "missing_rate", "keypoint_file"]

    def __init__(self, path, phase_file=None):
        self.path = Path(path)
        self.phase = current_phase(phase_file)
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()

    def write(self, **row):
        row = {k: row.get(k) for k in self.FIELDS}
        row["phase"] = self.phase
        row["time"] = row["time"] or time.strftime("%Y-%m-%dT%H:%M:%S")
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()
