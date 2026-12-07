"""Cost on the device (Table 4): latency, energy and cedis per recognition, from device logs.

Only rows tagged phase = measure count. Warm-up runs are dropped. Alpha and beta rows never reach results.
Energy per recognition = latency (s) x mean power (W) = joules. Cedi cost needs prices in the settings file.

Run: python 04_src/07_cost.py <settings.yaml>
Output: 06_results/tables/table4_cost.csv
Next: python 04_src/08_trust_list.py <settings.yaml>
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WATERMARK, is_demo, load_config, path, say  # noqa: E402


def measured_rows(dev, phase="measure"):
    dev = dev[(dev.phase == phase) & (~dev.warmup.astype(bool))].copy()
    dev["joules"] = dev.latency_s * dev.mean_power_w
    return dev


def main():
    cfg = load_config()
    dev = pd.read_csv(path(cfg, "device_log_csv"))
    n_all = len(dev)
    dev = measured_rows(dev, cfg["device"]["phase_for_results"])
    t = dev.groupby(["model", "capture_setting"]).agg(runs=("run", "count"), latency_s_mean=("latency_s", "mean"),
                                                        latency_s_sd=("latency_s", "std"), joules_mean=("joules", "mean"),
                                                        throttled_runs=("throttled", "sum"), max_temp_c=("cpu_temp_c", "max")).round(3)
    c = cfg.get("cost", {}) or {}
    if all(c.get(k) for k in ("hardware_total_cedis", "lifetime_recognitions", "electricity_cedis_per_kwh")):
        t["cedis_per_recognition"] = (c["hardware_total_cedis"] / c["lifetime_recognitions"]
                                      + t.joules_mean / 3.6e6 * c["electricity_cedis_per_kwh"]).round(5)
    else:
        t["cedis_per_recognition"] = "CHECK: set prices in the settings file"
    if is_demo(cfg):
        t["note"] = WATERMARK
    out = path(cfg, "tables_dir") / "table4_cost.csv"
    t.to_csv(out)
    say(f"Used {len(dev)} measure rows of {n_all} device rows (alpha, beta and warm-up rows dropped).")
    say(t.drop(columns=[c for c in ("note",) if c in t]).to_string())
    say("Next: python 04_src/08_trust_list.py " + cfg["_config_path"])


if __name__ == "__main__":
    main()
