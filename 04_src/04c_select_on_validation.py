"""P2 selection for the WLASL100 rebuild: score every saved checkpoint on VALIDATION, keep the best,
then read TEST once for that checkpoint. Also records P1 (the code's own test-chosen pick) for the gap.

Run: python 04_src/04c_select_on_validation.py 03_configs/config.yaml
Output: 05_experiments/wlasl_rebuild.csv
NOT TESTED HERE: needs the cloned SPOTER repository, its checkpoints and the WLASL100 poses.
CHECK on day 1: the dataset class and evaluate() names in the cloned code (read spoter/utils.py).
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, say  # noqa: E402

SPOTER = ROOT / "02_data" / "external" / "spoter"


def main():
    cfg = load_config()
    sys.path.insert(0, str(SPOTER))
    try:
        import torch
        from torch.utils.data import DataLoader
        from datasets.czech_slr_dataset import CzechSLRDataset  # CHECK name in the cloned code
        from spoter.utils import evaluate  # CHECK: returns (correct, total, accuracy)
    except ImportError as e:
        sys.exit(f"Cannot import the SPOTER code ({e}). Run 01_get_data.py --code first, then CHECK the names.")
    w = cfg["wlasl_rebuild"]
    raw = ROOT / "02_data" / "raw" / "wlasl100"
    val = DataLoader(CzechSLRDataset(str(raw / w["val_csv"])), shuffle=False)
    test = DataLoader(CzechSLRDataset(str(raw / w["test_csv"])), shuffle=False)
    rows = []
    for seed in cfg["seeds"]:
        ckpts = sorted((SPOTER / "out-checkpoints" / f"wlasl100_seed{seed}").glob("*.pth"))
        if not ckpts:
            say(f"No checkpoints for seed {seed}. Skipped.")
            continue
        scored = []
        for c in ckpts:
            model = torch.load(c, map_location="cpu", weights_only=False)
            vc, vn, _ = evaluate(model, val, "cpu")
            tc, tn, _ = evaluate(model, test, "cpu")
            scored.append((vc / vn, tc, tn, c.name))
        best_val = max(scored, key=lambda r: r[0])
        best_test = max(scored, key=lambda r: r[1])
        rows.append({"seed": seed, "selection": "P2_validation", "test_correct": best_val[1], "test_n": best_val[2], "checkpoint": best_val[3]})
        rows.append({"seed": seed, "selection": "P1_test_as_released", "test_correct": best_test[1], "test_n": best_test[2], "checkpoint": best_test[3]})
    out = ROOT / "05_experiments" / "wlasl_rebuild.csv"
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["seed", "selection", "test_correct", "test_n", "checkpoint"])
        wr.writeheader()
        wr.writerows(rows)
    say(f"Wrote {out}. The gap between P1 and P2, in test videos, is the selection effect (Table 1).")


if __name__ == "__main__":
    main()
