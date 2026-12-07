"""Rebuild SPOTER on WLASL100 with the released code (Supporting objective A, Table 1).

Two pipelines per seed, as fixed in the proposal:
  P1 as released: checkpoint chosen by the code (highest TEST accuracy)
  P2 leakage-safe: checkpoint chosen on the official VALIDATION split only, test read once
The released code chooses on test inside train.py, so P2 evaluates the saved checkpoints on validation here.

Run (real study, after 01_get_data.py --code --wlasl):
  python 04_src/04b_rebuild_wlasl.py 03_configs/config.yaml --print-commands
Output: 05_experiments/wlasl_rebuild.csv (seed, selection, test_correct, test_n)
NOT TESTED HERE: needs the cloned repository and the WLASL100 poses.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_config, say  # noqa: E402


def commands(cfg):
    w = cfg["wlasl_rebuild"]
    raw = ROOT / "02_data" / "raw" / "wlasl100"
    for seed in cfg["seeds"]:
        yield (f"cd 02_data/external/spoter && python -m train --experiment_name wlasl100_seed{seed} "
               f"--num_classes 100 --seed {seed} --epochs {w['epochs']} --lr {w['lr']} "
               f"--training_set_path {raw / w['train_csv']} --validation_set from-file "
               f"--validation_set_path {raw / w['val_csv']} --testing_set_path {raw / w['test_csv']}")


def main():
    cfg = load_config()
    if "--print-commands" in sys.argv or cfg.get("mode") == "demo":
        say("Commands for the WLASL100 rebuild (one per seed). Do not pass --gaussian_std: the code reads it as an integer.")
        for c in commands(cfg):
            say("  " + c)
        say("Then: python 04_src/04c_select_on_validation.py <settings.yaml>  (scores every saved checkpoint on validation)")
        return


if __name__ == "__main__":
    main()
