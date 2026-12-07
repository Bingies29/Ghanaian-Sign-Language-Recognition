"""Checks on the demo outputs: one scorer agrees with each script's own count, every method saw identical
instances, and every demo table carries the watermark. Skipped until run_demo.sh has produced logs."""
import json
from pathlib import Path

import pandas as pd
import pytest

import scorer

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "05_experiments" / "logs"
pytestmark = pytest.mark.skipif(not (LOGS / "main_pretrained.csv").exists(), reason="run the demo first")


def test_scorer_matches_training_script_count():
    own = json.loads((ROOT / "05_experiments" / "selfcheck.json").read_text())
    for key, (correct, total) in own.items():
        name, k = key.split("@k")
        log = pd.read_csv(LOGS / f"{name}.csv")
        c, n = scorer.counts(log[log.k == int(k)])
        assert (c, n) == (correct, total), key


def test_identical_instances_across_methods():
    ref = set(pd.read_csv(LOGS / "L5_matched.csv").query("k == 0").instance)
    for name in ("main_pretrained", "L1_floor", "L2b_lexicon_dtw", "L2b_device_dtw", "L3_all_joints",
                 "L4_paper_scratch", "L5_hands_only", "L5_body_only"):
        log = pd.read_csv(LOGS / f"{name}.csv")
        assert set(log[log.k == 0].instance) == ref, name


def test_test_signer_never_in_its_own_training():
    log = pd.read_csv(LOGS / "main_pretrained.csv")
    assert (log.signer == log.held_signer).all()


def test_demo_tables_are_watermarked():
    for f in (ROOT / "06_results" / "tables").glob("*.csv"):
        assert "SYNTHETIC DEMO DATA" in f.read_text(), f.name
