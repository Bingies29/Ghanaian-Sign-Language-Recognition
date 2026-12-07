"""Device-side logic that can be tested away from the Pi."""
import numpy as np
import pandas as pd
import pytest

from build_live_npz import build
from device_log import read_temp_c
from recogniser_app import decide, session_plan


def test_session_plan_complete_fixed_and_shuffled():
    p1 = session_plan([0, 1, 2], reps=5, seed=11)
    p2 = session_plan([0, 1, 2], reps=5, seed=11)
    assert p1 == p2 and len(p1) == 15
    assert {(r["gloss_id"], r["rep"]) for r in p1} == {(g, r) for g in range(3) for r in range(1, 6)}
    assert [r["gloss_id"] for r in p1] != sorted(r["gloss_id"] for r in p1)


def test_decide_not_sure_below_threshold():
    labels = ["book", "read", "write", "pen", "board", "sit"]
    assert decide([0.1, 0.7, 0.1, 0.05, 0.03, 0.02], labels, 0.5)[0] == "read"
    out, conf, top5 = decide([0.3, 0.25, 0.2, 0.15, 0.05, 0.05], labels, 0.5)
    assert out == "not sure" and conf == pytest.approx(0.3) and len(top5) == 5


def test_build_live_keeps_measure_rows_only(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i, phase in enumerate(["alpha", "beta", "measure", "measure"]):
        name = f"S0{i}_g001_r1.npy"
        np.save(tmp_path / name, rng.normal(size=(12, 54, 2)).astype(np.float32))
        rows.append({"phase": phase, "signer": f"S0{i}", "prompt_gloss": 1, "rep": 1, "keypoint_file": name})
    pd.DataFrame(rows).to_csv(tmp_path / "device_log.csv", index=False)
    out, n = build(tmp_path)
    z = np.load(out)
    assert n == 2 and set(z["signer"]) == {"S02", "S03"}


def test_build_live_rejects_wrong_shape(tmp_path):
    np.save(tmp_path / "S01_g001_r1.npy", np.zeros((10, 33, 2), dtype=np.float32))
    pd.DataFrame([{"phase": "measure", "signer": "S01", "prompt_gloss": 1, "rep": 1, "keypoint_file": "S01_g001_r1.npy"}]).to_csv(tmp_path / "device_log.csv", index=False)
    with pytest.raises(ValueError):
        build(tmp_path)


def test_temperature_reader(tmp_path):
    f = tmp_path / "temp"
    f.write_text("61250\n")
    assert read_temp_c(f) == 61.2 or read_temp_c(f) == 61.3
    assert read_temp_c(tmp_path / "missing") is None
