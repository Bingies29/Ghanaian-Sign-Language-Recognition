"""Consent rule, I-CVI, device data contract, phase filter and release refusal."""
import numpy as np
import pandas as pd
import pytest

from device_log import DeviceLog, current_phase
from icvi import icvi_table
from import_forms import apply_consent
from keypoints54 import to54


def test_consent_rule_drops_incomplete_and_keeps_share_flag():
    df = pd.DataFrame({"consent1": [1, 1, 1], "consent2": [1, 1, 1], "consent3": [1, 0, 1], "consent4": [1, 1, 1],
                       "consent5": ["yes", "yes", "yes"], "share6": [0, 1, 1], "age_band": ["18-24", "25-34", "35-44"]})
    out, dropped = apply_consent(df)
    assert dropped == 1 and len(out) == 2
    assert list(out.share6) == [False, True]  # box 6 never removes a row


def test_consent_rule_refuses_partial_columns():
    with pytest.raises(ValueError):
        apply_consent(pd.DataFrame({"consent1": [1], "consent2": [1]}))


def test_icvi_textbook():
    # 6 experts, 5 rate 3 or 4: I-CVI .833, kept
    df = pd.DataFrame({"expert_id": range(6), "sign": "book", "relevance": [4, 4, 3, 3, 4, 2]})
    t, s = icvi_table(df)
    assert t.I_CVI.iloc[0] == pytest.approx(0.833, abs=1e-3) and bool(t.keep.iloc[0])
    assert t.modified_kappa.iloc[0] == pytest.approx(0.82, abs=0.01)


def test_mediapipe_mapping_and_neck():
    pose = np.zeros((33, 2), dtype=np.float32)
    pose[11], pose[12], pose[0] = (0.6, 0.4), (0.4, 0.4), (0.5, 0.2)
    kp = to54(pose, None, np.ones((21, 2)))
    assert kp.shape == (54, 2)
    assert np.allclose(kp[1], (0.5, 0.4))    # neck = midpoint of shoulders
    assert np.allclose(kp[6], (0.4, 0.4))    # rightShoulder = pose 12
    assert kp[12:33].sum() == 0 and kp[33:].sum() == 42  # left hand missing, right hand present


def test_phase_tag_and_filter(tmp_path):
    (tmp_path / "PHASE").write_text("beta")
    assert current_phase(tmp_path / "PHASE") == "beta"
    log = DeviceLog(tmp_path / "log.csv", phase_file=tmp_path / "PHASE")
    log.write(model="m", run=1, warmup=False, latency_s=1.0, mean_power_w=5.0)
    log.close()
    from importlib import import_module
    cost = import_module("07_cost")
    rows = pd.read_csv(tmp_path / "log.csv")
    assert len(cost.measured_rows(rows)) == 0  # beta rows never reach results
    (tmp_path / "PHASE").write_text("party")
    with pytest.raises(ValueError):
        current_phase(tmp_path / "PHASE")
