"""Known-answer 1: the read-only loader reproduces motor-decoding's cached day-0 arrays bit for
bit, and E's 75-channel set."""
import json

import numpy as np
import pytest

from sim import config, data

MD_NPZ = config.MD_CACHE / "sub-M_ses-CO-20140203_behavior+ecephys_bin20ms_bin_end.npz"


@pytest.fixture(scope="module")
def s0():
    return data.session(0)


def test_bit_identical_to_motor_decoding_cache(s0):
    if not MD_NPZ.exists():
        pytest.skip("motor-decoding cache not present")
    z = np.load(MD_NPZ, allow_pickle=False)
    for k in ("spikes", "velocity", "position", "trial_ids", "t", "unit_array", "unit_bank", "unit_label"):
        assert np.array_equal(z[k], s0[k]), k
        assert z[k].dtype == s0[k].dtype, k


def test_e_channel_set():
    labels, keep = data.day0_channels()
    sel = json.loads((config.MD_ROOT / "results" / "drift_day0_selection.json").read_text())
    assert len(labels) == sel["n_channels"] == 75
    assert len(keep) == sel["n_electrodes"] == 192


def test_target_layout():
    xy, dist = data.target_layout(0)
    assert xy.shape == (8, 2)
    assert 7.0 < dist < 8.5
    assert np.allclose(np.hypot(*xy.T), dist)


def test_get_session_is_disabled():
    from vendor.motor_decoding import data as md
    with pytest.raises(RuntimeError):
        md.get_session(data.nwb_path(0))
