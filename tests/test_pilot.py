"""Pilot helpers (sim/pilot.py), the fist-check threshold rule and the stability power mode.
No camera, tracker or display."""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from sim import config, pilot
from sim.task import Trial


def load(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "checks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pooled_sd_ignores_block_means():
    rng = np.random.default_rng(0)
    blocks = [rng.normal(m, 0.3, 200) for m in (0.0, 1.0, 1.0, 0.0)]     # big "condition" difference
    r = pilot.pooled_within_block_sd(blocks)
    assert abs(r["sd"] - 0.3) < 0.02 and r["dof"] == 796 and r["n_blocks"] == 4
    shifted = pilot.pooled_within_block_sd([b + 5 * i for i, b in enumerate(blocks)])
    assert abs(shifted["sd"] - r["sd"]) < 1e-12
    assert pilot.pooled_within_block_sd([[1.0]])["sd"] is None


def _trial(i, on, acq, success=True, end=None):
    return Trial(i, 0, (7.8, 0), on, (0, 0), [acq] if success else [], success,
                 end if end is not None else (acq + 25 if success else on + 499), acq if success else -1)


def test_trial_log_times_exclusion_and_timeout():
    trials = [_trial(0, 10, 60), _trial(1, 200, -1, success=False), _trial(2, 800, 850)]
    tracked = np.ones(1000, bool)
    tracked[800:830] = False                          # 30 of 76 ticks lost: excluded
    lt = pilot.trial_log_times(trials, tracked, 10.0)
    assert np.allclose(lt, [np.log(1.0), np.log(10.0)])


def test_hand_control_summary_refuses_decoder_blocks():
    trials = [_trial(0, 10, 60), _trial(1, 200, 260), _trial(2, 400, -1, success=False)]
    s = pilot.hand_control_summary("hand", trials, 10.0)
    assert s["n"] == 3 and abs(s["success_rate"] - 2 / 3) < 1e-12 and abs(s["median_acq_time_s"] - 1.2) < 1e-12
    with pytest.raises(PermissionError, match="hand-control blocks only"):
        pilot.hand_control_summary("decoder", trials, 10.0)


def test_jitter_and_codes():
    rng = np.random.default_rng(1)
    p = np.c_[rng.normal(0, 0.1, 500), rng.normal(0, 0.1, 500)]
    assert abs(pilot.jitter_sd(p) - 0.1) < 0.01
    order, key = pilot.abba_codes(np.random.default_rng(2))
    a, b = order[0], order[1]
    assert order == [a, b, b, a] and a != b and set(key.values()) == {"stored", "refit"}


def test_pilot_limits():
    assert pilot.SESSIONS == ("P1", "P2", "P3") and pilot.MAX_TUNING_BLOCKS == 4
    a = SimpleNamespace(gain=25.0, radius=1.2, min_cutoff=None, beta=0.1, fist_ratio=1.25)
    tr, P = pilot.params_from_args(a)
    assert tr["gain_cm_per_unit"] == 25 and tr["fist_ratio"] == 1.25 and tr["one_euro_beta"] == 0.1
    assert P["target_radius_cm"] == P["center_radius_cm"] == 1.2
    assert tr["one_euro_min_cutoff"] == config.TRACKING["one_euro_min_cutoff"]


def test_fist_threshold_rule_and_rates():
    fc = load("fist_check")
    open_r = list(np.linspace(1.6, 2.2, 100)) + [None]
    fist_r = list(np.linspace(0.8, 1.2, 100))
    th = fc.choose_threshold(open_r, fist_r)
    assert abs(th["threshold"] - (np.percentile(fist_r, 99) + np.percentile(open_r[:-1], 1)) / 2) < 1e-4
    assert th["overlap"] is False
    assert fc.choose_threshold([1.0, 1.1], [1.2, 1.3])["overlap"] is True
    r = fc.rates([2.0] * 99 + [1.0], [1.0] * 95 + [1.8] * 3 + [None] * 2, 1.4)
    assert abs(r["false_clutch_rate"] - 0.01) < 1e-12 and abs(r["missed_clutch_rate"] - 0.05) < 1e-12
    assert r["pass"] is True


def test_fist_evaluate_refuses_uncommitted_threshold(tmp_path, monkeypatch):
    fc = load("fist_check")
    monkeypatch.setattr(fc, "THRESHOLD_OUT", tmp_path / "th.json")
    (tmp_path / "th.json").write_text('{"threshold": 1.111}')
    with pytest.raises(SystemExit, match="not the tuning-set threshold"):
        fc.evaluate()


def test_stability_power_rule():
    pw = load("power")
    assert pw.STABILITY["target_power"] == 0.80 and pw.STABILITY["multiple"] == 8
    assert pw.cap_per_block(seconds_per_trial=6.0, fixed_minutes=8.0) == 48     # (30-8)*60/24 = 55 -> 48
    fake = lambda sd, n: {24: 0.5, 32: 0.7, 40: 0.82}.get(n, 0.9)
    r = pw.required_per_block(0.3, cap=48, power_fn=fake)
    assert r["per_block"] == 40 and r["per_condition"] == 80 and r["remedy"] == "raise trials"
    r = pw.required_per_block(0.3, cap=32, power_fn=fake)
    assert r["remedy"] == "stability arm descriptive" and r["per_block"] == 32
    assert pw.required_per_block(0.3, cap=48, power_fn=lambda sd, n: 0.95)["remedy"] == "none"
    # the real power function: small SD -> stable resolved; large SD -> not
    assert pw.stability_power(0.05, 24, reps=20, n_boot=300) >= 0.9
    assert pw.stability_power(0.8, 24, reps=20, n_boot=300) <= 0.3


def test_pool_pilot():
    pw = load("power")
    u = lambda sd, dof: {"closed_loop_pooled": {"blinded_log_t_sd": {"sd": sd, "dof": dof}, "seconds_per_trial": 5.0,
                                                "rest_seconds": [60, 60, 90]},
                         "practice_minutes": 1.5, "calibration": {"minutes": 3.0}, "fit_seconds": {"adaptive_Kalman": 6.0}}
    pp = pw.pool_pilot([u(0.3, 90), u(0.4, 90)])
    assert abs(pp["sd"] - np.sqrt((0.09 + 0.16) / 2)) < 1e-12
    assert abs(pp["fixed_minutes"] - (1.5 + 3.0 + 0.1 + 3.5)) < 1e-12
