"""The pre-registered effect-size procedure (checks/effect_update.py) runs end to end on day 0
plus the TEST-ONLY synthetic drift (never a later recording day), and refuses before E reports."""
import importlib.util

import numpy as np
import pytest

from sim import build_encoding, config, data, dryrun


def load():
    spec = importlib.util.spec_from_file_location("effect_update", config.ROOT / "checks" / "effect_update.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_refuses_before_e_reports():
    m = load()
    assert config.E_REPORTED_COMMIT is None
    with pytest.raises(SystemExit, match="E has not reported"):
        m.e_kept_fraction()
    with pytest.raises(PermissionError, match="blind guard"):
        m.guards.check_day(m.LATE_DAY)


def test_procedure_runs_on_synthetic_drift():
    m = load()
    enc0 = build_encoding.load_for_day(0)
    encl = dryrun.drift_model(enc0, 508)                  # synthetic, test only
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    cells, offl = m.simulate_effect(enc0, encl, targets, P, n_blocks=2, n_trials=8)
    assert set(cells) == {"F_0", "A_0", "F_late", "A_late"} and all(len(c) == 2 for c in cells.values())
    eff = m.effect(cells, n_boot=200)
    assert np.isfinite(eff["delta"]) and eff["ci95"][0] <= eff["delta"] <= eff["ci95"][1]
    assert abs(eff["effect_slope"] - eff["delta"] / np.log10(509)) < 1e-12
    assert 0 < offl["fixed_offline_r2_day0"] <= 1
    assert m.design_days() == (0, 0, 0, 0, 508, 508, 508)        # endpoint design (Willa 2026-11-11)
    assert 0 <= m.interaction_power(m.design_days(), 0.05, 0.3, 24, 0.05, 1, reps=5, n_boot=100) <= 1
