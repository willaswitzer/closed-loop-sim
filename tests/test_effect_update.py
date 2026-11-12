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


def test_refuses_before_e_reports(monkeypatch):
    m = load()
    monkeypatch.setattr(config, "E_REPORTED_COMMIT", None)       # the pre-report state (E reported 3276336)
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
    assert abs(eff["effect_slope"] - eff["delta"] / np.log10(1 + config.H11A_LATE_DAY)) < 1e-12
    assert 0 < offl["fixed_offline_r2_day0"] <= 1
    assert m.design_days() == (0, 0, 0, 0) + (config.H11A_LATE_DAY,) * 3        # endpoint design (Willa 2026-11-11)
    assert 0 <= m.interaction_power(m.design_days(), 0.05, 0.3, 24, 0.05, 1, reps=5, n_boot=100) <= 1


def test_cell_order_does_not_matter_and_fixed_decoder_is_untouched(monkeypatch):
    """Audit after the power-check drift bug (Willa 2026-11-11): the four cells give identical
    per-cell results whichever runs first, and the fixed decoder's parameters are bit-identical
    before and after the adaptive cells run. Day 0 + TEST-ONLY synthetic drift."""
    m = load()
    enc0 = build_encoding.load_for_day(0)
    encl = dryrun.drift_model(enc0, 508)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)

    snaps = []
    real_closed_loop = m.closed_loop

    def spy(enc, dec, seed, *a, **k):            # snapshot the fixed decoder's arrays around every cell
        out = real_closed_loop(enc, dec, seed, *a, **k)
        snaps.append((seed, fixed_arrays()))
        return out
    holder = {}
    real_calibration = m.calibration

    def cal(enc, seed, *a, **k):
        dec, c = real_calibration(enc, seed, *a, **k)
        if seed == m.SEED_BASE + 1:
            holder["fixed"] = dec
            holder["before"] = fixed_arrays_of(dec)
        return dec, c

    def fixed_arrays_of(dec):
        return [np.array(x, copy=True) for x in dec._arrays()] + [dec.keep.copy()]

    def fixed_arrays():
        return fixed_arrays_of(holder["fixed"])
    monkeypatch.setattr(m, "calibration", cal)
    monkeypatch.setattr(m, "closed_loop", spy)

    a, offa = m.simulate_effect(enc0, encl, targets, P, n_blocks=2, n_trials=6)
    fp_a = offa["fixed_decoder"].fingerprint()
    b, offb = m.simulate_effect(enc0, encl, targets, P, n_blocks=2, n_trials=6,
                                order=("A_late", "F_late", "A_0", "F_0"))
    assert list(a) == list(b) == list(m.CELL_ORDER)
    for k in m.CELL_ORDER:
        assert len(a[k]) == len(b[k]) and all(np.array_equal(x, y) for x, y in zip(a[k], b[k])), k
    assert offa["simulator_kept_fraction"] == offb["simulator_kept_fraction"]
    assert offb["fixed_decoder"].fingerprint() == fp_a
    for seed, arrs in snaps:                     # after every cell, including the adaptive ones
        assert all(np.array_equal(x, y) for x, y in zip(arrs, holder["before"])), seed
    with pytest.raises(ValueError):
        m.simulate_effect(enc0, encl, targets, P, n_blocks=1, n_trials=2, order=("F_0", "A_0"))


def _fake_e(r2_late):
    summ = [{"variant": v, "quantity": "day-0 test R²", "decoder": "Kalman", "value": "0.40"}
            for v in ("all units", "without duplicates (rule 13)")]
    sess = []
    for v in ("all units", "without duplicates (rule 13)"):
        sess += [{"variant": v, "session": "ses-CO-20140217", "day": "14", "group": "early", "decoder": "Kalman",
                  "condition": "naive", "value": "0.312", "note": "K 9.99"},
                 {"variant": v, "session": "ses-CO-20150626", "day": "508", "group": "late", "decoder": "Kalman",
                  "condition": "naive", "value": str(r2_late), "note": "K 9.99"}]
    return {"drift_sessions.csv": sess, "drift_summary.csv": summ}


def test_k_from_r2_columns_and_report_check(monkeypatch):
    m = load()
    monkeypatch.setattr(config, "E_REPORTED_COMMIT", "x")
    monkeypatch.setattr(m, "LATE_DAY", 508)
    fake = _fake_e(-0.012)                                     # late K -0.03, early K 0.78, day-0 R² 0.40
    monkeypatch.setattr(m, "_e_csv", lambda name: fake[name])
    monkeypatch.setattr(m, "E_REPORT_KALMAN", {"day0_r2": 0.40, "early_mean_K": 0.78, "late_mean_K": -0.03})
    k = m.e_kept_fraction()
    assert abs(k["K"] - (-0.012 / 0.40)) < 1e-12                # from the R² columns, not the note ("K 9.99")
    fake2 = _fake_e(0.02)                                      # late K 0.05 != stated -0.03
    monkeypatch.setattr(m, "_e_csv", lambda name: fake2[name])
    with pytest.raises(SystemExit, match="does not match E's report"):
        m.e_kept_fraction()
