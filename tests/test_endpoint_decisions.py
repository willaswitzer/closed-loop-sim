"""Late-day fallback (sim/endpoint.py) and the pre-freeze power-decision rules
(checks/power_decisions.py), with fake power functions. Willa 2026-11-11, pre-registered."""
import importlib.util

import pytest

from sim import config, endpoint


def load(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "checks" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _gates(g2=True, g3=True, g5=True, g1=0.31, g4=(1.0, 2.5)):
    return {"G2_pseudo_r2": {"pass": g2}, "G3_mean_rate": {"pass": g3}, "G5_decoder": {"pass": g5},
            "G1_psth": {"median_r": g1, "pass": False}, "G4_shared_noise": {"ratio": list(g4), "pass": False}}


def test_qualification_rule():
    assert abs(endpoint.G1_MIN - 0.257) < 1e-12 and abs(endpoint.G4_MAX - 3.04) < 1e-12
    assert endpoint.qualifies(_gates())[0]                                    # day-0-like: qualifies
    assert endpoint.qualifies(_gates(g1=0.257, g4=(3.04,)))[0]                # at both bounds
    ok, why = endpoint.qualifies(_gates(g1=0.25))
    assert not ok and "G1" in why[0]
    assert not endpoint.qualifies(_gates(g4=(1.0, 3.1)))[0]
    for k in ("g2", "g3", "g5"):
        assert not endpoint.qualifies(_gates(**{k: False}))[0]                 # gates day 0 passes must pass


NONE_MISSING = lambda d: []


def test_candidates_are_e_late_group_only():
    assert endpoint.CANDIDATES == [508, 463] and config.H11A_LATE_DAY in endpoint.CANDIDATES
    assert 144 in endpoint.EXCLUDED and 144 not in endpoint.CANDIDATES


def test_late_day_fallback():
    assert endpoint.choose({}, NONE_MISSING) == (None, 508)                  # build and check 508 first
    d, why = endpoint.choose({508: _gates()}, NONE_MISSING)
    assert d == 508 and why == "day 508 qualifies"
    assert endpoint.choose({508: _gates(g5=False)}, NONE_MISSING) == (None, 463)
    d, why = endpoint.choose({508: _gates(g5=False), 463: _gates()}, NONE_MISSING)
    assert d == 463 and why.startswith("fallback") and "day 508: G5_decoder fails" in why


def test_early_day_never_chosen():
    """No fallback below E's late group, even when an early day's model would qualify."""
    results = {508: _gates(g3=False), 463: _gates(g1=0.2), 303: _gates(), 32: _gates(), 14: _gates()}
    with pytest.raises(SystemExit, match="late group qualifies: stop and report"):
        endpoint.choose(results, NONE_MISSING)


def test_day_missing_an_array_is_excluded():
    counts = {0: {"electrode_group_M1": 96, "electrode_group_PMd": 96},
              508: {"electrode_group_M1": 96},                               # PMd missing (like 2014-06-27)
              463: {"electrode_group_M1": 96, "electrode_group_PMd": 90}}    # fewer electrodes: drift, stays
    missing = lambda d: endpoint.missing_arrays(d, counts=lambda x: counts[x])
    assert missing(508) == ["electrode_group_PMd"] and missing(463) == []
    d, why = endpoint.choose({508: _gates(), 463: _gates()}, missing)        # 508 excluded before its gates count
    assert d == 463 and "day 508: excluded, lacks array(s) electrode_group_PMd" in why
    assert endpoint.choose({}, missing) == (None, 463)                        # 508 is never built


def test_low_ratio_model_rejected():
    ok, why = endpoint.qualifies(_gates(g4=(0.45, 1.2)))
    assert not ok and "G4 min ratio 0.45 < 0.50" in why
    assert endpoint.qualifies(_gates(g4=(0.5, 3.04)))[0]


def test_array_check_reads_day0_and_is_blind_guarded(monkeypatch):
    monkeypatch.setattr(endpoint.config, "E_REPORTED_COMMIT", None)  # the pre-report state (E reported 3276336)
    c0 = endpoint.array_counts(0)
    assert c0 == {"electrode_group_M1": 96, "electrode_group_PMd": 96} and endpoint.missing_arrays(0) == []
    with pytest.raises(PermissionError, match="blind guard"):
        endpoint.array_counts(508)                                            # J-0: not before E reports


def test_smallest_count_and_caps():
    pd = load("power_decisions")
    assert pd.smallest(lambda n: {16: 0.6, 24: 0.79, 32: 0.81}.get(n, 0.95), 16, 48)[0] == 32
    assert pd.smallest(lambda n: 0.5, 16, 40) == (None, {16: 0.5, 24: 0.5, 32: 0.5, 40: 0.5})
    assert pd.c_session_cap(seconds_per_trial=5.0, fixed_minutes=12.0) == 32      # (30-12)*60/30 = 36 -> 32


def test_h11a_decision_uses_half_delta():
    pd = load("power_decisions")
    seen = []

    def fake(effect, sd, n):
        seen.append(effect)
        return 0.9 if effect >= 0.1 else 0.3                         # enough power at Δ, not at 0.5Δ
    r = pd.h11a_decision(0.3, cap=48, effect_slope=0.1, power_fn=fake)
    assert r["mode"] == "estimation" and r["per_block"] == 24
    assert set(r["power_at_half_delta"].values()) == {0.3} and set(r["information_power_at_delta"].values()) == {0.9}
    assert 0.05 in seen
    r = pd.h11a_decision(0.3, cap=48, effect_slope=0.3, power_fn=lambda e, s, n: 0.85 if n >= 40 else 0.7)
    assert r["mode"] == "confirmatory" and r["per_block"] == 40
    r = pd.h11a_decision(0.3, cap=32, effect_slope=0.3, power_fn=lambda e, s, n: 0.85 if n >= 40 else 0.7)
    assert r["mode"] == "estimation"                                 # 40 needed, cap 32


def test_h11b_decision():
    pd = load("power_decisions")
    r = pd.h11b_decision(0.3, cap=48, power_fn=lambda sd, n: 0.81 if n >= 24 else 0.64)
    assert r["mode"] == "confirmatory" and r["per_block"] == 24
    r = pd.h11b_decision(0.3, cap=16, power_fn=lambda sd, n: 0.81 if n >= 24 else 0.64)
    assert r["mode"] == "estimation" and r["per_block"] == 16


def test_h11a_is_fixed_estimation_only():
    pd = load("power_decisions")                                       # Willa 2026-11-12: no late day qualified
    assert pd.H11A_FIXED["mode"] == "estimation" and pd.H11A_FIXED["per_block"] == 24
    assert config.H11A_LATE_DAY == 508
