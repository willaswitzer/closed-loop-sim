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


def test_late_day_fallback():
    assert endpoint.CANDIDATES == [508, 463, 303, 144, 32, 14] and config.H11A_LATE_DAY == 508
    assert endpoint.choose({}) == (None, 508)                        # build and check 508 first
    d, why = endpoint.choose({508: True})
    assert d == 508 and "508" in why
    assert endpoint.choose({508: False}) == (None, 463)               # then the next latest
    d, why = endpoint.choose({508: False, 463: False, 303: True})
    assert d == 303 and why.startswith("fallback") and "508" in why and "463" in why
    with pytest.raises(SystemExit, match="ask Willa"):
        endpoint.choose({d: False for d in endpoint.CANDIDATES})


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
