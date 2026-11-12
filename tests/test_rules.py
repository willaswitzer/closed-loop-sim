"""Known-answer tests of the draft decision rules on synthetic data."""
import numpy as np
import pytest

from analysis import rules

DAYS = [0, 14, 32, 144, 303, 463, 508]


def cells(means, sd, rng, n_blocks=2, n=24):
    return [[rng.normal(m, sd, n) for _ in range(n_blocks)] for m in means]


def test_runs_never_cross_blocks():
    s, n = rules.runs([np.arange(6.0), np.arange(5.0)], 4)
    assert list(n) == [4, 2, 4, 1]
    assert list(s) == [6, 9, 6, 4]


def test_h11a_supported():
    rng = np.random.default_rng(0)
    x = np.log10(1 + np.array(DAYS))
    r = rules.h11a(DAYS, cells(0.7 + 0.3 * x, 0.15, rng), cells(0.7 + 0 * x, 0.15, rng), n_boot=2000)
    assert r["verdict"] == "supported", r


def test_h11a_not_supported_when_fixed_flat():
    rng = np.random.default_rng(1)
    x = np.log10(1 + np.array(DAYS))
    r = rules.h11a(DAYS, cells(0.7 + 0 * x, 0.1, rng, n=96), cells(0.7 + 0 * x, 0.1, rng, n=96), n_boot=2000)
    assert r["verdict"] == "not supported", r


def test_h11a_inconclusive_when_noisy():
    rng = np.random.default_rng(2)
    x = np.log10(1 + np.array(DAYS))
    r = rules.h11a(DAYS, cells(0.7 + 0.1 * x, 1.5, rng, n=6), cells(0.7 + 0 * x, 1.5, rng, n=6), n_boot=2000)
    assert r["verdict"] == "inconclusive", r


def test_block_bootstrap_wider_with_serial_dependence():
    """Within-block dependence (runs of bad trials) widens the run-4 interval relative to run-1."""
    rng = np.random.default_rng(3)
    def block():
        lvl = np.repeat(rng.normal(0, 1, 6), 4)            # level changes every 4 trials
        return 0.8 + lvl + rng.normal(0, 0.2, 24)
    c = [block() for _ in range(2)]
    sd1 = rules.boot_cell(c, rng, (4000,), 1).std()
    sd4 = rules.boot_cell(c, rng, (4000,), 4).std()
    true_sd = np.std([np.mean(np.concatenate([block() for _ in range(2)])) for _ in range(4000)])
    assert sd4 > 1.5 * sd1
    assert 0.6 < sd4 / true_sd < 1.3


def _offline(r2_target, rng, n_trials=20, per=60):
    tob = np.repeat(np.arange(n_trials), per)
    yt = rng.normal(0, 1, (len(tob), 2))
    noise = np.sqrt((1 - r2_target) / r2_target) if r2_target < 1 else 0
    yp = (yt + rng.normal(0, noise, yt.shape)) * r2_target   # R² ~ r2_target
    return yt, yp, tob


def test_h11b_supported_on_reversal():
    rng = np.random.default_rng(4)
    off = {d: [_offline(r, rng) for _ in range(2)] for d, r in (("A", 0.8), ("B", 0.5), ("C", 0.3))}
    closed = {"A": [[rng.normal(1.2, 0.2, 48)] for _ in range(2)],
              "B": [[rng.normal(0.6, 0.2, 48)] for _ in range(2)],
              "C": [[rng.normal(1.6, 0.2, 48)] for _ in range(2)]}
    r = rules.h11b(off, closed, n_boot=2000)
    assert r["verdict"] == "supported", r["pairs"]


def test_h11b_not_supported_same_order():
    rng = np.random.default_rng(5)
    off = {d: [_offline(r, rng) for _ in range(2)] for d, r in (("A", 0.8), ("B", 0.5), ("C", 0.3))}
    closed = {d: [[rng.normal(m, 0.2, 48)] for _ in range(2)] for d, m in (("A", 0.5), ("B", 1.0), ("C", 1.5))}
    r = rules.h11b(off, closed, n_boot=2000)
    assert r["verdict"] == "not supported", r["pairs"]
    assert r["spearman"] == 1.0


def test_r2_from_stats_matches_direct():
    rng = np.random.default_rng(6)
    yt, yp, tob = _offline(0.6, rng)
    st = rules.offline_runs(yt, yp, tob, 4).sum(0)
    sse = ((yt - yp) ** 2).sum(0)
    sst = ((yt - yt.mean(0)) ** 2).sum(0)
    assert abs(rules._r2_from(st) - (1 - sse / sst).mean()) < 1e-10


def test_degenerate_session_draws_are_nan():
    X = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])
    s = rules._slopes(X, np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))
    assert np.isnan(s[0]) and abs(s[1] - 1) < 1e-12


def test_adaptive_stable_contrast_is_across_sessions_not_paired():
    """slope_adaptive = OLS over S1-S7 of each session's adaptive mean log T on log10(1 + day);
    the fixed condition's data do not enter it (not a within-session paired difference)."""
    days = [0, 14, 32, 144, 303, 463, 508]
    rng = np.random.default_rng(4)
    adaptive = [[rng.normal(0.1 * i, 0.3, 24), rng.normal(0.1 * i, 0.3, 24)] for i in range(7)]
    fixed = [[rng.normal(0, 0.3, 24), rng.normal(0, 0.3, 24)] for _ in range(7)]
    x = np.log10(1 + np.array(days, float))
    y = np.array([np.concatenate(c).mean() for c in adaptive])
    expected = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    r1 = rules.h11a(days, fixed, adaptive, n_boot=500)
    assert abs(r1["slope_adaptive"] - expected) < 1e-12
    fixed2 = [[b + 3.0 * i for b in c] for i, c in enumerate(fixed)]       # change only the fixed data
    r2 = rules.h11a(days, fixed2, adaptive, n_boot=500)
    assert r2["slope_adaptive"] == r1["slope_adaptive"] and r2["ci90_adaptive"] == r1["ci90_adaptive"]


def test_strong_adaptive_improvement_without_drift_is_stable():
    """One-sided non-inferiority (Willa 2026-11-11): an adaptive decoder that gets much better
    across days (e.g. practice) passes the stability arm and never triggers 'not supported'."""
    rng = np.random.default_rng(5)
    x = np.log10(1 + np.array(DAYS))
    improving = cells(0.9 - 0.3 * x, 0.15, rng)                 # slope -0.3: strong improvement, no drift
    # fixed rises: the full verdict is supported
    r = rules.h11a(DAYS, cells(0.7 + 0.3 * x, 0.15, rng), improving, n_boot=2000)
    assert r["ci90_adaptive"][1] < -rules.DELTA                 # resolved improvement, far below -δ
    assert r["adaptive_stable"] and r["verdict"] == "supported", r
    # fixed flat: H11a is not supported because of the fixed arm, never because of the adaptive one
    r = rules.h11a(DAYS, cells(0.7 + 0 * x, 0.15, rng), improving, n_boot=2000)
    assert r["adaptive_stable"] and not r["ci95_adaptive"][0] > rules.DELTA
    assert not r["fixed_rises"]


def test_adaptive_arm_is_descriptive_outside_the_verdict():
    """Willa 2026-11-11: the stability arm left the verdict. An adaptive decoder rising beyond δ
    is reported (not stable, rises beyond the margin) but no longer makes H11a 'not supported';
    the verdict follows the fixed rise and the interaction."""
    rng = np.random.default_rng(6)
    x = np.log10(1 + np.array(DAYS))
    r = rules.h11a(DAYS, cells(0.7 + 0.5 * x, 0.15, rng), cells(0.7 + 0.15 * x, 0.15, rng), n_boot=2000)
    assert not r["adaptive_stable"] and r["adaptive_rises_beyond_margin_descriptive"]
    assert r["fixed_rises"] and r["interaction"] and r["verdict"] == "supported"


def test_estimation_mode_same_estimates_no_verdict():
    rng = np.random.default_rng(7)
    x = np.log10(1 + np.array(DAYS))
    f, a = cells(0.7 + 0.3 * x, 0.15, rng), cells(0.7 + 0 * x, 0.15, rng)
    c = rules.h11a(DAYS, f, a, n_boot=1000)
    e = rules.h11a(DAYS, f, a, n_boot=1000, mode="estimation")
    assert c["verdict"] == "supported" and e["verdict"] is None and e["mode"] == "estimation"
    for k in ("slope_fixed", "slope_adaptive", "slope_diff", "ci95_fixed", "ci90_adaptive", "ci95_diff"):
        assert c[k] == e[k]
    with pytest.raises(ValueError):
        rules.h11a(DAYS, f, a, n_boot=100, mode="exploratory")


def test_endpoint_design_rule():
    days = [0, 0, 508, 0, 508, 0, 508]
    rng = np.random.default_rng(8)
    x = np.log10(1 + np.array(days))
    r = rules.h11a(days, cells(0.7 + 0.3 * x, 0.15, rng), cells(0.7 + 0 * x, 0.15, rng), n_boot=2000)
    assert r["verdict"] == "supported" and abs(r["slope_fixed"] - 0.3) < 0.05
    assert r["n_degenerate_resamples"] < 0.05 * 2000                  # all-same-day resamples are rare (~2%)
