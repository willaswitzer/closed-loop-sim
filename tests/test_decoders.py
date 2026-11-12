"""The online decoders reproduce the vendored batch predictions exactly (to float rounding)."""
import numpy as np
import pytest

from sim import decoders
from vendor.motor_decoding.decoders import causal_gaussian_smooth


@pytest.fixture(scope="module")
def calib():
    rng = np.random.default_rng(0)
    T, C = 4000, 12
    v = np.zeros((T, 2))
    for t in range(1, T):
        v[t] = 0.97 * v[t - 1] + rng.normal(0, 1.5, 2)
    W = rng.normal(0, 0.1, (C, 2))
    counts = rng.poisson(np.exp(-1.5 + v @ W.T)).astype(np.float32)
    counts[:, -1] = 0                                 # a silent channel: dropped by the 0.5 Hz filter
    X = causal_gaussian_smooth(counts, 2.5)
    pos = np.cumsum(v, 0) * 0.02
    fit = np.r_[np.ones(3000, bool), np.zeros(1000, bool)]
    return counts, X, v.astype(np.float32), pos, fit


def test_smoother_streaming_equals_batch(calib):
    counts, X, *_ = calib
    sm = decoders.OnlineSmoother(counts.shape[1])
    Y = np.stack([sm.step(c) for c in counts])
    assert np.allclose(Y, X, atol=1e-6)


@pytest.mark.parametrize("kind,hyper", [
    ("Wiener", {"n_lags": 5, "alpha": 10.0}),
    ("Kalman", {"lag": 0, "q_scale": 1.0, "r_shrink": 0.5, "state": "vel"}),
    ("Kalman", {"lag": 2, "q_scale": 0.5, "r_shrink": 0.2, "state": "pva"}),
    ("GRU", {"hidden": 16, "seed": 1, "max_epochs": 2}),
])
def test_online_equals_batch(calib, kind, hyper):
    counts, X, y, pos, fit = calib
    val = ~fit if kind == "GRU" else None
    d = decoders.fit(kind, X, y, pos, fit, val, hyper=hyper, clutched=np.zeros(len(X), bool))
    assert not d.keep[-1]
    batch = decoders.batch_predict(d, X)
    d.reset()
    online = np.stack([d.step(x) for x in X])
    assert np.allclose(online, batch, atol=1e-4), np.abs(online - batch).max()


def test_reset_restores_state(calib):
    counts, X, y, pos, fit = calib
    d = decoders.fit("Kalman", X, y, pos, fit, hyper={"lag": 1, "q_scale": 1.0, "r_shrink": 0.5, "state": "pva"}, clutched=np.zeros(len(X), bool))
    a = np.stack([d.step(x) for x in X[:200]])
    d.reset()                                         # per-block state only: the session's EMA carries on
    carried = np.stack([d.step(x) for x in X[:200]])
    assert not np.array_equal(a, carried)
    d.reset()
    d.norm_state = d.cal_mean.copy()                  # a new session
    b = np.stack([d.step(x) for x in X[:200]])
    assert np.array_equal(a, b)


def test_fingerprint_stable_and_distinct(calib):
    counts, X, y, pos, fit = calib
    d1 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 10.0}, clutched=np.zeros(len(X), bool))
    d2 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 10.0}, clutched=np.zeros(len(X), bool))
    d3 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 100.0}, clutched=np.zeros(len(X), bool))
    assert d1.fingerprint() == d2.fingerprint() != d3.fingerprint()


# ---- online normalization (Willa 2026-11-12)

def test_normalization_is_causal(calib):
    counts, X, y, pos, fit = calib
    d = decoders.fit("Kalman", X, y, pos, fit, hyper={"lag": 0, "q_scale": 1.0, "r_shrink": 0.5, "state": "vel"}, clutched=np.zeros(len(X), bool))
    X2 = X.copy()
    X2[1500:, :] += 5.0                               # change everything from bin 1500 on
    for f in (lambda Z: decoders.running_mean_normalize(Z[:, d.keep], d.cal_mean),
              lambda Z: decoders.batch_predict(d, Z)):
        A, B = f(X), f(X2)
        assert np.array_equal(A[:1500], B[:1500]) and not np.array_equal(A[1500], B[1500])
    d2 = decoders.ONLINE["Kalman"](d.model, d.keep, d.cal_mean)
    on1 = np.stack([d2.step(x) for x in X[:1600]])
    d2 = decoders.ONLINE["Kalman"](d.model, d.keep, d.cal_mean)
    on2 = np.stack([d2.step(x) for x in X2[:1600]])
    assert np.array_equal(on1[:1500], on2[:1500])


@pytest.mark.parametrize("kind,hyper", [
    ("Wiener", {"n_lags": 5, "alpha": 10.0}),
    ("Kalman", {"lag": 0, "q_scale": 1.0, "r_shrink": 0.5, "state": "vel"}),
    ("GRU", {"hidden": 16, "seed": 1, "max_epochs": 2}),
])
def test_normalization_identical_across_decoders_and_conditions(calib, kind, hyper):
    """Every decoder kind gets the same transform of its own inputs (one code path, tau 60 s,
    initialized at its calibration mean); a fixed decoder rebuilt from its store (as S2-S8 and
    the pilot do) runs exactly like the freshly fitted (adaptive) object in a new session."""
    counts, X, y, pos, fit = calib
    val = ~fit if kind == "GRU" else None
    d = decoders.fit(kind, X, y, pos, fit, val, hyper=hyper, clutched=np.zeros(len(X), bool))
    assert decoders.NORM_TAU_S == 60.0 and np.isclose(decoders.NORM_ALPHA, 1 - np.exp(-0.02 / 60))
    assert np.allclose(d.cal_mean, X[fit][:, d.keep].mean(0))
    seen = []
    orig = d._step
    d._step = lambda x: (seen.append(x[d.keep].copy()), orig(x))[1]
    out_a = np.stack([d.step(x) for x in X[:500]])
    expect = decoders.running_mean_normalize(X[:500, d.keep], d.cal_mean)
    assert np.array_equal(np.stack(seen), expect)
    rebuilt = decoders.ONLINE[kind](d.model, d.keep, d.cal_mean)
    out_b = np.stack([rebuilt.step(x) for x in X[:500]])
    assert np.array_equal(out_a, out_b)


def test_step_change_decays_with_60s_time_constant(calib):
    counts, X, y, pos, fit = calib
    d = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 10.0}, clutched=np.zeros(len(X), bool))
    T, t0, step = 9000, 100, 2.0
    Z = np.tile(d.cal_mean, (T, 1)).astype(np.float64)
    Z[t0:, 0] += step                                 # a rate step in channel 0
    N = decoders.running_mean_normalize(Z, d.cal_mean).astype(np.float64)
    dev = N[:, 0] - d.cal_mean[0]
    assert np.allclose(dev[:t0], 0, atol=1e-6)
    k = np.arange(T - t0)
    assert np.allclose(dev[t0:], step * (1 - decoders.NORM_ALPHA) ** (k + 1), atol=1e-5)
    assert abs(dev[t0 + 3000 - 1] / step - np.exp(-1)) < 1e-3      # 60 s = 3000 ticks: e^-1 left
    assert np.allclose(N[:, 1:], d.cal_mean[1:], atol=1e-5)          # other channels untouched
