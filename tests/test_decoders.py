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
    d = decoders.fit(kind, X, y, pos, fit, val, hyper=hyper)
    assert not d.keep[-1]
    batch = decoders.batch_predict(d, X)
    d.reset()
    online = np.stack([d.step(x) for x in X])
    assert np.allclose(online, batch, atol=1e-4), np.abs(online - batch).max()


def test_reset_restores_state(calib):
    counts, X, y, pos, fit = calib
    d = decoders.fit("Kalman", X, y, pos, fit, hyper={"lag": 1, "q_scale": 1.0, "r_shrink": 0.5, "state": "pva"})
    a = np.stack([d.step(x) for x in X[:200]])
    d.reset()
    b = np.stack([d.step(x) for x in X[:200]])
    assert np.array_equal(a, b)


def test_fingerprint_stable_and_distinct(calib):
    counts, X, y, pos, fit = calib
    d1 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 10.0})
    d2 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 10.0})
    d3 = decoders.fit("Wiener", X, y, pos, fit, hyper={"n_lags": 5, "alpha": 100.0})
    assert d1.fingerprint() == d2.fingerprint() != d3.fingerprint()
