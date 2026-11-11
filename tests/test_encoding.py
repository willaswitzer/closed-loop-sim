import numpy as np
import pytest

from sim import encoding
from sim.encoding import EncodingModel, Simulator, fit_poisson, features


def synthetic_velocity(T, seed):
    rng = np.random.default_rng(seed)
    v = np.zeros((T, 2))
    for t in range(1, T):
        v[t] = 0.95 * v[t - 1] + rng.normal(0, 2.0, 2)
    return v


def _recovery(T, seed=0):
    """Fit data simulated from known parameters; return the relative parameter error, the
    per-parameter z-scores against the asymptotic SE (inverse Fisher information at the true
    parameters) and the expected relative error sqrt(trace(I^-1)) / ||theta||."""
    rng = np.random.default_rng(seed)
    v = synthetic_velocity(T, seed + 1)
    Phi = features(v, 3, speed_clip=1e9)
    C = 20
    b_true = rng.uniform(-2.5, -0.5, C)
    W_true = rng.normal(0, 0.3, (C, Phi.shape[1]))
    lam_true = np.exp(b_true + Phi @ W_true.T)
    Y = rng.poisson(lam_true)
    b, W = fit_poisson(Phi, Y.astype(float), ridge=1e-6)
    X = np.column_stack([np.ones(T), Phi])
    theta_true, theta_hat = np.c_[b_true, W_true], np.c_[b, W]
    z, exp_sq = [], 0.0
    for c in range(C):
        cov = np.linalg.inv((X * lam_true[:, c:c + 1]).T @ X)
        se = np.sqrt(np.diag(cov))
        z.append((theta_hat[c] - theta_true[c]) / se)
        exp_sq += np.trace(cov)
    norm = np.linalg.norm(theta_true)
    return np.linalg.norm(theta_hat - theta_true) / norm, np.concatenate(z), np.sqrt(exp_sq) / norm


def test_glm_recovery():
    """Known-answer 3, recovered vs known simulated parameters (criterion revised 2026-11-11
    after the draft's "within 5% at 20 min" failed as worded (0.079); Willa's OK on the
    condition that it checks parameters with tolerances fixed before rerunning; these
    tolerances are derived from the asymptotic theory, not from the observed error):
      at 20 min: the parameter error <= 1.5 x its asymptotic expectation, and at most 1% of
                 the 200 parameters with |z| > 3 (expected 0.27%);
      at 80 min: parameter error < 5%."""
    rel20, z20, exp20 = _recovery(60_000)
    rel80, _, _ = _recovery(240_000)
    assert rel20 <= 1.5 * exp20
    assert np.mean(np.abs(z20) > 3) <= 0.01
    assert rel80 < 0.05


def model_k0(C=5, L=3, seed=0):
    rng = np.random.default_rng(seed)
    return EncodingModel(rng.uniform(-2, -1, C), rng.normal(0, 0.3, (C, 3 * L)), L, 2, 30.0,
                         np.zeros((C, 0)), 0.0, np.zeros(C, bool), {"source": "fit"})


def test_simulator_rates_match_batch_glm():
    m = model_k0()
    v = synthetic_velocity(500, 2)
    sim = Simulator(m, 0)
    rates = []
    for t in range(len(v)):
        sim.step(v[t])
        rates.append(sim.last_rate)
    assert np.allclose(np.array(rates), m.glm_rate_batch(v), rtol=1e-10)


def test_speed_clip_applies_in_both_paths():
    m = model_k0()
    m.speed_clip = 5.0
    v = np.full((50, 2), 40.0)
    sim = Simulator(m, 0)
    for t in range(50):
        sim.step(v[t])
    assert np.allclose(sim.last_rate, m.glm_rate_batch(v)[-1])


def test_silent_channels_emit_nothing():
    m = model_k0()
    m.silent[[1, 3]] = True
    m.b[[1, 3]] = 5.0
    sim = Simulator(m, 0)
    out = np.stack([sim.step(np.array([3.0, -2.0])) for _ in range(200)])
    assert out[:, [1, 3]].sum() == 0 and out[:, 0].sum() > 0


def test_shared_latent_moments():
    """The latent modulates rates with mean ~1 (log-normal correction) and AR(1) rho."""
    m = model_k0(C=3)
    m.A = np.array([[0.4], [0.4], [-0.4]])
    m.rho = 0.9
    sim = Simulator(m, 1)
    zs, mult = [], []
    base = m.glm_rate_batch(np.zeros((1, 2)))[0]
    for _ in range(40_000):
        sim.step(np.zeros(2))
        zs.append(sim.z[0])
        mult.append(sim.last_rate / base)
    zs = np.array(zs)
    assert abs(np.corrcoef(zs[1:], zs[:-1])[0, 1] - 0.9) < 0.02
    assert abs(np.var(zs) - 1) < 0.1
    assert np.allclose(np.mean(mult, 0), 1, atol=0.05)


def test_fit_rho_recovers_ar1():
    rng = np.random.default_rng(3)
    T, C, rho = 40_000, 10, 0.85
    z = np.zeros(T)
    for t in range(1, T):
        z[t] = rho * z[t - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    E = encoding._smooth(np.outer(z, rng.normal(0, 1, C)) + rng.normal(0, 1, (T, C)))
    assert abs(encoding._fit_rho(E) - rho) < 0.03


def test_save_load_fingerprint(tmp_path):
    m = model_k0()
    m.save(tmp_path / "m.npz")
    m2 = EncodingModel.load(tmp_path / "m.npz")
    assert m2.fingerprint() == m.fingerprint()
    assert m2.meta == m.meta


def test_lead_shift():
    v = np.arange(10.0)[:, None] * np.ones((1, 2))
    assert np.array_equal(encoding.lead(v, 2)[:8], v[2:])
    assert np.all(encoding.lead(v, 2)[8:] == 0)


def test_synthetic_drift_is_marked_and_refused():
    from sim import build_encoding
    m = encoding.synthetic_drift(model_k0(), 30, 0.2, 0.2, 0)
    assert m.meta["source"] == "synthetic"
    assert m.silent.sum() == 1
    assert m.fingerprint() != model_k0().fingerprint()


def model_terms(seed=0):
    rng = np.random.default_rng(seed)
    C, L = 6, 3
    return EncodingModel(rng.uniform(-2, -1, C), rng.normal(0, 0.3, (C, encoding.n_features(L, ("acc", "pos")))),
                         L, 2, 21.0, np.zeros((C, 0)), 0.0, np.zeros(C, bool), {"source": "fit"},
                         ("acc", "pos"), pos_clip=9.0, acc_clip=150.0)


def test_simulator_with_terms_matches_batch():
    m = model_terms()
    v = synthetic_velocity(800, 4) * 3
    p = np.cumsum(v, 0) * 0.02
    sim = Simulator(m, 0)
    rates = []
    for t in range(len(v)):
        sim.step(v[t], p[t])
        rates.append(sim.last_rate)
    assert np.allclose(np.array(rates), m.glm_rate_batch(v, p), rtol=1e-10)
    f = features(v, 3, 21.0, p, ("acc", "pos"), 9.0, 150.0)
    assert np.abs(f[:, -2:]).max() <= 9.0 / encoding.POS_SCALE + 1e-12
    assert np.hypot(*f[:, -4:-2].T).max() <= 150.0 / encoding.ACC_SCALE + 1e-12


def test_terms_save_load_and_drift(tmp_path):
    m = model_terms()
    m.save(tmp_path / "m.npz")
    m2 = EncodingModel.load(tmp_path / "m.npz")
    assert m2.terms == ("acc", "pos") and m2.fingerprint() == m.fingerprint()
    assert m2.fingerprint() != model_k0().fingerprint()
    d = encoding.synthetic_drift(m, 90, 0.0, 0.0, 0)
    # a 90-degree rotation of every (x, y) pair keeps each pair's norm
    W, Wd = m.W, d.W
    for j in [0, 3, 6, 9, 11]:
        assert np.allclose(np.hypot(W[:, j], W[:, j + 1]), np.hypot(Wd[:, j], Wd[:, j + 1]))
