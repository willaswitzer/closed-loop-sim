"""Encoding model (J-3 b, J-4): hand velocity -> synthetic electrode-pooled spike counts.

Per channel c, the expected count in bin t is
    lambda_c(t) = exp(b_c + w_c . phi(t)) * exp(g_c(t) - var(g_c) / 2)
    phi(t) = [vx, vy, speed] at bins t, t-1, ..., t-L+1  (speed clipped, J-3)
    g(t) = A z(t),  z: k independent AR(1) latents with coefficient rho and unit variance
and the count is Poisson(lambda_c(t)). The GLM part is fit to monkey M's recordings with the
velocity LEADING the counts by tau bins (counts at t regressed on v(t + tau - j)); in the
simulator it is applied at zero delay (my hand at t drives spikes at t), J-4.

The shared latent is fit to the GLM's residuals: factor analysis on the causally smoothed
residuals gives the loadings, the off-diagonal lagged cross-covariance gives rho, and a
small-modulation moment match (refined by simulation on training velocities) sets A.

THE ACTIVITY THIS MODEL PRODUCES IS SIMULATED.
"""
import hashlib
import json

import numpy as np
from sklearn.decomposition import FactorAnalysis

from . import config

VEL_SCALE = 10.0          # cm/s -> feature units (conditioning only)
RIDGE = 1.0               # fixed, on the scaled features (not selected)
LAG_GRID = (1, 3, 5, 10)  # L, bins of velocity history
LAG_EXT = (15, 20)        # grid-edge rule: tried once if the best L is the top of LAG_GRID
LEAD_GRID = (0, 2, 4, 6, 8, 10)   # tau, bins (0-200 ms)
K_GRID = (0, 1, 2, 3, 4, 5)
K_EXT = (6, 7, 8, 10)     # grid-edge rule: tried once if the best k is 5
SILENT_RATE = 1e-6        # a channel with no training spikes emits nothing


def _kernel(sd=config.SMOOTH_SD_BINS):
    L = int(np.ceil(4 * sd))
    k = np.exp(-0.5 * (np.arange(L + 1) / sd) ** 2)
    return k / k.sum()


def _smooth(X):
    k = _kernel()
    out = np.zeros_like(X, dtype=np.float64)
    for lag, w in enumerate(k):
        out[lag:] += w * X[: len(X) - lag]
    return out


def features(velocity, n_lags, speed_clip):
    """phi for every bin: [T, 3 * n_lags]; bins before the start read zeros."""
    v = np.asarray(velocity, dtype=np.float64)
    sp = np.minimum(np.hypot(v[:, 0], v[:, 1]), speed_clip)
    base = np.column_stack([v, sp]) / VEL_SCALE
    T = len(base)
    out = np.zeros((T, 3 * n_lags))
    for j in range(n_lags):
        out[j:, 3 * j:3 * j + 3] = base[: T - j]
    return out


def lead(velocity, tau):
    """v shifted so that row t holds v(t + tau) (zero-padded at the end)."""
    if tau == 0:
        return np.asarray(velocity, dtype=np.float64)
    out = np.zeros_like(velocity, dtype=np.float64)
    out[:-tau] = velocity[tau:]
    return out


def fit_poisson(Phi, Y, ridge=RIDGE, n_iter=50, tol=1e-8):
    """Ridge Poisson regression per column of Y (counts) on Phi, by Newton's method.
    Returns (b [C], W [C, p]); the intercept is not penalized."""
    T, p = Phi.shape
    X = np.column_stack([np.ones(T), Phi])
    C = Y.shape[1]
    beta = np.zeros((C, p + 1))
    beta[:, 0] = np.log(np.maximum(Y.mean(0), 1e-8))
    P = ridge * np.eye(p + 1)
    P[0, 0] = 0.0
    for _ in range(n_iter):
        eta = np.clip(X @ beta.T, -30, 10)
        mu = np.exp(eta)                                   # [T, C]
        grad = X.T @ (Y - mu) - (P @ beta.T)               # [p+1, C]
        step = np.zeros_like(beta)
        for c in range(C):
            H = (X * mu[:, c:c + 1]).T @ X + P
            step[c] = np.linalg.solve(H, grad[:, c])
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta[:, 0], beta[:, 1:]


def poisson_ll(Y, mu):
    """Poisson log-likelihood without the log(y!) term, summed."""
    mu = np.maximum(mu, 1e-12)
    return float((Y * np.log(mu) - mu).sum())


def _lag_overlap(rho, lag, k):
    """S_l(rho) = sum_ij k_i k_j rho^|l + i - j|: lag-l autocovariance of a smoothed
    unit-variance AR(1)."""
    i = np.arange(len(k))
    return float((k[:, None] * k[None, :] * rho ** np.abs(lag + i[:, None] - i[None, :])).sum())


def _fit_rho(E, max_lag=25):
    """rho from the lagged cross-covariance of smoothed residuals E [T, C], off the diagonal
    only (Poisson noise is private). For a shared AR(1) the lag-l off-diagonal covariance is
    C0 * S_l / S_0, so c(l) = sum_{c != d} C0_cd C_l_cd is proportional to S_l and cannot cancel
    across loadings of mixed sign (2026-11-11 fix: the first version summed C_l_cd, which did)."""
    E = E - E.mean(0)
    T = len(E)
    off = ~np.eye(E.shape[1], dtype=bool)
    C0 = (E.T @ E / T)[off]
    def c(lag):
        Cl = E[lag:].T @ E[:T - lag] / (T - lag)
        Cl = 0.5 * (Cl + Cl.T)
        return float((C0 * Cl[off]).sum())
    c0 = c(0)
    if c0 <= 0:
        return 0.0
    obs = np.array([c(l) / c0 for l in range(1, max_lag + 1)])
    k = _kernel()
    grid = np.linspace(0.0, 0.995, 400)
    err = [np.sum((obs - np.array([_lag_overlap(r, l, k) for l in range(1, max_lag + 1)])
                   / _lag_overlap(r, 0, k)) ** 2) for r in grid]
    return float(grid[int(np.argmin(err))])


def _shared_power(E, U):
    """Off-diagonal residual covariance projected on the columns of U (orthonormal):
    sum_j u_j' (C - diag C) u_j. Poisson noise is private, so it adds nothing in
    expectation; projecting on a few fixed directions averages the sampling noise."""
    C = np.cov(E.T)
    C = C - np.diag(np.diag(C))
    return float(np.trace(U.T @ C @ U))


def _fa_loglik(E_train, E_val, k):
    if k == 0:
        mu, var = E_train.mean(0), E_train.var(0) + 1e-9
        return float(np.mean(-0.5 * (np.log(2 * np.pi * var) + (E_val - mu) ** 2 / var).sum(1)))
    fa = FactorAnalysis(n_components=k, random_state=0).fit(E_train)
    return float(fa.score(E_val))


class EncodingModel:
    """Fitted encoding model for one recording day. Use `Simulator` for online generation."""

    def __init__(self, b, W, n_lags, tau, speed_clip, A, rho, silent, meta):
        self.b, self.W = np.asarray(b, float), np.asarray(W, float)
        self.n_lags, self.tau, self.speed_clip = int(n_lags), int(tau), float(speed_clip)
        self.A, self.rho = np.asarray(A, float).reshape(len(self.b), -1), float(rho)
        self.silent = np.asarray(silent, bool)
        self.meta = dict(meta)

    # ------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, counts, velocity, train, val, speed_clip, meta=None, lag_grid=LAG_GRID,
            lead_grid=LEAD_GRID, k_grid=K_GRID, refine=8, seed=0):
        """counts [T, C] pooled counts; velocity [T, 2] cm/s; train, val boolean masks.
        Selects (L, tau) on validation Poisson log-likelihood, then k on validation FA
        log-likelihood; nothing touches the test block."""
        Y = np.asarray(counts, dtype=np.float64)
        silent = Y[train].sum(0) == 0
        live = ~silent
        best = None
        sel = {}
        for tau in lead_grid:
            vt = lead(velocity, tau)
            for L in lag_grid:
                Phi = features(vt, L, speed_clip)
                b, W = fit_poisson(Phi[train], Y[train][:, live])
                ll = poisson_ll(Y[val][:, live], np.exp(b + Phi[val] @ W.T))
                sel[f"tau{tau}_L{L}"] = ll
                if best is None or ll > best[0]:
                    best = (ll, tau, L, b, W)
        if best[2] == max(lag_grid) and lag_grid == LAG_GRID:      # grid-edge rule, once
            vt = lead(velocity, best[1])
            for L in LAG_EXT:
                Phi = features(vt, L, speed_clip)
                b, W = fit_poisson(Phi[train], Y[train][:, live])
                ll = poisson_ll(Y[val][:, live], np.exp(b + Phi[val] @ W.T))
                sel[f"tau{best[1]}_L{L}"] = ll
                if ll > best[0]:
                    best = (ll, best[1], L, b, W)
        _, tau, L, b_live, W_live = best
        b = np.full(Y.shape[1], np.log(SILENT_RATE))
        W = np.zeros((Y.shape[1], 3 * L))
        b[live], W[live] = b_live, W_live
        model = cls(b, W, L, tau, speed_clip, np.zeros((Y.shape[1], 0)), 0.0, silent, meta or {})

        # shared latent on smoothed residuals (live channels)
        vt = lead(velocity, tau)
        mu_glm = model.glm_rate_batch(vt)
        E = _smooth(Y) - _smooth(mu_glm)
        E_tr, E_va = E[train][:, live], E[val][:, live]
        k_ll = {k: _fa_loglik(E_tr, E_va, k) for k in k_grid}
        if max(k_ll, key=k_ll.get) == max(k_grid) and tuple(k_grid) == K_GRID:   # grid-edge rule
            k_ll.update({k: _fa_loglik(E_tr, E_va, k) for k in K_EXT})
        k = max(k_ll, key=k_ll.get)
        model.meta.update({"selection_ll": sel, "k_ll": {str(kk): v for kk, v in k_ll.items()},
                           "n_lags": L, "tau": tau, "k": k})
        if k == 0:
            return model
        fa = FactorAnalysis(n_components=k, random_state=0).fit(E_tr)
        Lam = fa.components_.T                             # [C_live, k]
        rho = _fit_rho(E_tr)
        m = mu_glm[train][:, live].mean(0)
        S0 = _lag_overlap(rho, 0, _kernel())
        A = np.zeros((Y.shape[1], k))
        A[live] = Lam / m[:, None] / np.sqrt(S0)
        model.A, model.rho = A, rho

        # refine A's scale by simulating on the training velocities (training data only):
        # match the Frobenius norm of the off-diagonal residual covariance (Poisson noise is
        # private, so it adds nothing off the diagonal; the norm scales ~ with A^2).
        U = np.linalg.svd(Lam, full_matrices=False)[0]
        target = _shared_power(E_tr, U)
        A0 = model.A.copy()

        def log_ratio(log_s):
            model.A = A0 * np.exp(log_s)
            sim = model.simulate(velocity, seed=seed, already_led=False, lead_tau=tau)
            Es = (_smooth(sim) - _smooth(mu_glm))[train][:, live]
            return float(np.log(max(_shared_power(Es, U), 1e-12) / target))

        # bracket, then bisection in log scale with common random numbers (fixed seed)
        lo, hi = -3.0, 1.0
        f_lo, f_hi = log_ratio(lo), log_ratio(hi)
        scales = [(lo, f_lo), (hi, f_hi)]
        if not (f_lo < 0 < f_hi):
            raise RuntimeError(f"shared-noise scale not bracketed: {scales}")
        for _ in range(refine):
            mid = 0.5 * (lo + hi)
            f_mid = log_ratio(mid)
            scales.append((mid, f_mid))
            if f_mid > 0:
                hi = mid
            else:
                lo = mid
        best_log_s = min(scales, key=lambda x: abs(x[1]))[0]
        model.A = A0 * np.exp(best_log_s)
        model.meta.update({"rho": rho, "refine_scales": scales})
        return model

    # ------------------------------------------------------------- rates
    def glm_rate_batch(self, velocity):
        """Expected counts per bin without the shared latent: [T, C]."""
        Phi = features(velocity, self.n_lags, self.speed_clip)
        rate = np.exp(np.clip(self.b + Phi @ self.W.T, -30, 10))
        rate[:, self.silent] = 0.0
        return rate

    def simulate(self, velocity, seed, already_led=True, lead_tau=None):
        """Offline batch simulation through the online Simulator (same RNG order).
        already_led=False with lead_tau: the velocity is shifted by tau first, as in fitting
        (used for checks against the recording); in the closed loop tau is never applied."""
        v = np.asarray(velocity, dtype=np.float64)
        if not already_led:
            v = lead(v, self.tau if lead_tau is None else lead_tau)
        sim = Simulator(self, seed)
        return np.stack([sim.step(v[t]) for t in range(len(v))])

    # ------------------------------------------------------------- io
    def to_dict(self):
        return {"b": self.b, "W": self.W, "n_lags": self.n_lags, "tau": self.tau,
                "speed_clip": self.speed_clip, "A": self.A, "rho": self.rho,
                "silent": self.silent, "meta": json.dumps(self.meta, sort_keys=True, default=float)}

    def save(self, path):
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["b"], z["W"], int(z["n_lags"]), int(z["tau"]), float(z["speed_clip"]),
                   z["A"], float(z["rho"]), z["silent"], json.loads(str(z["meta"])))

    def fingerprint(self):
        h = hashlib.sha256()
        for k in ("b", "W", "A", "silent"):
            h.update(np.ascontiguousarray(getattr(self, k)).tobytes())
        h.update(json.dumps([self.n_lags, self.tau, self.speed_clip, self.rho]).encode())
        return h.hexdigest()[:16]


class Simulator:
    """Online generator: one call per 20 ms tick, my hand velocity in, counts out."""

    def __init__(self, model, seed):
        self.m = model
        # separate streams: the latent path does not depend on the rates
        self.rng, self.rng_z = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        self.buf = np.zeros((model.n_lags, 3))
        k = model.A.shape[1]
        self.z = self.rng_z.standard_normal(k) if k else np.zeros(0)
        self.half_var = 0.5 * (model.A ** 2).sum(1)
        self.innov = np.sqrt(1 - model.rho ** 2)
        self.last_rate = None

    def step(self, v):
        m = self.m
        sp = min(float(np.hypot(v[0], v[1])), m.speed_clip)
        self.buf[1:] = self.buf[:-1]
        self.buf[0] = (v[0] / VEL_SCALE, v[1] / VEL_SCALE, sp / VEL_SCALE)
        eta = m.b + m.W @ self.buf.reshape(-1)
        if len(self.z):
            self.z = m.rho * self.z + self.innov * self.rng_z.standard_normal(len(self.z))
            eta = eta + m.A @ self.z - self.half_var
        rate = np.exp(np.clip(eta, -30, 10))
        rate[m.silent] = 0.0
        self.last_rate = rate
        return self.rng.poisson(rate).astype(np.float32)


def synthetic_drift(model, rotation_deg, gain_sd, frac_silent, seed):
    """TEST ONLY (§8.1 test 9): a drifted copy of a model, with each channel's velocity tuning
    rotated by +-rotation_deg (random sign), its baseline scaled by exp(N(0, gain_sd)), and a
    fraction of channels silenced. Marked source='synthetic'; sessions refuse it."""
    rng = np.random.default_rng(seed)
    W = model.W.copy()
    C = len(model.b)
    ang = np.deg2rad(rotation_deg) * rng.choice([-1, 1], C)
    for j in range(model.n_lags):
        wx, wy = W[:, 3 * j].copy(), W[:, 3 * j + 1].copy()
        W[:, 3 * j] = np.cos(ang) * wx - np.sin(ang) * wy
        W[:, 3 * j + 1] = np.sin(ang) * wx + np.cos(ang) * wy
    b = model.b + rng.normal(0, gain_sd, C)
    silent = model.silent.copy()
    silent[rng.choice(C, int(round(frac_silent * C)), replace=False)] = True
    meta = dict(model.meta, source="synthetic", drift={"rotation_deg": rotation_deg, "gain_sd": gain_sd,
                                                         "frac_silent": frac_silent, "seed": seed})
    return EncodingModel(b, W, model.n_lags, model.tau, model.speed_clip, model.A, model.rho, silent, meta)
