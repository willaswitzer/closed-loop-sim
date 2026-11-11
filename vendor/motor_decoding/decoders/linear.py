"""Linear decoders: Wiener filter (ridge on lagged bins) and steady-state Kalman filter.

Both are causal: the prediction at bin t uses only spikes up to bin t, so either one
could run online on an implant. Both take preprocessed features X[T, N] and velocity
y[T, 2], fit on a boolean mask of training bins, and predict on the full time series.
"""
import time

import numpy as np


# ----------------------------------------------------------------------------- preprocessing
def causal_gaussian_smooth(X, sd_bins):
    """Smooth each column with a causal half-Gaussian kernel (no future bins).

    sd_bins: kernel SD in bins (50 ms at 20 ms bins = 2.5). A centered Gaussian would leak
    up to ~100 ms of future spikes into each bin, which an online decoder cannot do.
    """
    if sd_bins <= 0:
        return X.astype(np.float32)
    L = int(np.ceil(4 * sd_bins))
    k = np.exp(-0.5 * (np.arange(L + 1) / sd_bins) ** 2)
    k /= k.sum()
    out = np.zeros_like(X, dtype=np.float32)
    for lag, w in enumerate(k):
        out[lag:] += w * X[: len(X) - lag]
    return out


def lagged(X, n_lags, rows=None):
    """Causal lag stack: row t holds X[t], X[t-1], ..., X[t-n_lags+1].

    rows: optional boolean mask or index array; only those rows are built, which keeps
    memory small for long histories (all 67k bins x 20 lags x 114 units would be 600 MB).
    """
    T, N = X.shape
    idx = np.arange(T) if rows is None else (np.flatnonzero(rows) if rows.dtype == bool else rows)
    out = np.zeros((len(idx), N * n_lags), dtype=np.float32)
    for lag in range(n_lags):
        src = idx - lag
        ok = src >= 0
        out[ok, lag * N:(lag + 1) * N] = X[src[ok]]
    return out


def rows_reaching(excluded, rows, first_offset, last_offset):
    """Bins t in `rows` (boolean mask) whose window t + first_offset .. t + last_offset
    (inclusive) contains a bin of `excluded` (boolean mask); window bins outside the
    session are ignored. Returns their indices."""
    T = len(excluded)
    running = np.concatenate([[0], np.cumsum(excluded)])
    t = np.flatnonzero(rows)
    lo = np.clip(t + first_offset, 0, T)
    hi = np.clip(t + last_offset + 1, 0, T)
    return t[running[hi] - running[lo] > 0]


def check_reach(held_out, rows, first_offset, last_offset, what):
    """Raise if any training row's `what` (the window first_offset..last_offset around
    it) reaches a held-out bin: those rows must be purged from the training mask first
    (blocked CV). held_out None: no check."""
    if held_out is None:
        return
    bad = rows_reaching(held_out, rows, first_offset, last_offset)
    if len(bad):
        raise ValueError(f"{len(bad)} training rows' {what} reach a held-out bin (first "
                         f"at bin {bad[0]}); purge them from the training mask")


def active_units(spikes, mask, bin_size, min_rate_hz=0.5):
    """Units firing at least min_rate_hz during training bins. Near-silent units have
    tiny training SDs, so after z-scoring their rare spikes become huge values."""
    return spikes[mask].mean(0) / bin_size >= min_rate_hz


class Standardizer:
    """z-score using statistics from training bins only."""

    def fit(self, X, mask):
        self.mu = X[mask].mean(0)
        self.sd = X[mask].std(0) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


# ----------------------------------------------------------------------------- Wiener
class WienerDecoder:
    """Ridge regression from n_lags causal bins of every unit to 2D velocity."""

    name = "Wiener"

    def __init__(self, n_lags=10, alpha=100.0):
        self.n_lags, self.alpha = n_lags, alpha

    def fit(self, X, y, mask, held_out=None):
        return self.fit_path(X, y, mask, self.n_lags, [self.alpha], held_out)[0]

    @classmethod
    def fit_path(cls, X, y, mask, n_lags, alphas, held_out=None):
        """Fit one decoder per ridge strength, sharing the lag matrix and Gram matrix.
        held_out [T] or None: bins whose features carry held-out data (validation and
        test blocks, plus the smoothing kernel's reach after each); no training row's
        lag window may reach one (raises)."""
        check_reach(held_out, mask, -(n_lags - 1), 0, f"{n_lags}-bin lag window")
        Z = lagged(X, n_lags, rows=mask)
        mu, sd = Z.mean(0), Z.std(0) + 1e-6
        Z -= mu
        Z /= sd
        ym = y[mask].mean(0)
        G = (Z.T @ Z).astype(np.float64)
        b = (Z.T @ (y[mask] - ym)).astype(np.float64)
        del Z
        I = np.eye(G.shape[0])
        out = []
        for a in alphas:
            m = cls(n_lags, a)
            m.scaler = Standardizer()
            m.scaler.mu, m.scaler.sd = mu, sd
            m.y_mean = ym
            m.W = np.linalg.solve(G + a * I, b).astype(np.float32)
            out.append(m)
        return out

    def predict(self, X, rows=None):
        return self.scaler.transform(lagged(X, self.n_lags, rows)) @ self.W + self.y_mean

    def step_latency_us(self, X, n=2000):
        """Mean time for one online step: update the lag buffer, then one dot product."""
        N = X.shape[1]
        buf = np.zeros((self.n_lags, N), dtype=np.float32)
        mu, sd, W, ym = self.scaler.mu, self.scaler.sd, self.W, self.y_mean
        t0 = time.perf_counter()
        for t in range(n):
            buf = np.roll(buf, 1, axis=0)
            buf[0] = X[t % len(X)]
            _ = ((buf.reshape(-1) - mu) / sd) @ W + ym
        return 1e6 * (time.perf_counter() - t0) / n


# ----------------------------------------------------------------------------- Kalman
def kinematic_state(velocity, position, bin_size, state):
    """Build the Kalman hidden state.
    'vel' -> [vx, vy];  'pva' -> [px, py, vx, vy, ax, ay] (acceleration by finite difference).
    Velocity always sits in columns VEL_COLS[state]."""
    if state == "vel":
        return velocity.astype(np.float64)
    acc = np.gradient(velocity.astype(np.float64), bin_size, axis=0)
    return np.concatenate([position, velocity, acc], axis=1).astype(np.float64)


def transition_pairs(mask):
    """pair [T - 1]: True at t where bins t and t + 1 are both training bins. Adjacent
    indices are adjacent 20 ms bins, so a pair never spans a gap in the training mask
    (between trials, or across a held-out block)."""
    return mask[1:] & mask[:-1]


VEL_COLS = {"vel": [0, 1], "pva": [2, 3]}


class KalmanDecoder:
    """Steady-state Kalman filter decoder.

    State       x_t = A x_{t-1} + w,          w ~ N(0, Q)
    Observation r_{t-lag} = H x_t + q,       q ~ N(0, R)   (r = standardized smoothed rates)

    Neurons LEAD movement: the rates recorded `lag` bins earlier are the observation of the
    current kinematic state, so decoding at bin t uses only spikes up to bin t - lag
    (implemented by delaying the neural data: _shift(X)[t] = X[t - lag]). This is the
    direction of Wu et al. (2006, section 2.3: earlier measurements z_{k-i} estimate x_k).

    state='vel' tracks velocity only. state='pva' tracks position, velocity and acceleration,
    the standard choice in the BCI literature (e.g. Wu et al. 2006; Glaser et al. 2020).
    Position matters because neurons also encode where the hand is held: a velocity-only
    filter has nothing to stop it inventing motion during holds, while with position in
    the state, false velocity would move the position estimate away from what the
    neurons report, and the filter corrects itself.

    `lag` (bins): how far the neural data lead the kinematics; selected on validation from
    {0, 2, 4, 6} bins (0-120 ms; the kept setting is 2 bins = 40 ms). A, H, Q, R are fit by
    least squares on training bins and the gain is iterated to steady state: online
    decoding is one update per bin.

    Regularizers tuned on validation: q_scale multiplies Q (trust neurons more vs. the
    smooth-kinematics prior); r_shrink blends R toward its diagonal.
    """

    name = "Kalman"

    def __init__(self, lag=0, q_scale=1.0, r_shrink=0.0, state="vel", ridge=1e-3):
        self.lag, self.q_scale, self.r_shrink = lag, q_scale, r_shrink
        self.state, self.ridge = state, ridge

    def _shift(self, X):
        if self.lag == 0:
            return X
        Z = np.zeros_like(X)
        Z[self.lag:] = X[: -self.lag]
        return Z

    def fit(self, X, y, mask, position=None, bin_size=0.02, held_out=None):
        """Fit A, Q (from training transition pairs), H, R (from training bins) and the
        steady-state gain. held_out [T] or None: bins whose features or kinematics carry
        held-out data (as for WienerDecoder.fit_path); no training row may reach one
        through its delayed neural input (bin t - lag) or, for 'pva', the finite
        difference that builds its acceleration (bins t - 1 .. t + 1); raises if one does."""
        if self.state != "vel" and position is None:
            raise ValueError("state='pva' needs cursor position")
        check_reach(held_out, mask, -self.lag, -self.lag, f"neural input (lag {self.lag})")
        if self.state == "pva":
            check_reach(held_out, mask, -1, 1, "acceleration finite difference")
        S = kinematic_state(y, position, bin_size, self.state)
        Z = self._shift(X)
        self.scaler = Standardizer().fit(Z, mask)
        Z = self.scaler.transform(Z)
        self.s_mean = S[mask].mean(0)
        S = S - self.s_mean
        d = S.shape[1]

        pair = transition_pairs(mask)
        S0, S1 = S[:-1][pair], S[1:][pair]
        self.A = np.linalg.lstsq(S0, S1, rcond=None)[0].T
        self.Q = self.q_scale * np.cov((S1 - S0 @ self.A.T).T) + 1e-9 * np.eye(d)

        Sm, Zm = S[mask], Z[mask].astype(np.float64)
        self.H = np.linalg.solve(Sm.T @ Sm + self.ridge * np.eye(d), Sm.T @ Zm).T
        R = np.cov((Zm - Sm @ self.H.T).T)
        R = (1 - self.r_shrink) * R + self.r_shrink * np.diag(np.diag(R))
        self.R = R + 1e-3 * np.eye(Z.shape[1])

        self.K = self._steady_state_gain()
        self.M = (np.eye(d) - self.K @ self.H) @ self.A
        return self

    def _steady_state_gain(self, n_iter=1000, tol=1e-10):
        A, H, Q, R = self.A, self.H, self.Q, self.R
        HtRinvH = H.T @ np.linalg.solve(R, H)
        P = Q.copy()
        for _ in range(n_iter):
            Pp = A @ P @ A.T + Q
            Pn = np.linalg.inv(np.linalg.inv(Pp) + HtRinvH)
            done = np.max(np.abs(Pn - P)) < tol
            P = Pn
            if done:
                break
        Pp = A @ P @ A.T + Q
        return np.linalg.solve(H @ Pp @ H.T + R, H @ Pp).T

    def diagnostics(self):
        return {"state": self.state,
                "A_eig_max": round(float(np.abs(np.linalg.eigvals(self.A)).max()), 4),
                "M_eig_max": round(float(np.abs(np.linalg.eigvals(self.M)).max()), 4),
                "R_cond": float(f"{np.linalg.cond(self.R):.3g}")}

    def predict(self, X, rows=None):
        """Decoded velocity [T, 2] (or the requested rows)."""
        Z = self.scaler.transform(self._shift(X)).astype(np.float64)
        KZ = Z @ self.K.T
        out = np.zeros((len(Z), self.M.shape[0]))
        x = np.zeros(self.M.shape[0])
        M = self.M
        for t in range(len(Z)):
            x = M @ x + KZ[t]
            out[t] = x
        vel = (out + self.s_mean)[:, VEL_COLS[self.state]].astype(np.float32)
        return vel if rows is None else vel[rows]

    def step_latency_us(self, X, n=2000):
        mu, sd, K, M = self.scaler.mu, self.scaler.sd, self.K, self.M
        x = np.zeros(M.shape[0])
        t0 = time.perf_counter()
        for t in range(n):
            z = (X[t % len(X)] - mu) / sd
            x = M @ x + K @ z
        return 1e6 * (time.perf_counter() - t0) / n
