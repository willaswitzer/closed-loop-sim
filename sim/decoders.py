"""Decoders in the loop: fit with motor-decoding's vendored code, run one step per tick.

Every online class reproduces its vendored batch `predict` exactly (tests/test_decoders.py),
so the model whose offline R² is scored is the model that runs in the loop (J-14).
Inputs are the causally smoothed pooled counts; channels below 0.5 Hz in the calibration
block's training part are dropped, as Experiments A and E do.

Online normalization (Willa 2026-11-12, every decoder and condition): each read channel's
input is x_t - m_t + m_cal, where m_t = (1 - a) m_{t-1} + a x_t is a causal EMA with a 60 s
time constant (a = 1 - exp(-BIN / 60)), updated every tick from this decoder's own inputs and
initialized at m_cal, the mean of its inputs over its fit bins. The fitted model is unchanged.
The EMA state belongs to the decoder object: it starts at m_cal when the decoder is built
(per session) and carries across that decoder's blocks; reset() clears only per-block state.
Offline scoring (batch_predict) applies the same causal EMA from m_cal.
"""
import hashlib

import numpy as np
import torch
from torch import nn

from . import config
from vendor.motor_decoding.decoders import KalmanDecoder, WienerDecoder, active_units
from vendor.motor_decoding.decoders.linear import VEL_COLS
from vendor.motor_decoding.decoders.rnn import GRUDecoder

# J-5 (checks/select_hyper.json, run 4, from 843d36f on the final day-0 model e0207512cab1c107):
# offline R² on dry-run calibration blocks; the Kalman restricted to the velocity state (J-7).
# GRU seed: per session, from the schedule (>= 1).
HYPER = {
    "Wiener": {"n_lags": 10, "alpha": 1e3},
    "Kalman": {"lag": 0, "q_scale": 0.3, "r_shrink": 0.0, "state": "vel"},
    "GRU": {"hidden": 128, "seed": 1},
}


class OnlineSmoother:
    """Causal half-Gaussian smoothing, one bin at a time (= decoders.causal_gaussian_smooth)."""

    def __init__(self, n, sd=config.SMOOTH_SD_BINS):
        L = int(np.ceil(4 * sd))
        k = np.exp(-0.5 * (np.arange(L + 1) / sd) ** 2)
        self.k = (k / k.sum()).astype(np.float64)
        self.buf = np.zeros((L + 1, n), dtype=np.float32)

    def step(self, x):
        self.buf[1:] = self.buf[:-1]
        self.buf[0] = x
        out = np.zeros(self.buf.shape[1], dtype=np.float32)
        for w, row in zip(self.k, self.buf):     # same accumulation order as the batch version
            out += w * row
        return out


NORM_TAU_S = 60.0
NORM_ALPHA = float(1.0 - np.exp(-config.BIN / NORM_TAU_S))


def running_mean_normalize(X, m_cal, alpha=NORM_ALPHA, m0=None):
    """Batch form of the online normalization: X [T, C] -> X - m_t + m_cal, causal, from m0
    (default m_cal). Same float64 accumulation order as Online._normalize."""
    m_cal = np.asarray(m_cal, np.float64)
    m = m_cal.copy() if m0 is None else np.asarray(m0, np.float64).copy()
    out = np.empty(np.shape(X), dtype=np.float32)
    for t in range(len(X)):
        m = (1.0 - alpha) * m + alpha * np.asarray(X[t], np.float64)
        out[t] = (np.asarray(X[t], np.float64) - m + m_cal).astype(np.float32)
    return out


class Online:
    """Base: wraps a fitted decoder, the channel mask it reads and its calibration mean."""
    kind = None

    def __init__(self, model, keep, cal_mean):
        self.model, self.keep = model, np.asarray(keep, bool)
        self.cal_mean = np.asarray(cal_mean, np.float64)
        if self.cal_mean.shape != (int(self.keep.sum()),):
            raise ValueError("cal_mean must have one entry per read channel")
        self.norm_state = self.cal_mean.copy()        # per session; not touched by reset()
        self.reset()

    def reset(self):
        pass

    def _normalize(self, x):
        xk = np.asarray(x[self.keep], np.float64)
        self.norm_state = (1.0 - NORM_ALPHA) * self.norm_state + NORM_ALPHA * xk
        out = np.array(x, dtype=np.float32, copy=True)
        out[self.keep] = (xk - self.norm_state + self.cal_mean).astype(np.float32)
        return out

    def step(self, x):
        return self._step(self._normalize(x))

    def fingerprint(self):
        h = hashlib.sha256(self.kind.encode())
        h.update(self.keep.tobytes())
        h.update(self.cal_mean.tobytes())
        h.update(np.float64(NORM_TAU_S).tobytes())
        for a in self._arrays():
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]


class OnlineWiener(Online):
    kind = "Wiener"

    def reset(self):
        m = self.model
        self.buf = np.zeros((m.n_lags, int(self.keep.sum())), dtype=np.float32)

    def _step(self, x):
        m = self.model
        self.buf[1:] = self.buf[:-1]
        self.buf[0] = x[self.keep]
        z = ((self.buf.reshape(-1) - m.scaler.mu) / m.scaler.sd).astype(np.float32)
        return z @ m.W + m.y_mean

    def _arrays(self):
        m = self.model
        return [m.W, m.scaler.mu, m.scaler.sd, m.y_mean]


class OnlineKalman(Online):
    kind = "Kalman"

    def reset(self):
        m = self.model
        self.x = np.zeros(m.M.shape[0])
        self.delay = np.zeros((m.lag + 1, int(self.keep.sum())), dtype=np.float32)

    def _step(self, x):
        m = self.model
        self.delay[1:] = self.delay[:-1]
        self.delay[0] = x[self.keep]
        z = ((self.delay[m.lag] - m.scaler.mu) / m.scaler.sd).astype(np.float32).astype(np.float64)
        self.x = m.M @ self.x + m.K @ z
        return (self.x + m.s_mean)[VEL_COLS[m.state]].astype(np.float32)

    def _arrays(self):
        m = self.model
        return [m.M, m.K, m.s_mean, m.scaler.mu, m.scaler.sd]


class OnlineGRU(Online):
    kind = "GRU"

    def reset(self):
        m = self.model
        net = m.net.eval()
        self.cells = []
        for k in range(m.n_layers):
            n_in = m.hidden if k else int(self.keep.sum())
            c = nn.GRUCell(n_in, m.hidden)
            for p in ["weight_ih", "weight_hh", "bias_ih", "bias_hh"]:
                getattr(c, p).data.copy_(getattr(net.gru, f"{p}_l{k}").data)
            self.cells.append(c.eval())
        self.h = [torch.zeros(1, m.hidden) for _ in self.cells]
        self.mu = torch.from_numpy(m.x_mu.astype(np.float32))
        self.sd = torch.from_numpy(m.x_sd.astype(np.float32))

    @torch.no_grad()
    def _step(self, x):
        m = self.model
        z = ((torch.from_numpy(x[self.keep].astype(np.float32)) - self.mu) / self.sd)[None]
        for k, c in enumerate(self.cells):
            self.h[k] = c(z, self.h[k])
            z = self.h[k]
        out = m.net.out(z)[0].numpy()
        return (out * m.y_sd + m.y_mu).astype(np.float32)

    def _arrays(self):
        return [p.detach().numpy() for p in self.model.net.parameters()]


ONLINE = {"Wiener": OnlineWiener, "Kalman": OnlineKalman, "GRU": OnlineGRU}


def fit(kind, X, y, position, fit_mask, val_mask=None, hyper=None, *, clutched):
    """Fit one decoder on calibration data and return its online wrapper.
    X [T, C] smoothed counts; y [T, 2] hand velocity (cm/s); position [T, 2] hand position
    (cm; Kalman pva); fit_mask: training bins; val_mask: GRU early-stopping bins.
    clutched [T] (required; Willa 2026-11-12): clutched bins never enter a fit (training,
    early-stopping or the calibration mean): the encoder sees zero velocity there while the
    label is the clutch's repositioning speed."""
    clutched = np.asarray(clutched, bool)
    if clutched.shape != (len(X),):
        raise ValueError("clutched must be one flag per bin")
    fit_mask = np.asarray(fit_mask, bool) & ~clutched
    if val_mask is not None:
        val_mask = np.asarray(val_mask, bool) & ~clutched
    h = dict(HYPER[kind] if hyper is None else hyper)
    keep = active_units(X, fit_mask, config.BIN, config.MIN_RATE_HZ)
    Xk = X[:, keep]
    if kind == "Wiener":
        model = WienerDecoder(**h).fit(Xk, y, fit_mask)
    elif kind == "Kalman":
        model = KalmanDecoder(**h).fit(Xk, y, fit_mask, position=position, bin_size=config.BIN)
    elif kind == "GRU":
        torch.set_num_threads(max(1, torch.get_num_threads()))
        model = GRUDecoder(**h).fit(Xk, y, fit_mask, val_mask)
    else:
        raise ValueError(kind)
    return ONLINE[kind](model, keep, X[fit_mask][:, keep].astype(np.float64).mean(0))


def r2(y_true, y_pred):
    """Mean over the two axes of R² (Experiment A's definition)."""
    sse = ((y_true - y_pred) ** 2).sum(0)
    sst = ((y_true - y_true.mean(0)) ** 2).sum(0)
    return float((1 - sse / sst).mean())


def batch_predict(online, X, normalize=True):
    """The vendored batch prediction for the channels the online decoder reads, on inputs
    normalized as online (causal EMA from the calibration mean). normalize=False: raw inputs
    (diagnostics only)."""
    Xk = X[:, online.keep]
    if normalize:
        Xk = running_mean_normalize(Xk, online.cal_mean)
    return online.model.predict(Xk)
