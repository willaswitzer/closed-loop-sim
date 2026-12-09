"""Experiment J-S (spec docs/specs/experiment-js-v2.md, frozen sha256 56cb8d3bd028; v1 was b7b9a8934158): shared pieces.

THE NEURAL ACTIVITY IS SIMULATED. Offline only: logged hand-mode kinematics are replayed through
encoding models and decoders; nothing here re-decides or re-estimates H11a.
"""
import hashlib
import json

import numpy as np

from sim import build_encoding, config, data, logio, rate_ceiling
from sim.decoders import OnlineSmoother
from sim.encoding import (RIDGE, EncodingModel, Simulator, features, lead)

SPEC = config.ROOT / "docs" / "specs" / "experiment-js-v2.md"
SPEC_SHA256 = "56cb8d3bd0288492f2d052623a9b366918b48a8bc6e6afffd56c172eadc8ac1f"   # v2 (v1: b7b9a8934158)
JS_SEED = 20261209
BLOCK_SESSIONS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]
SCORED_SESSIONS = ["S2", "S3", "S4", "S5", "S6", "S7", "S8"]
EXISTING = {(0, "S0"): "e0207512cab1c107", (508, "S508"): "4afd22c5f9e9a87d"}
NEW_CELLS = [(0, "S508"), (508, "S0")]
CELLS = [(0, "S0"), (0, "S508"), (508, "S0"), (508, "S508")]
JS_DIR = config.ROOT / "models" / "encoding_js"
FIXED_FINGERPRINT = "a26e85a18b2191db"     # sessions/S1/session.json fixed_fingerprint


def check_spec_and_tree(allow_dirty=False):
    h = hashlib.sha256(SPEC.read_bytes()).hexdigest()
    if h != SPEC_SHA256:
        raise SystemExit(f"spec sha256 {h} is not the frozen {SPEC_SHA256}")
    head, dirty = logio.git_state()
    if dirty and not allow_dirty:
        raise SystemExit("tree is dirty: J-S results come from committed code on a clean tree")
    return head, dirty


def structures():
    """S0 and S508 read from the two existing model files: (terms, tau, L, k)."""
    out = {}
    for day, name in [(0, "S0"), (508, "S508")]:
        m = build_encoding.load_for_day(day)
        out[name] = {"terms": tuple(m.terms), "tau": int(m.tau), "L": int(m.n_lags), "k": int(m.A.shape[1])}
    return out


def fit_fixed_structure(day, S):
    """sim/build_encoding.build(day)'s call to EncodingModel.fit, unchanged except that the
    structure is fixed by one-element grids instead of selected."""
    labels, _ = data.day0_channels()
    Y, missing = data.pooled_channels(day, labels)
    s = data.session(day)
    train, val, _ = data.splits(day)
    clip = data.speed_clip(config.DAY0)
    pos_clip, acc_clip = data.kinematic_clips(config.DAY0)
    meta = {"day": day, "session": s["session"], "channels": labels, "n_missing_labels": missing,
            "source": "fit", "clips_from_day": config.DAY0}
    m = EncodingModel.fit(Y, s["velocity"], train, val, clip, meta=meta, position=s["position"],
                          term_sets=(S["terms"],), pos_clip=pos_clip, acc_clip=acc_clip,
                          lead_grid=(S["tau"],), lag_grid=(S["L"],), k_grid=(S["k"],))
    return m


def model_path(day, sname):
    return JS_DIR / f"day{day}_{sname}.npz"


def load_cell(day, sname):
    if (day, sname) in EXISTING:
        m = build_encoding.load_for_day(day)
        if m.fingerprint() != EXISTING[(day, sname)]:
            raise RuntimeError(f"cell {(day, sname)}: fingerprint {m.fingerprint()}")
        return m
    return EncodingModel.load(model_path(day, sname))


def convergence(m, day):
    """Spec criteria 2 and 3 (criterion 1, fit returned, is the caller's): finite parameters,
    0 < rho < 1, and max |Newton step| < 1e-6 recomputed at the returned GLM coefficients on the
    training block (fit_poisson's formula and ridge)."""
    s = data.session(day)
    labels = m.meta["channels"]
    Y, _ = data.pooled_channels(day, labels)
    Y = np.asarray(Y, dtype=np.float64)
    train, _, _ = data.splits(day)
    live = ~m.silent
    pt = lead(s["position"], m.tau)
    Phi = features(lead(s["velocity"], m.tau), m.n_lags, m.speed_clip, pt, m.terms,
                   pos_clip=m.pos_clip, acc_clip=m.acc_clip)[train]
    Yt = Y[train][:, live]
    T, p = Phi.shape
    X = np.column_stack([np.ones(T), Phi])
    beta = np.column_stack([m.b[live], m.W[live]])
    P = RIDGE * np.eye(p + 1)
    P[0, 0] = 0.0
    eta = np.clip(X @ beta.T, -30, 10)
    mu = np.exp(eta)
    grad = X.T @ (Yt - mu) - (P @ beta.T)
    max_step = 0.0
    for c in range(Yt.shape[1]):
        H = (X * mu[:, c:c + 1]).T @ X + P
        st = np.linalg.solve(H, grad[:, c])
        a = float(np.max(np.abs(st)))
        if a > max_step:
            max_step = a
    finite = True
    for arr in (m.b, m.W, m.A, np.array([m.rho])):
        if not np.all(np.isfinite(arr)):
            finite = False
    rho_ok = bool(0.0 < m.rho < 1.0)
    return {"finite": finite, "rho": float(m.rho), "rho_in_0_1": rho_ok, "max_newton_step": max_step,
            "newton_ok": max_step < 1e-6, "converged_2_3": bool(finite and rho_ok and max_step < 1e-6)}


def load_block(session):
    """A hand-mode calibration block's logged arrays and record."""
    d = config.ROOT / "sessions" / session
    z = np.load(d / "01_calibration.npz")
    rec = json.loads((d / "01_calibration.json").read_text())
    if rec["meta"]["mode"] != "hand":
        raise RuntimeError(f"{session}: calibration block is not hand mode")
    arrays = {}
    for k in ("hand_vel", "hand_pos", "tracked", "clutched", "intended_pos", "counts", "smoothed"):
        arrays[k] = z[k]
    return arrays, rec


def encoder_inputs(arrays):
    """As sim/loop.py: v_enc = hand velocity if tracked and not clutched, else 0; p = intended position."""
    v = np.asarray(arrays["hand_vel"], dtype=np.float64).copy()
    use = np.asarray(arrays["tracked"], bool) & ~np.asarray(arrays["clutched"], bool)
    v[~use] = 0.0
    return v, np.asarray(arrays["intended_pos"], dtype=np.float64)


def replay(model, v, p, seed):
    """The loop's encoder and smoother, tick by tick: Simulator(guard=True, the day's ceiling)
    then OnlineSmoother. Returns (counts uint8-valued float32 [T, C], smoothed float32 [T, C])."""
    enc = Simulator(model, seed, guard=True, ceiling=rate_ceiling.ceiling_for(model))
    sm = OnlineSmoother(len(model.b))
    T = len(v)
    counts = np.zeros((T, len(model.b)), dtype=np.float32)
    smoothed = np.zeros((T, len(model.b)), dtype=np.float32)
    for t in range(T):
        c = enc.step(v[t], p[t])
        counts[t] = c
        smoothed[t] = sm.step(c)
    return counts, smoothed


def trial_labels(rec, T):
    """sim/protocol._calibration_trial_labels from the logged events."""
    lab = np.full(T, -1, dtype=np.int32)
    for e in rec["events"]:
        if e["event"] == "target_on" and e["tick"] + 1 < T:
            lab[e["tick"] + 1:] = e["trial"]
    return lab
