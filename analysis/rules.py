"""Decision rules for H11a and H11b (design §7), as functions of plain arrays so they can be
tested on synthetic data with known answers. DRAFT until the spec is frozen.

Intervals (Willa 2026-11-11): block bootstrap. Within a block, trials are cut into runs of
RUN_LEN = 4 consecutive outward trials (the last run may be shorter; runs never cross
blocks), and runs are resampled with replacement within each session x condition cell.
Comparisons across sessions also resample sessions with replacement (each drawn slot gets
its own within-session draw). Run lengths 2 and 8 are reported as a descriptive
sensitivity check. Percentile intervals; N_BOOT resamples.

A cell is a list of blocks; a block is the ordered 1-D array of its outward trials' log
acquisition times (failures at the timeout, exclusions removed).
"""
from itertools import combinations

import numpy as np

N_BOOT = 10_000
RUN_LEN = 4
SENSITIVITY_RUN_LENS = (2, 8)
STABLE_RISE = 0.15                 # J-17: a 15% rise in T from day 0 to day 508
MAX_DAY = 508
DELTA = float(np.log(1 + STABLE_RISE) / np.log10(1 + MAX_DAY))   # slope margin, log T per log10 day


# ------------------------------------------------------------------ resampling primitives
def runs(cell, run_len):
    """(sum, count) of each run of `run_len` consecutive trials, over the cell's blocks."""
    sums, ns = [], []
    for block in cell:
        b = np.asarray(block, float)
        for i in range(0, len(b), run_len):
            sums.append(b[i:i + run_len].sum())
            ns.append(len(b[i:i + run_len]))
    return np.array(sums), np.array(ns, float)


def cell_mean(cell):
    v = np.concatenate([np.asarray(b, float) for b in cell])
    return float(v.mean())


def boot_cell(cell, rng, shape, run_len):
    """Resampled cell means, array of `shape`."""
    s, n = runs(cell, run_len)
    idx = rng.integers(0, len(s), size=tuple(shape) + (len(s),))
    return s[idx].sum(-1) / n[idx].sum(-1)


def draw_sessions(rng, n_sessions, n_boot):
    return rng.integers(0, n_sessions, size=(n_boot, n_sessions))


def _q(a, lo, hi):
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi)))


# ------------------------------------------------------------------ H11a
MODES = ("confirmatory", "estimation")


def h11a(days, fixed, adaptive, n_boot=N_BOOT, seed=0, delta=DELTA, run_len=RUN_LEN, mode="confirmatory"):
    """days: recording day of sessions 1-7; fixed, adaptive: per session, a cell (list of
    blocks of ordered log-times). Slope of the cell mean log T on log10(1 + day), per condition.

    The contrasts are ACROSS sessions (recording days), not paired within a session:
      x_s = log10(1 + day_s);  y_s^c = mean log T over all kept outward trials of session s's
      condition-c blocks (trial-weighted, cell_mean);
      slope_c = sum_s (x_s - xbar)(y_s^c - ybar^c) / sum_s (x_s - xbar)^2
      fixed rises: 95% CI of slope_fixed above 0;
      interaction: 95% CI of slope_fixed - slope_adaptive above 0 (the same resampled sessions).
    Verdict (Willa 2026-11-11; the stability arm is DESCRIPTIVE, outside the verdict):
      supported iff fixed rises and the interaction holds; not supported iff slope_fixed's 95% CI
      upper bound < delta; inconclusive otherwise.
    Reported, descriptive: adaptive stable (one-sided non-inferiority: the UPPER bound of the 90%
      CI of slope_adaptive < +delta) and adaptive rises beyond the margin (95% CI lower > delta).
    mode "estimation" (the pre-freeze power decision): the same estimates and CIs, verdict None.
    Endpoint design (S2-S7 = 3 x day 0 + 3 x the late day): x takes two values, so each slope is
    the day-0 vs late-day contrast divided by log10(1 + late day).
    CIs: sessions resampled with replacement, runs of run_len trials within each drawn cell.
    Practice confound: S1 (day 0) is always the first H11a session, so session order correlates
    with x (mean r = 0.22 under the endpoint design, 0.50 under the earlier all-days design, over
    the schedule's random orders of S2-S7); my practice gains push both
    slopes down. slope_adaptive alone is therefore confounded with practice (biased toward passing
    the one-sided stability test); the learning-adjusted comparison is the interaction,
    slope_fixed - slope_adaptive, on the same resampled sessions, in which practice common to both
    conditions cancels."""
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    S = len(days)
    x = np.log10(1 + np.asarray(days, float))
    mf = np.array([cell_mean(c) for c in fixed])
    ma = np.array([cell_mean(c) for c in adaptive])
    sf, sa = _slope(x, mf), _slope(x, ma)
    # each session gets n_boot x S independent within-session draws (one per drawn slot)
    bf = np.stack([boot_cell(c, rng, (n_boot, S), run_len) for c in fixed])     # [S, n_boot, S]
    ba = np.stack([boot_cell(c, rng, (n_boot, S), run_len) for c in adaptive])
    pick = draw_sessions(rng, S, n_boot)                                          # [n_boot, S]
    slot = np.arange(S)[None, :]
    rows = np.arange(n_boot)[:, None]
    yf, ya, xs = bf[pick, rows, slot], ba[pick, rows, slot], x[pick]
    sf_b, sa_b = _slopes(xs, yf), _slopes(xs, ya)
    ci_f = _q(sf_b, 2.5, 97.5)
    ci_a90 = _q(sa_b, 5, 95)
    ci_a95 = _q(sa_b, 2.5, 97.5)
    ci_i = _q(sf_b - sa_b, 2.5, 97.5)
    fixed_rises = ci_f[0] > 0
    adaptive_stable = ci_a90[1] < delta                    # one-sided non-inferiority
    interaction = ci_i[0] > 0
    adaptive_rises_beyond_margin = ci_a95[0] > delta       # descriptive (left the verdict 2026-11-11)
    # Not supported takes precedence: a fixed slope resolved below the margin.
    if mode == "estimation":
        verdict = None
    elif ci_f[1] < delta:
        verdict = "not supported"
    elif fixed_rises and interaction:
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "mode": mode, "delta": delta, "run_len": run_len,
            "adaptive_rises_beyond_margin_descriptive": adaptive_rises_beyond_margin,
            "slope_fixed": sf, "ci95_fixed": ci_f,
            "slope_adaptive": sa, "ci90_adaptive": ci_a90, "ci95_adaptive": ci_a95,
            "slope_diff": sf - sa, "ci95_diff": ci_i,
            "fixed_rises": fixed_rises, "adaptive_stable": adaptive_stable, "interaction": interaction,
            "n_degenerate_resamples": int((~np.isfinite(sf_b)).sum()),
            "cell_means_fixed": mf.tolist(), "cell_means_adaptive": ma.tolist()}


def _slope(x, y):
    xc = np.asarray(x, float) - np.mean(x)
    return float((xc * (np.asarray(y) - np.mean(y))).sum() / (xc ** 2).sum())


def _slopes(X, Y):
    """Row-wise OLS slopes; NaN where all x in a row are equal (degenerate resample)."""
    xc = X - X.mean(1, keepdims=True)
    den = (xc ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (xc * (Y - Y.mean(1, keepdims=True))).sum(1) / den
    out[den < 1e-12] = np.nan
    return out


def learning_check(s1_cell, s8_cell, delta_rise=STABLE_RISE, n_boot=N_BOOT, seed=0, run_len=RUN_LEN):
    """Session 8 (day 0 again) minus session 1, per condition: mean log T difference with a
    within-session block-bootstrap CI (two fixed sessions, nothing to resample across);
    reported with H11a, never changes the verdict."""
    rng = np.random.default_rng(seed)
    d = cell_mean(s8_cell) - cell_mean(s1_cell)
    b = boot_cell(s8_cell, rng, (n_boot,), run_len) - boot_cell(s1_cell, rng, (n_boot,), run_len)
    return {"diff_mean_log_t": float(d), "ci95": _q(b, 2.5, 97.5), "exceeds_margin": abs(d) > np.log(1 + delta_rise)}


# ------------------------------------------------------------------ H11b
def offline_runs(y_true, y_pred, trial_of_bin, run_len):
    """Per run of `run_len` consecutive held-out calibration trials: the sufficient statistics
    of R² per axis (n, sum y, sum y², sse)."""
    trials = np.unique(trial_of_bin)
    stats = []
    for i in range(0, len(trials), run_len):
        m = np.isin(trial_of_bin, trials[i:i + run_len])
        yt, yp = y_true[m].astype(float), y_pred[m].astype(float)
        stats.append(np.concatenate([[m.sum()], yt.sum(0), (yt ** 2).sum(0), ((yt - yp) ** 2).sum(0)]))
    return np.array(stats)                         # [n_runs, 7]


def _r2_from(st):
    n = st[..., 0:1]
    sy, syy, sse = st[..., 1:3], st[..., 3:5], st[..., 5:7]
    sst = syy - sy ** 2 / n
    return (1 - sse / sst).mean(-1)


def h11b(offline, closed, n_boot=N_BOOT, seed=0, run_len=RUN_LEN, mode="confirmatory"):
    """offline: {decoder: list over sessions of (y_true, y_pred, trial_of_bin)} from the held-out
    25% of each calibration block (the same bins for every decoder within a session);
    closed: {decoder: list over sessions of cells}. Offline score = mean over sessions of R²;
    closed-loop score = mean over sessions of -mean log T (higher is better on both).
    Sessions are resampled jointly for all decoders (paired); within a session, offline runs
    are resampled with the same indices for every decoder (paired on the same bins)."""
    rng = np.random.default_rng(seed)
    names = sorted(offline)
    S = len(offline[names[0]])
    pick = draw_sessions(rng, S, n_boot)                                   # [n_boot, S]
    off_pt, cl_pt, off_b, cl_b = {}, {}, {}, {}
    st = {d: [offline_runs(*offline[d][s], run_len) for s in range(S)] for d in names}
    r_idx = [rng.integers(0, len(st[names[0]][s]), size=(n_boot, S, len(st[names[0]][s]))) for s in range(S)]
    for d in names:
        off_pt[d] = float(np.mean([_r2_from(st[d][s].sum(0)) for s in range(S)]))
        cl_pt[d] = float(-np.mean([cell_mean(c) for c in closed[d]]))
        per_s = np.stack([_r2_from(st[d][s][r_idx[s]].sum(-2)) for s in range(S)])   # [S, n_boot, S]
        cl_s = np.stack([-boot_cell(c, rng, (n_boot, S), run_len) for c in closed[d]])
        rows, slot = np.arange(n_boot)[:, None], np.arange(S)[None, :]
        off_b[d] = per_s[pick, rows, slot].mean(1)
        cl_b[d] = cl_s[pick, rows, slot].mean(1)
    pairs = []
    for a, b in combinations(names, 2):
        ci_o = _q(off_b[a] - off_b[b], 2.5, 97.5)
        ci_c = _q(cl_b[a] - cl_b[b], 2.5, 97.5)
        pt_o, pt_c = off_pt[a] - off_pt[b], cl_pt[a] - cl_pt[b]
        pairs.append({"pair": (a, b), "offline_diff": pt_o, "ci_offline": ci_o, "closed_diff": pt_c,
                      "ci_closed": ci_c, "opposite": bool(np.sign(pt_o) != np.sign(pt_c)),
                      "resolved_offline": ci_o[0] > 0 or ci_o[1] < 0,
                      "resolved_closed": ci_c[0] > 0 or ci_c[1] < 0})
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "estimation":
        verdict = None
    elif any(p["opposite"] and p["resolved_offline"] and p["resolved_closed"] for p in pairs):
        verdict = "supported"
    elif all(not p["opposite"] for p in pairs) and all(p["resolved_closed"] for p in pairs):
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    rank = lambda s: {d: i for i, d in enumerate(sorted(names, key=lambda k: -s[k]))}
    ro, rc = rank(off_pt), rank(cl_pt)
    n = len(names)
    rho = 1 - 6 * sum((ro[d] - rc[d]) ** 2 for d in names) / (n * (n * n - 1))
    return {"verdict": verdict, "mode": mode, "run_len": run_len, "offline_r2": off_pt, "closed_score": cl_pt,
            "pairs": pairs, "rank_offline": ro, "rank_closed": rc, "spearman": rho}


def sensitivity(fn, *args, lens=SENSITIVITY_RUN_LENS, **kw):
    """Descriptive: the same rule at other run lengths (never changes the verdict)."""
    return {L: fn(*args, run_len=L, **kw) for L in lens}
