"""Decision rules for H11a and H11b (design §7), as functions of plain arrays so they can be
tested on synthetic data with known answers. DRAFT until the spec is frozen.

Intervals: bootstrap over outward trials within each session x condition cell (sessions
fixed), percentile intervals.
"""
from itertools import combinations

import numpy as np

N_BOOT = 10_000
STABLE_RISE = 0.15                 # J-17: a 15% rise in T from day 0 to day 508
MAX_DAY = 508
DELTA = float(np.log(1 + STABLE_RISE) / np.log10(1 + MAX_DAY))   # slope margin, log T per log10 day


def _slope(x, y):
    x = np.asarray(x, float)
    xc = x - x.mean()
    return float((xc * (np.asarray(y) - np.mean(y))).sum() / (xc ** 2).sum())


def _boot_cell_means(cells, rng, n_boot):
    """cells: list of 1-D arrays (trial log-times). Returns [n_boot, n_cells] of resampled means."""
    out = np.empty((n_boot, len(cells)))
    for j, c in enumerate(cells):
        c = np.asarray(c, float)
        idx = rng.integers(0, len(c), size=(n_boot, len(c)))
        out[:, j] = c[idx].mean(1)
    return out


def h11a(days, fixed_logt, adaptive_logt, n_boot=N_BOOT, seed=0, delta=DELTA):
    """days: recording day of each of the sessions 1-7; fixed_logt / adaptive_logt: per
    session, the array of log acquisition times (outward trials, failures at the timeout,
    exclusions removed). Returns the verdict and the numbers."""
    rng = np.random.default_rng(seed)
    x = np.log10(1 + np.asarray(days, float))
    mf = np.array([np.mean(c) for c in fixed_logt])
    ma = np.array([np.mean(c) for c in adaptive_logt])
    bf = _boot_cell_means(fixed_logt, rng, n_boot)
    ba = _boot_cell_means(adaptive_logt, rng, n_boot)
    xc = x - x.mean()
    sf_b = (bf - bf.mean(1, keepdims=True)) @ xc / (xc ** 2).sum()
    sa_b = (ba - ba.mean(1, keepdims=True)) @ xc / (xc ** 2).sum()
    sf, sa = _slope(x, mf), _slope(x, ma)
    q = lambda a, lo, hi: (float(np.percentile(a, lo)), float(np.percentile(a, hi)))
    ci_f = q(sf_b, 2.5, 97.5)
    ci_a90 = q(sa_b, 5, 95)
    ci_a95 = q(sa_b, 2.5, 97.5)
    ci_i = q(sf_b - sa_b, 2.5, 97.5)
    fixed_rises = ci_f[0] > 0
    adaptive_stable = -delta < ci_a90[0] and ci_a90[1] < delta
    interaction = ci_i[0] > 0
    # Not supported takes precedence: a fixed slope resolved below the margin is "stable" by
    # the same margin that defines the adaptive decoder's stability.
    if ci_f[1] < delta or ci_a95[0] > delta:
        verdict = "not supported"
    elif fixed_rises and adaptive_stable and interaction:
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "delta": delta,
            "slope_fixed": sf, "ci95_fixed": ci_f,
            "slope_adaptive": sa, "ci90_adaptive": ci_a90, "ci95_adaptive": ci_a95,
            "slope_diff": sf - sa, "ci95_diff": ci_i,
            "fixed_rises": fixed_rises, "adaptive_stable": adaptive_stable, "interaction": interaction,
            "cell_means_fixed": mf.tolist(), "cell_means_adaptive": ma.tolist()}


def learning_check(s1_logt, s8_logt, delta_rise=STABLE_RISE):
    """Session 8 (day 0 again) vs session 1, per condition: difference in mean log T and
    whether it exceeds the J-17 margin (reported with H11a; never changes the verdict)."""
    d = float(np.mean(s8_logt) - np.mean(s1_logt))
    return {"diff_mean_log_t": d, "exceeds_margin": abs(d) > np.log(1 + delta_rise)}


def h11b(offline, closed, n_boot=N_BOOT, seed=0):
    """offline: {decoder: list over sessions of (y_true [n, 2], y_pred [n, 2], trial_of_bin [n])}
    from the held-out 25% of each calibration block; closed: {decoder: list over sessions of
    arrays of trial log-times}. Offline score = mean over sessions of R²; closed-loop score =
    mean over sessions of -mean log T (higher is better on both)."""
    rng = np.random.default_rng(seed)
    names = sorted(offline)
    off_pt, off_b, cl_pt, cl_b = {}, {}, {}, {}
    for d in names:
        r_pt, r_b = [], []
        for (yt, yp, tob) in offline[d]:
            r_pt.append(_r2(yt, yp))
            r_b.append(_boot_r2(yt, yp, tob, rng, n_boot))
        off_pt[d], off_b[d] = float(np.mean(r_pt)), np.mean(r_b, axis=0)
        cells = closed[d]
        cl_pt[d] = float(-np.mean([np.mean(c) for c in cells]))
        cl_b[d] = -_boot_cell_means(cells, rng, n_boot).mean(1)
    pairs = []
    for a, b in combinations(names, 2):
        do, dc = off_b[a] - off_b[b], cl_b[a] - cl_b[b]
        ci_o = (float(np.percentile(do, 2.5)), float(np.percentile(do, 97.5)))
        ci_c = (float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5)))
        pt_o, pt_c = off_pt[a] - off_pt[b], cl_pt[a] - cl_pt[b]
        res_o = ci_o[0] > 0 or ci_o[1] < 0
        res_c = ci_c[0] > 0 or ci_c[1] < 0
        pairs.append({"pair": (a, b), "offline_diff": pt_o, "ci_offline": ci_o, "closed_diff": pt_c,
                      "ci_closed": ci_c, "opposite": np.sign(pt_o) != np.sign(pt_c),
                      "resolved_offline": res_o, "resolved_closed": res_c})
    if any(p["opposite"] and p["resolved_offline"] and p["resolved_closed"] for p in pairs):
        verdict = "supported"
    elif all(not p["opposite"] for p in pairs) and all(p["resolved_closed"] for p in pairs):
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    rank = lambda s: {d: i for i, d in enumerate(sorted(names, key=lambda k: -s[k]))}
    ro, rc = rank(off_pt), rank(cl_pt)
    n = len(names)
    rho = 1 - 6 * sum((ro[d] - rc[d]) ** 2 for d in names) / (n * (n * n - 1))
    return {"verdict": verdict, "offline_r2": off_pt, "closed_score": cl_pt, "pairs": pairs,
            "rank_offline": ro, "rank_closed": rc, "spearman": rho}


def _r2(yt, yp):
    sse = ((yt - yp) ** 2).sum(0)
    sst = ((yt - yt.mean(0)) ** 2).sum(0)
    return float((1 - sse / sst).mean())


def _boot_r2(yt, yp, trial_of_bin, rng, n_boot):
    """R² with whole trials resampled (bins grouped by trial)."""
    trials = np.unique(trial_of_bin)
    groups = [np.flatnonzero(trial_of_bin == t) for t in trials]
    out = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        out[i] = _r2(yt[idx], yp[idx])
    return out
