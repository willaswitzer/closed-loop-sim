"""Known-answer 2 (J-19): the day-0 encoding model reproduces monkey M's held-out activity.

REVISION 2 (Willa 2026-11-11, option c, one round only): G1 and G3 were restated AFTER the
first run failed 4 of 5 gates (3d16a58 / e305c43), before the freeze; the model then gained
optional position and acceleration terms (selected on validation only) and all gates are
re-checked ONCE on the same test block, which is therefore used a second time. If a gate
still fails, it is reported as a known limit of the simulator; there is no further round.
  G1 (revised)  ceiling = sqrt(Spearman-Brown split-half reliability) of the real test-block
                PSTH: test trials of each target split by parity (targets with >= 2 test
                trials), r between the halves' PSTHs per live channel, r_half = median over
                channels, R = 2 r_half / (1 + r_half), ceiling = sqrt(max(R, 0)). The model r
                is computed on the same targets against the full real PSTH.
                Gate: median model r >= 0.7 x ceiling (not evaluable, = fail, if R <= 0).
  G3 (revised)  drift-adjusted tolerance on the test block: d = median over live channels of
                |real_test / real_train - 1| (the recording's own within-session drift,
                measured in this script). Gate: median |sim / real - 1| <= 0.10 + d.
  G2, G4, G5 unchanged.
Revision 1 (the first run's definitions) follows.

Operational definitions, written and committed BEFORE this script was first run (2026-11-11).
All on day 0's Experiment A test block (the last 15% of rewarded trials; used once here),
"live" channels = the model's non-silent channels. The recorded velocity drives the model
with the fitted lead tau (counts at bin t from v(t + tau), as in fitting).

  G1 PSTH        per channel, condition-averaged (by target) smoothed real counts vs the
                 condition-averaged GLM expected count, smoothed identically, in the window
                 go cue - 10 .. + 40 bins, the 8 targets concatenated; Pearson r.
                 Gate: median r over live channels >= 0.7.
  G2 pseudo-R2   deviance pseudo-R2 of the GLM expected count against an intercept-only model
                 (the channel's training-block mean), on test-block rewarded-trial bins.
                 Gate: > 0 on >= 80% of live channels.
  G3 mean rate   simulated counts (the full model, seed 0, run over the whole session so the
                 history is warm) vs real counts, mean per channel over the same test bins.
                 Gate: median over live channels of |sim / real - 1| <= 0.10.
  G4 shared noise  factor analysis with k = the model's k on smoothed residuals (smoothed counts
                 minus smoothed GLM expected count), test bins, real vs simulated; the top
                 min(5, k) eigenvalues of the loading outer product.
                 Gate: every ratio sim / real within [0.5, 2].
  G5 decoder     Wiener with Experiment E's day-0 setting (40 lags, alpha 1e5) trained on real
                 day-0 training-block data (smoothed pooled channels), scored on the test block
                 fed real counts (R2_real) and simulated counts (R2_syn).
                 Gate: R2_syn >= 0.8 * R2_real.
Output: checks/encoding_known_answer.json (committed). All five gates must pass before the freeze.

Other recording days (Willa 2026-11-11, endpoint design; only after E reports, J-0): the same
gates on that day's own split and model, G5 training on that day's training block. Output:
checks/encoding_known_answer_day<d>.json, read by sim/endpoint.py's late-day rule.

    python checks/encoding_known_answer.py [--day 508]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import FactorAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import build_encoding, config, data, guards, logio  # noqa: E402
from sim.encoding import _smooth, lead  # noqa: E402
from vendor.motor_decoding.decoders import WienerDecoder, active_units, causal_gaussian_smooth  # noqa: E402

OUT = config.ROOT / "checks" / "encoding_known_answer.json"
WINDOW = (-10, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=0)
    day = ap.parse_args().day
    guards.install_write_guard()
    guards.check_day(day)
    out = OUT if day == 0 else config.ROOT / "checks" / f"encoding_known_answer_day{day}.json"
    head, dirty = logio.git_state()
    m = build_encoding.load_for_day(day)
    labels = m.meta["channels"]
    Y, _ = data.pooled_channels(day, labels)
    Y = Y.astype(np.float64)
    s = data.session(day)
    train, val, test = data.splits(day)
    live = ~m.silent
    vt = lead(s["velocity"].astype(np.float64), m.tau)
    pt = lead(s["position"].astype(np.float64), m.tau)
    lam = m.glm_rate_batch(vt, pt)
    sim = m.simulate(s["velocity"], seed=0, position=s["position"], already_led=False)

    # G1 PSTH (revision 2: relative to the test block's noise ceiling)
    tr = s["trials"]
    tr = tr[(tr.result == "R")]
    test_ids = np.unique(s["trial_ids"][test])
    Ys, Ls = _smooth(Y), _smooth(lam)
    t = s["t"]
    psth_real, psth_model, half_a, half_b = [], [], [], []
    targets = sorted(tr.target_id.unique())

    def seg_mean(rows, X):
        segs = []
        for _, r in rows.iterrows():
            g = np.searchsorted(t, r.go_cue_time)
            a, b = g + WINDOW[0], g + WINDOW[1] + 1
            if a >= 0 and b <= len(t):
                segs.append(X[a:b])
        return np.mean(segs, 0) if segs else None

    n_split_targets = 0
    for tg in targets:
        rows = tr[(tr.target_id == tg) & tr.index.isin(test_ids) & np.isfinite(tr.go_cue_time)]
        if len(rows) < 2:
            continue
        ha, hb = seg_mean(rows.iloc[0::2], Ys), seg_mean(rows.iloc[1::2], Ys)
        full_r, full_m = seg_mean(rows, Ys), seg_mean(rows, Ls)
        if ha is None or hb is None:
            continue
        n_split_targets += 1
        half_a.append(ha); half_b.append(hb); psth_real.append(full_r); psth_model.append(full_m)
    PR, PM = np.concatenate(psth_real), np.concatenate(psth_model)
    HA, HB = np.concatenate(half_a), np.concatenate(half_b)

    def colr(A, B):
        out = []
        for c in np.flatnonzero(live):
            if A[:, c].std() > 0 and B[:, c].std() > 0:
                out.append(np.corrcoef(A[:, c], B[:, c])[0, 1])
            else:
                out.append(np.nan)
        return np.array(out)
    r_psth = colr(PR, PM)
    r_half = float(np.nanmedian(colr(HA, HB)))
    R_sb = 2 * r_half / (1 + r_half)
    ceiling = float(np.sqrt(R_sb)) if R_sb > 0 else float("nan")
    g1 = {"median_r": float(np.nanmedian(r_psth)), "n_targets_split": n_split_targets,
          "r_half_median": r_half, "spearman_brown": R_sb, "ceiling": ceiling,
          "threshold": 0.7 * ceiling if np.isfinite(ceiling) else None,
          "per_channel_r": np.round(r_psth, 4).tolist()}
    g1["pass"] = bool(np.isfinite(ceiling) and g1["median_r"] >= 0.7 * ceiling)
    g1["first_run_definition_pass"] = g1["median_r"] >= 0.7

    # G2 pseudo-R2
    def dev(y, mu):
        mu = np.maximum(mu, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(y > 0, y * np.log(y / mu), 0.0)
        return 2 * (term - (y - mu)).sum(0)
    yt = Y[test][:, live]
    null = np.broadcast_to(Y[train][:, live].mean(0), yt.shape)
    pr2 = 1 - dev(yt, lam[test][:, live]) / dev(yt, null)
    g2 = {"frac_positive": float((pr2 > 0).mean()), "median": float(np.median(pr2)), "per_channel": pr2.round(4).tolist()}
    g2["pass"] = g2["frac_positive"] >= 0.8

    # G3 mean rate
    real_m, sim_m = Y[test][:, live].mean(0), sim[test][:, live].mean(0)
    ratio = sim_m / np.maximum(real_m, 1e-12)
    drift = float(np.median(np.abs(real_m / np.maximum(Y[train][:, live].mean(0), 1e-12) - 1)))
    g3 = {"median_abs_dev": float(np.median(np.abs(ratio - 1))), "within_session_drift": drift,
          "tolerance": 0.10 + drift, "per_channel_ratio": ratio.round(4).tolist()}
    g3["pass"] = g3["median_abs_dev"] <= 0.10 + drift
    g3["first_run_definition_pass"] = g3["median_abs_dev"] <= 0.10

    # G4 shared noise
    k = m.A.shape[1]
    nk = min(5, k)
    def top_eigs(counts):
        E = (_smooth(counts) - Ls)[test][:, live]
        fa = FactorAnalysis(n_components=k, random_state=0).fit(E)
        L = fa.components_.T
        return np.sort(np.linalg.eigvalsh(L @ L.T))[::-1][:nk]
    er, es = top_eigs(Y), top_eigs(sim.astype(np.float64))
    g4 = {"k": k, "eig_real": er.tolist(), "eig_sim": es.tolist(), "ratio": (es / er).tolist()}
    g4["pass"] = bool(np.all((es / er >= 0.5) & (es / er <= 2.0)))

    # G5 decoder level
    pooled_keep = active_units(Y.astype(np.float32), train, config.BIN, config.MIN_RATE_HZ)
    Xr = causal_gaussian_smooth(Y[:, pooled_keep].astype(np.float32), config.SMOOTH_SD_BINS)
    Xs = causal_gaussian_smooth(sim[:, pooled_keep].astype(np.float32), config.SMOOTH_SD_BINS)
    v = s["velocity"]
    w = WienerDecoder(n_lags=40, alpha=1e5).fit(Xr, v, train)

    def r2(a, b):
        return float((1 - ((a - b) ** 2).sum(0) / ((a - a.mean(0)) ** 2).sum(0)).mean())
    r_real = r2(v[test], w.predict(Xr, test))
    r_syn = r2(v[test], w.predict(Xs, test))
    g5 = {"r2_real": r_real, "r2_syn": r_syn, "ratio": r_syn / r_real}
    g5["pass"] = r_syn >= 0.8 * r_real

    res = {"revision": 2, "day": day, "git_head": head, "git_dirty": dirty, "encoding_fingerprint": m.fingerprint(),
           "terms": list(m.terms), "n_lags": m.n_lags, "tau": m.tau, "k": int(m.A.shape[1]),
           "n_live_channels": int(live.sum()), "n_test_trials": int(len(test_ids)),
           "G1_psth": g1, "G2_pseudo_r2": g2, "G3_mean_rate": g3, "G4_shared_noise": g4, "G5_decoder": g5}
    res["all_pass"] = all(res[g]["pass"] for g in ("G1_psth", "G2_pseudo_r2", "G3_mean_rate", "G4_shared_noise", "G5_decoder"))
    out.write_text(json.dumps(res, indent=1))
    for g in ("G1_psth", "G2_pseudo_r2", "G3_mean_rate", "G4_shared_noise", "G5_decoder"):
        print(g, {k: v for k, v in res[g].items() if not k.startswith("per_channel")})
    print("ALL PASS" if res["all_pass"] else "SOME GATE FAILED")


if __name__ == "__main__":
    main()
