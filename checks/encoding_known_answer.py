"""Known-answer 2 (J-19): the day-0 encoding model reproduces monkey M's held-out activity.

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

    python checks/encoding_known_answer.py
"""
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
    guards.install_write_guard()
    head, dirty = logio.git_state()
    m = build_encoding.load_for_day(0)
    labels = m.meta["channels"]
    Y, _ = data.pooled_channels(0, labels)
    Y = Y.astype(np.float64)
    s = data.session(0)
    train, val, test = data.splits(0)
    live = ~m.silent
    vt = lead(s["velocity"].astype(np.float64), m.tau)
    lam = m.glm_rate_batch(vt)
    sim = m.simulate(s["velocity"], seed=0, already_led=False)

    # G1 PSTH
    tr = s["trials"]
    tr = tr[(tr.result == "R")]
    test_ids = np.unique(s["trial_ids"][test])
    Ys, Ls = _smooth(Y), _smooth(lam)
    t = s["t"]
    psth_real, psth_model = [], []
    targets = sorted(tr.target_id.unique())
    for tg in targets:
        rows = tr[(tr.target_id == tg) & tr.index.isin(test_ids) & np.isfinite(tr.go_cue_time)]
        segs_r, segs_m = [], []
        for _, r in rows.iterrows():
            g = np.searchsorted(t, r.go_cue_time)
            a, b = g + WINDOW[0], g + WINDOW[1] + 1
            if a >= 0 and b <= len(t):
                segs_r.append(Ys[a:b])
                segs_m.append(Ls[a:b])
        if segs_r:
            psth_real.append(np.mean(segs_r, 0))
            psth_model.append(np.mean(segs_m, 0))
    PR, PM = np.concatenate(psth_real), np.concatenate(psth_model)
    r_psth = np.array([np.corrcoef(PR[:, c], PM[:, c])[0, 1] for c in np.flatnonzero(live)])
    g1 = {"median_r": float(np.nanmedian(r_psth)), "n_targets_with_trials": len(psth_real),
          "per_channel_r": r_psth.round(4).tolist()}
    g1["pass"] = g1["median_r"] >= 0.7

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
    g3 = {"median_abs_dev": float(np.median(np.abs(ratio - 1))), "per_channel_ratio": ratio.round(4).tolist()}
    g3["pass"] = g3["median_abs_dev"] <= 0.10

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

    res = {"git_head": head, "git_dirty": dirty, "encoding_fingerprint": m.fingerprint(),
           "n_live_channels": int(live.sum()), "n_test_trials": int(len(test_ids)),
           "G1_psth": g1, "G2_pseudo_r2": g2, "G3_mean_rate": g3, "G4_shared_noise": g4, "G5_decoder": g5}
    res["all_pass"] = all(res[g]["pass"] for g in ("G1_psth", "G2_pseudo_r2", "G3_mean_rate", "G4_shared_noise", "G5_decoder"))
    OUT.write_text(json.dumps(res, indent=1))
    for g in ("G1_psth", "G2_pseudo_r2", "G3_mean_rate", "G4_shared_noise", "G5_decoder"):
        print(g, {k: v for k, v in res[g].items() if not k.startswith("per_channel")})
    print("ALL PASS" if res["all_pass"] else "SOME GATE FAILED")


if __name__ == "__main__":
    main()
