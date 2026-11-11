"""H11a interval evaluation (Willa 2026-11-11), pre-registered in docs/decision-log.md BEFORE this
script was first run. Synthetic data only; no session, pilot or recording is involved.

Data model (as checks/power.py stability mode): S1-S7 at recording days 0..508,
x_s = log10(1 + day_s); two blocks per condition per session, `per_block` trials each;
log T = slope_c * x_s + u_{s,c} + e, with u_{s,c} ~ N(0, session_sd) drawn independently per
session x condition (no shared component, so the A - F difference has session SD
session_sd * sqrt(2); conservative) and e ~ N(0, within_sd) i.i.d.
Scenarios: null (slope_F = slope_A = 0); effect (slope_F = EFFECT, slope_A = 0), EFFECT = the
design's assumed effect, a 15% rise in T from day 0 to day 508 (design §5.4 J-16 sizing),
= log(1.15) / log10(509) = delta.

(1) Current interval (analysis/rules.h11a, session bootstrap, runs of 4, n_boot 2000): power of
    the interaction rule (lower bound of the 95% CI of slope_F - slope_A > 0) in the effect
    scenario. BOOT_REPS replicates per cell.
(2) Alternative, t-based on the 7 session means y_s^c (trial-weighted cell means): OLS slope,
    SE = sqrt(SSR / (n - 2) / Sxx), t quantiles with n - 2 = 5 df.
    stability: holds iff slope_A + t(0.95, 5) * SE < delta (upper bound of the 90% CI);
    interaction: d_s = y_s^A - y_s^F, slope_d by OLS; holds iff the upper bound of its 95% CI
      (t(0.975, 5)) < 0, i.e. the lower bound of the 95% CI of slope_F - slope_A > 0.
    Coverage (the bound each rule uses, nominal 0.95 for both):
      stability: P(true slope_A <= upper bound of the 90% CI) (one-sided, nominal 0.95);
      interaction: P(true slope_d inside the two-sided 95% CI) (nominal 0.95).
    Also reported, not decisive: two-sided 90% coverage for slope_A, one-sided coverage for slope_d.
    T_REPS replicates per cell, null and effect scenarios; power = stability in the null
    scenario (true slope_A = 0), interaction in the effect scenario.
Grid: within_sd 0.2-0.5 x per_block 24-48, session_sd 0.05 (assumed) and 0.10 (information).
Output: checks/interval_eval.json.

    python checks/interval_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import rules  # noqa: E402
from sim import config, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "interval_eval.json"
DAYS = (0, 14, 32, 144, 303, 463, 508)
X = np.log10(1 + np.array(DAYS, float))
EFFECT = rules.DELTA
WITHIN = (0.2, 0.3, 0.4, 0.5)
PER_BLOCK = (24, 32, 40, 48)
SESSION_SD = (0.05, 0.10)
T_REPS, BOOT_REPS, N_BOOT = 2000, 1000, 2000
T90 = stats.t.ppf(0.95, len(DAYS) - 2)
T95 = stats.t.ppf(0.975, len(DAYS) - 2)


def simulate(rng, slope_f, slope_a, within_sd, per_block, session_sd):
    """Per condition: list over sessions of [block, block] arrays of log T."""
    def cond(slope):
        return [[slope * x + u + within_sd * rng.normal(size=per_block) for _ in range(2)]
                for x, u in zip(X, session_sd * rng.normal(size=len(X)))]
    return cond(slope_f), cond(slope_a)


def ols(y):
    xc = X - X.mean()
    sxx = (xc ** 2).sum()
    b = (xc * (y - y.mean())).sum() / sxx
    resid = y - y.mean() - b * xc
    se = np.sqrt((resid ** 2).sum() / (len(X) - 2) / sxx)
    return b, se


def t_intervals(fixed, adaptive):
    ya = np.array([np.concatenate(c).mean() for c in adaptive])
    yf = np.array([np.concatenate(c).mean() for c in fixed])
    ba, sa = ols(ya)
    bd, sd = ols(ya - yf)
    return {"a_lo90": ba - T90 * sa, "a_hi90": ba + T90 * sa,
            "d_lo95": bd - T95 * sd, "d_hi95": bd + T95 * sd}


def t_cell(within_sd, per_block, session_sd, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for scen, (sf, sa) in (("null", (0.0, 0.0)), ("effect", (EFFECT, 0.0))):
        true_a, true_d = sa, sa - sf
        cov_a1 = cov_a2 = cov_d2 = cov_d1 = stable = inter = 0
        for _ in range(T_REPS):
            iv = t_intervals(*simulate(rng, sf, sa, within_sd, per_block, session_sd))
            cov_a1 += true_a <= iv["a_hi90"]
            cov_a2 += iv["a_lo90"] <= true_a <= iv["a_hi90"]
            cov_d2 += iv["d_lo95"] <= true_d <= iv["d_hi95"]
            cov_d1 += true_d <= iv["d_hi95"]
            stable += iv["a_hi90"] < rules.DELTA
            inter += iv["d_hi95"] < 0
        out[scen] = {"coverage_stability_onesided": cov_a1 / T_REPS, "coverage_interaction_twosided": cov_d2 / T_REPS,
                     "info_coverage_slopeA_twosided90": cov_a2 / T_REPS,
                     "info_coverage_interaction_onesided": cov_d1 / T_REPS,
                     "P_stable": stable / T_REPS, "P_interaction": inter / T_REPS}
    return {"coverage": {s: {k: v for k, v in out[s].items() if "coverage" in k} for s in out},
            "power_stability": out["null"]["P_stable"], "power_interaction": out["effect"]["P_interaction"],
            "info_P_interaction_under_null": out["null"]["P_interaction"]}


def boot_interaction_power(within_sd, per_block, session_sd, seed):
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(BOOT_REPS):
        fixed, adaptive = simulate(rng, EFFECT, 0.0, within_sd, per_block, session_sd)
        hits += rules.h11a(list(DAYS), fixed, adaptive, n_boot=N_BOOT, seed=int(rng.integers(2**31)))["interaction"]
    return hits / BOOT_REPS


def decide(res):
    """The pre-registered criterion, at within_sd 0.3 and session_sd 0.05."""
    cells = {n: res["t"][f"session_sd=0.05|within_sd=0.3|per_block={n}"] for n in PER_BLOCK}
    out = {}
    for rule, cov_key, pw_key in (("stability", "coverage_stability_onesided", "power_stability"),
                                  ("interaction", "coverage_interaction_twosided", "power_interaction")):
        cov_ok = all(c["coverage"][s][cov_key] >= 0.94 for c in cells.values() for s in ("null", "effect"))
        pw_ok = any(c[pw_key] >= 0.80 for c in cells.values())
        out[rule] = {"coverage_ok": cov_ok, "power_ok": pw_ok,
                     "interval": "t-based" if cov_ok and pw_ok else "bootstrap (unchanged)"}
    out["stability_arm"] = ("tested with the t-based CI (trial count still set at the pilot by the registered remedy)"
                            if out["stability"]["interval"] == "t-based" else "descriptive, as already registered")
    return out


def main():
    guards.install_write_guard()
    head, dirty = logio.git_state()
    res = {"git_head": head, "git_dirty": dirty, "effect_slope": EFFECT, "delta": rules.DELTA,
           "t_reps": T_REPS, "boot_reps": BOOT_REPS, "n_boot": N_BOOT, "t": {}, "boot_interaction_power": {}}
    i = 0
    for ssd in SESSION_SD:
        for w in WITHIN:
            for n in PER_BLOCK:
                key = f"session_sd={ssd}|within_sd={w}|per_block={n}"
                i += 1
                res["t"][key] = t_cell(w, n, ssd, 100_000 + i)
                res["boot_interaction_power"][key] = boot_interaction_power(w, n, ssd, 200_000 + i)
                print(key, "boot interaction", res["boot_interaction_power"][key], "| t stability",
                      res["t"][key]["power_stability"], "t interaction", res["t"][key]["power_interaction"], flush=True)
    res["decision"] = decide(res)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
