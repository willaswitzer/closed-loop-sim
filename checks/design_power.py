"""H11b power and one alternative H11a session design (Willa 2026-11-11), pre-registered in
docs/decision-log.md BEFORE this script was first run. Synthetic data only.

    python checks/design_power.py h11b --session-sd 0.05     # then 0.10
    python checks/design_power.py alt  --session-sd 0.05     # then 0.10
    python checks/design_power.py decide

h11b  Power of H11b's current rule (analysis/rules.h11b, unchanged): P(verdict "supported").
      C1, C2; three decoders; two blocks per decoder per session (ABCCBA).
      Closed loop: log T = c_d + u_{s,d} + e; u ~ N(0, session_sd) per session x decoder,
        e ~ N(0, within_sd). Scenario (the design states no H11b effect; Claude's
        operationalization): a full reversal of the offline order with the extreme pair 15% apart
        in T, the H11a effect size: c = Kalman 0, Wiener log(1.15)/2, GRU log(1.15).
      Offline: per session, R²_d = OFFLINE_R2[d] + v_{s,d}, v ~ N(0, OFFLINE_SESSION_SD), from
        J-5 run 3 (checks/select_hyper.json: Wiener 0.575, Kalman 0.528, GRU 0.676; the SD of its
        per-block R², pooled over the three decoders). Held-out bins: 15 trials x 150 bins
        (the last 25% of a 60-trial, ~3-min calibration block); y_true ~ N(0, 1) per axis,
        shared by the decoders; y_pred_d = y_true + N(0, sqrt(1 - R²_d)) independent per decoder.
      Trials per block: 16 (the design) and the grid's 24-48. REPS replicates, n_boot 2000.
alt   Interaction power (rules.h11a, the current session bootstrap) under the alternative design:
      S1 = day 0 (always first), S2-S7 = three sessions on day 0 and three on day 508, random order.
      Data model, effect (slope_F = delta, slope_A = 0), bootstrap and grid exactly as
      checks/interval_eval.py.
decide  Order-day correlation of each design: Pearson r between session order (1-7) and
      x = log10(1 + day) over S1-S7, mean over N_ORDERS random orders of S2-S7 (S1 first).
      Rule: adopt the alternative iff its interaction power at within_sd 0.3, session_sd 0.05,
      24 trials per block exceeds the current design's (checks/interval_eval.json, the same cell)
      by >= 0.15 AND its mean order-day correlation is lower. Otherwise keep the current design.
Outputs: checks/design_power_<part>_<sd>.json, checks/design_power_decision.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import rules  # noqa: E402
from sim import config, guards, logio  # noqa: E402

CHECKS = config.ROOT / "checks"
WITHIN = (0.2, 0.3, 0.4, 0.5)
PER_BLOCK = (24, 32, 40, 48)
H11B_PER_BLOCK = (16,) + PER_BLOCK
REPS, N_BOOT, N_ORDERS = 1000, 2000, 20_000
CURRENT_DAYS = (0, 14, 32, 144, 303, 463, 508)
ALT_DAYS = (0, 0, 0, 0, 508, 508, 508)          # S1 first, then S2-S7 (order irrelevant without practice)
EFFECT = rules.DELTA
REVERSAL = {"Kalman": 0.0, "Wiener": np.log(1.15) / 2, "GRU": np.log(1.15)}
OFFLINE_R2 = {"Wiener": 0.575, "Kalman": 0.528, "GRU": 0.676}
J5_PER_BLOCK = {"Wiener": (0.5669, 0.6014, 0.5580), "Kalman": (0.5259, 0.5643, 0.4937), "GRU": (0.6446, 0.6778, 0.7064)}
OFFLINE_SESSION_SD = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in J5_PER_BLOCK.values()])))
HELD_TRIALS, BINS_PER_TRIAL = 15, 150


def h11b_rep(rng, within_sd, per_block, session_sd):
    off, closed = {d: [] for d in REVERSAL}, {d: [] for d in REVERSAL}
    tob = np.repeat(np.arange(HELD_TRIALS), BINS_PER_TRIAL)
    for _ in range(2):                                     # C1, C2
        y = rng.normal(0, 1, (len(tob), 2))
        for d in REVERSAL:
            r2 = float(np.clip(OFFLINE_R2[d] + OFFLINE_SESSION_SD * rng.normal(), 0.05, 0.99))
            off[d].append((y, y + rng.normal(0, np.sqrt(1 - r2), y.shape), tob))
            u = session_sd * rng.normal()
            closed[d].append([REVERSAL[d] + u + within_sd * rng.normal(size=per_block) for _ in range(2)])
    return rules.h11b(off, closed, n_boot=N_BOOT, seed=int(rng.integers(2**31)))["verdict"]


def alt_rep(rng, days, within_sd, per_block, session_sd):
    x = np.log10(1 + np.array(days, float))

    def cond(slope):
        return [[slope * xi + u + within_sd * rng.normal(size=per_block) for _ in range(2)]
                for xi, u in zip(x, session_sd * rng.normal(size=len(x)))]
    fixed, adaptive = cond(EFFECT), cond(0.0)
    return rules.h11a(list(days), fixed, adaptive, n_boot=N_BOOT, seed=int(rng.integers(2**31)))["interaction"]


def run_part(part, session_sd):
    guards.install_write_guard()
    head, dirty = logio.git_state()
    res = {"git_head": head, "git_dirty": dirty, "part": part, "session_sd": session_sd, "reps": REPS,
           "n_boot": N_BOOT, "power": {}}
    if part == "h11b":
        res.update(reversal=REVERSAL, offline_r2=OFFLINE_R2, offline_session_sd=OFFLINE_SESSION_SD)
    grid = H11B_PER_BLOCK if part == "h11b" else PER_BLOCK
    for i, w in enumerate(WITHIN):
        for j, n in enumerate(grid):
            rng = np.random.default_rng(300_000 + 1000 * int(session_sd * 100) + 10 * i + j)
            if part == "h11b":
                v = [h11b_rep(rng, w, n, session_sd) for _ in range(REPS)]
                p = v.count("supported") / REPS
            else:
                p = sum(alt_rep(rng, ALT_DAYS, w, n, session_sd) for _ in range(REPS)) / REPS
            res["power"][f"within_sd={w}|per_block={n}"] = p
            print(f"{part} session_sd {session_sd} within_sd {w} per_block {n}: {p:.3f}", flush=True)
    (CHECKS / f"design_power_{part}_{session_sd}.json").write_text(json.dumps(res, indent=1))


def order_day_corr(days, seed=0):
    rng = np.random.default_rng(seed)
    later = np.array(days[1:], float)
    order = np.arange(1, len(days) + 1, dtype=float)
    rs = []
    for _ in range(N_ORDERS):
        x = np.log10(1 + np.r_[days[0], rng.permutation(later)])
        rs.append(np.corrcoef(order, x)[0, 1])
    return {"mean": float(np.mean(rs)), "p05": float(np.percentile(rs, 5)), "p95": float(np.percentile(rs, 95))}


def decide():
    guards.install_write_guard()
    head, dirty = logio.git_state()
    cell = "within_sd=0.3|per_block=24"
    alt = json.loads((CHECKS / "design_power_alt_0.05.json").read_text())["power"][cell]
    cur = json.loads((CHECKS / "interval_eval.json").read_text())["boot_interaction_power"][
        "session_sd=0.05|within_sd=0.3|per_block=24"]
    rc, ra = order_day_corr(CURRENT_DAYS), order_day_corr(ALT_DAYS)
    adopt = (alt - cur >= 0.15) and (ra["mean"] < rc["mean"])
    res = {"git_head": head, "git_dirty": dirty, "cell": "session_sd 0.05, within_sd 0.3, 24 trials per block",
           "interaction_power_current": cur, "interaction_power_alt": alt, "gain": alt - cur,
           "order_day_corr_current": rc, "order_day_corr_alt": ra, "adopt_alternative": bool(adopt),
           "design": "alternative (S1 day 0; S2-S7 = 3 x day 0, 3 x day 508)" if adopt else "current (unchanged)"}
    (CHECKS / "design_power_decision.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["h11b", "alt", "decide"])
    ap.add_argument("--session-sd", type=float, choices=[0.05, 0.10])
    a = ap.parse_args()
    if a.part == "decide":
        return decide()
    if a.session_sd is None:
        raise SystemExit("--session-sd 0.05 or 0.10")
    run_part(a.part, a.session_sd)


if __name__ == "__main__":
    main()
