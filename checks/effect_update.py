"""Effect-size update for H11a's power check (Willa 2026-11-11), pre-registered in
docs/decision-log.md and committed BEFORE E's report. It refuses to run until E's report exists
(config.E_REPORTED_COMMIT set: the blind guard then allows day LATE_DAY). Simulated user only:
no human data, no pilot data.

Procedure (fixed now):
  1. E's kept fraction K (amended 2026-11-12, Willa): K = R2_naive(LATE_DAY) / R2_day0 (E's spec
     formula) from E's committed R2 columns at E_REPORTED_COMMIT (read-only): drift_sessions.csv
     `value` (Kalman, naive) and drift_summary.csv "day-0 test R²", variant "all units" (primary;
     "without duplicates" also reported). Checked against the report's stated Kalman day-0 R2 and
     early/late group-mean K to 2 dp (the report states no per-session K for 508); mismatch stops.
     E's Kalman is the PVA Kalman, not J's in-loop velocity Kalman, so K is reported next to
     the simulator's own offline kept fraction of the fixed decoder (step 4) as a descriptive
     cross-check. It does not set the effect.
  2. Encoding models: day 0 and LATE_DAY (sim.build_encoding, the committed manifest).
  3. Decoders (velocity Kalman, sim/decoders.py HYPER at run time): FIXED is fit on a 60-trial
     hand-control calibration block on day 0. ADAPTIVE is refit on a fresh 60-trial calibration
     block of the model it runs on (day 0: a new seed, as S8; late: LATE_DAY).
  4. Closed loop, simulated user (sim.hands.SimulatedUser, a feedback controller on the cursor):
     the four cells fixed x {day 0, late} and adaptive x {day 0, late}, 200 outward trials each,
     as 8 blocks of 25. Fixed seeds below. Each cell is one session: it runs a fresh copy of its
     decoder (online normalization, Willa 2026-11-12), and the timeout reset applies. Also recorded: the fixed decoder's offline R² on the
     last 25% of a calibration block of each model, and their ratio (the simulator's kept fraction).
  5. Effect: Delta = [m(F, late) - m(F, 0)] - [m(A, late) - m(A, 0)], m = mean log acquisition
     time over kept outward trials (analysis/outcomes; failures at the timeout). Reported with a
     block-bootstrap 95% CI (runs of 4 within each cell). The effect slope Delta / log10(1 + LATE_DAY)
     replaces the 15% assumption as slope_F - slope_A (slope_A = 0) in the power check.
  6. Power grid (information): bootstrap interaction power (analysis/rules.h11a, the session
     bootstrap) at Delta and at 0.5 x Delta, endpoint design (S1-S7 days from sim/schedule.py),
     session SD 0.05 and 0.10, within-block SD 0.2-0.5, 24-48 trials per block, 1000 replicates.
  7. INFORMATION ONLY (amended 2026-11-12, Willa): no late-day model qualified, so H11a is
     estimation only by decision; Delta and the power grid here are not used for any decision.
  LATE_DAY = config.H11A_LATE_DAY (508, or the endpoint fallback day; Willa 2026-11-11).

    python checks/effect_update.py
"""
import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import outcomes, rules  # noqa: E402
from sim import build_encoding, config, data, decoders, guards, hands, logio  # noqa: E402
from sim.loop import Block  # noqa: E402

OUT = config.ROOT / "checks" / "effect_update.json"
LATE_DAY = config.H11A_LATE_DAY
SEED_BASE = 700_000
CAL_TRIALS, BLOCK_TRIALS, N_BLOCKS = 60, 25, 8
WITHIN, PER_BLOCK, SESSION_SD = (0.2, 0.3, 0.4, 0.5), (24, 32, 40, 48), (0.05, 0.10)
REPS, N_BOOT = 1000, 2000


E_REPORT_KALMAN = {"day0_r2": 0.41, "early_mean_K": 0.78, "late_mean_K": -0.03}   # E's report 11c, H4 table (2 dp)
E_PRIMARY, E_NODUP = "all units", "without duplicates (rule 13)"


def _e_csv(name):
    text = subprocess.run(["git", "-C", str(config.MD_ROOT), "show", f"{config.E_REPORTED_COMMIT}:results/{name}"],
                          capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(text.splitlines()))


def kept_fractions(sessions, summary, variant, decoder="Kalman"):
    """E's spec formula K(d) = R2_naive(d) / R2_day0 (seed-matched; Kalman is seed [0] on both sides),
    from E's committed R2 columns only (drift_sessions.csv `value`, drift_summary.csv 'day-0 test R²')."""
    d0 = [r for r in summary if r["variant"] == variant and r["quantity"] == "day-0 test R²" and r["decoder"] == decoder]
    if len(d0) != 1:
        raise SystemExit(f"expected one day-0 R² row ({variant}, {decoder}); found {len(d0)}: ask Willa")
    r2_0 = float(d0[0]["value"])
    rows = [r for r in sessions if r["variant"] == variant and r["decoder"] == decoder and r["condition"] == "naive"]
    per = {}
    for r in rows:
        if r["session"] in per:
            raise SystemExit(f"duplicate naive row for {r['session']} ({variant}): ask Willa")
        per[r["session"]] = {"day": int(r["day"]), "group": r["group"], "r2": float(r["value"]),
                             "K": float(r["value"]) / r2_0}
    return r2_0, per


def e_kept_fraction():
    """Step 1 (amended 2026-11-12, Willa): K from E's committed R² columns, never note text, checked
    against the Kalman numbers E's report states (to its 2-dp rounding); a mismatch stops the run."""
    if config.E_REPORTED_COMMIT is None:
        raise SystemExit("E has not reported (config.E_REPORTED_COMMIT is None)")
    sessions, summary = _e_csv("drift_sessions.csv"), _e_csv("drift_summary.csv")
    out = {}
    for variant in (E_PRIMARY, E_NODUP):
        r2_0, per = kept_fractions(sessions, summary, variant)
        hit = [v for k, v in per.items() if k.replace("-", "").endswith(config.RECORDING_DAYS[LATE_DAY])]
        if len(hit) != 1:
            raise SystemExit(f"expected one {variant} Kalman naive row for day {LATE_DAY}; found {len(hit)}: ask Willa")
        means = {g: float(np.mean([v["K"] for v in per.values() if v["group"] == g])) for g in ("early", "late")}
        out[variant] = {"R2_day0": r2_0, "R2_naive_late_day": hit[0]["r2"], "K": hit[0]["K"],
                        "group_mean_K": means, "n_sessions": {g: sum(v["group"] == g for v in per.values())
                                                              for g in ("early", "late")}}
    p = out[E_PRIMARY]
    got = {"day0_r2": p["R2_day0"], "early_mean_K": p["group_mean_K"]["early"], "late_mean_K": p["group_mean_K"]["late"]}
    bad = {k: (got[k], v) for k, v in E_REPORT_KALMAN.items() if not abs(got[k] - v) <= 0.005 + 1e-12}
    if bad:
        raise SystemExit(f"K cross-check does not match E's report (computed, stated): {bad}: stop and ask Willa")
    return {"K": p["K"], "variant": E_PRIMARY, "by_variant": out,
            "report_check": {"stated": E_REPORT_KALMAN, "computed": got, "match_to_2dp": True},
            "formula": "K = R2_naive(d) / R2_day0 (E spec v3), from drift_sessions.csv value and "
                       "drift_summary.csv 'day-0 test R²'; note text not parsed"}


def calibration(enc, seed, targets, P):
    b = Block("hand", enc, seed, hands.SimulatedUser(seed), targets, P, CAL_TRIALS, seed).run()
    A = b.arrays()
    T = len(A["tick"])
    X, y = A["smoothed"].astype(np.float32), A["hand_vel"].astype(np.float32)
    dec = decoders.fit("Kalman", X, y, A["hand_pos"], np.ones(T, bool), clutched=A["clutched"].astype(bool))
    return dec, (X, y, A["hand_pos"], T)


def offline_r2(dec, cal):
    X, y, _, T = cal
    held = np.arange(T) >= int(0.75 * T)
    return decoders.r2(y[held], decoders.batch_predict(dec, X)[held])


def closed_loop(enc, dec, seed, targets, P, n_blocks=N_BLOCKS, n_trials=BLOCK_TRIALS):
    cell = []
    for k in range(n_blocks):
        s = seed + k
        b = Block("decoder", enc, s, hands.SimulatedUser(s), targets, P, n_trials, s, decoder=dec).run()
        doc = {"meta": {"task_params": P}, "trials": b.trials()}
        rows = outcomes.trial_outcomes(doc, b.arrays())
        cell.append(np.log([r["acq_time_s"] for r in rows if not r["excluded"]]))
    return cell


def effect(cells, n_boot=N_BOOT, seed=0):
    m = {k: rules.cell_mean(c) for k, c in cells.items()}
    d = (m["F_late"] - m["F_0"]) - (m["A_late"] - m["A_0"])
    rng = np.random.default_rng(seed)
    b = {k: rules.boot_cell(c, rng, (n_boot,), rules.RUN_LEN) for k, c in cells.items()}
    db = (b["F_late"] - b["F_0"]) - (b["A_late"] - b["A_0"])
    return {"cell_means": m, "delta": float(d), "ci95": rules._q(db, 2.5, 97.5),
            "effect_slope": float(d / np.log10(1 + LATE_DAY))}


def interaction_power(days, slope_f, within_sd, per_block, session_sd, seed, reps=REPS, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    x = np.log10(1 + np.array(days, float))

    def cond(slope):
        return [[slope * xi + u + within_sd * rng.normal(size=per_block) for _ in range(2)]
                for xi, u in zip(x, session_sd * rng.normal(size=len(x)))]
    hits = 0
    for _ in range(reps):
        f, a = cond(slope_f), cond(0.0)
        hits += rules.h11a(list(days), f, a, n_boot=n_boot, seed=int(rng.integers(2**31)))["interaction"]
    return hits / reps


def design_days():
    """S1-S7 days of the endpoint design in force (S1 = day 0, then sim/schedule.py's S2-S7)."""
    from sim import schedule
    return tuple([0] + sorted(schedule.ENDPOINT_DAYS))


CELL_ORDER = ("F_0", "A_0", "F_late", "A_late")


def simulate_effect(enc0, enc_late, targets, P, n_blocks=N_BLOCKS, n_trials=BLOCK_TRIALS, order=CELL_ORDER):
    """The four cells, run in `order` (each cell's seeds are its own, so the order must not
    matter: tests/test_effect_update.py checks it). Returns cells in CELL_ORDER."""
    fixed, cal_f = calibration(enc0, SEED_BASE + 1, targets, P)
    ad0, _ = calibration(enc0, SEED_BASE + 2, targets, P)
    adl, _ = calibration(enc_late, SEED_BASE + 3, targets, P)
    _, cal_late_for_fixed = calibration(enc_late, SEED_BASE + 4, targets, P)
    spec = {"F_0": (enc0, fixed, SEED_BASE + 100), "A_0": (enc0, ad0, SEED_BASE + 200),
            "F_late": (enc_late, fixed, SEED_BASE + 300), "A_late": (enc_late, adl, SEED_BASE + 400)}
    if sorted(order) != sorted(CELL_ORDER):
        raise ValueError(order)
    # each cell is one 'session': a fresh copy of its decoder (online-normalization state; Willa 2026-11-12)
    run = {k: closed_loop(spec[k][0], copy.deepcopy(spec[k][1]), spec[k][2], targets, P, n_blocks, n_trials)
           for k in order}
    cells = {k: run[k] for k in CELL_ORDER}
    r0, rl = offline_r2(fixed, cal_f), offline_r2(fixed, cal_late_for_fixed)
    return cells, {"fixed_offline_r2_day0": r0, "fixed_offline_r2_late": rl, "simulator_kept_fraction": rl / r0,
                   "fixed_decoder": fixed}


def main():
    argparse.ArgumentParser().parse_args()
    guards.install_write_guard()
    guards.check_day(LATE_DAY)                                  # refuses until E has reported (J-0)
    head, dirty = logio.git_state()
    k = e_kept_fraction()
    enc0, encl = build_encoding.load_for_day(0), build_encoding.load_for_day(LATE_DAY)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    cells, offl = simulate_effect(enc0, encl, targets, P)
    offl["fixed_decoder_fingerprint"] = offl.pop("fixed_decoder").fingerprint()
    eff = effect(cells)
    days = design_days()
    res = {"status": "INFORMATION ONLY: not used for any decision (H11a is estimation only; Willa 2026-11-12)",
           "late_day": LATE_DAY, "git_head": head, "git_dirty": dirty, "E_REPORTED_COMMIT": config.E_REPORTED_COMMIT,
           "E_K_kalman_pva_late_day": k, "simulator": offl, "effect": eff, "design_days": days, "power": {}}
    for h, scale in enumerate((1.0, 0.5)):
        for i, ssd in enumerate(SESSION_SD):
            for j, w in enumerate(WITHIN):
                for kk, n in enumerate(PER_BLOCK):
                    res["power"][f"effect={scale}xDelta|session_sd={ssd}|within_sd={w}|per_block={n}"] = \
                        interaction_power(days, scale * eff["effect_slope"], w, n, ssd,
                                          800_000 + 1000 * h + 100 * i + 10 * j + kk)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k2: res[k2] for k2 in ("effect", "simulator")}, indent=1, default=str))


if __name__ == "__main__":
    main()
