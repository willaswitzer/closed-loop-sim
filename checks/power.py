"""J-16 power check (design §5.4), in dry-run mode only: day-0 encoding model, the simulated
user, and SYNTHETIC drift for the later recording days (the real days are blind until E
reports, J-0). No real session or later-day recording is involved.

H11a: repeat sessions S1-S8 under drift scales (x the test-only DRIFT of sim/dryrun.py; 0 =
no drift, the false-positive case) and trials per block (24 = the design; 36 = the most that
fits a 30-min session), and record how often each H11a verdict comes out (n_boot 2000 per
rep). H11b: repeat C1-C2 and record the verdicts. Indicative only: the simulated user is not
me, and the synthetic drift is invented.
Output: checks/power.json.

    python checks/power.py [--reps 20] [--workers 6]

STABILITY MODE (Willa 2026-11-11; pre-registered in docs/decision-log.md before any pilot):
the power of H11a's "adaptive stable" arm at the pilot's blinded variance estimate (the pooled
within-block SD of log acquisition time over the pilot's four coded blocks, sim/pilot.py).
Model: S1-S7 at recording days 0-508, two blocks per condition per session, log T i.i.d.
normal with that SD and a true slope of 0, analysed by analysis/rules.h11a (runs of 4,
sessions resampled; n_boot 2000) over 500 replicates. Power = P(adaptive 90% CI within ±δ).
Remedy if power < 0.80 at 24 trials per block: the smallest per-block count (multiples of 8,
same 4-block structure) reaching 0.80, capped at the largest count whose estimated H11a
session (practice through the last block, from the pilot's timings) fits SESSION_LIMIT_MIN;
if the cap is not enough, the stability arm is reported descriptively. δ is fixed.
Descriptive only: the same power with a between-session SD of 0.05 and 0.10 (day-to-day
variation in me, which the within-block SD does not contain).
Output: checks/power_stability.json.

    python checks/power.py --stability pilot/P2/main-*/usability.json [more pilot main stages]
"""
import argparse
import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import rules  # noqa: E402
from sim import config, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "power.json"
SCALES = (0.0, 0.5, 1.0, 2.0)
PER_BLOCK = (24, 36)
N_BOOT = 2000


def h11a_rep(args):
    scale, per_block, rep = args
    guards.install_write_guard()
    from analysis import report
    from sim import dryrun
    from sim.protocol import run_session
    dryrun.DRIFT = {k: v * scale for k, v in dryrun.DRIFT.items()}
    tmp = Path(tempfile.mkdtemp(dir=config.ROOT / "scratch"))
    try:
        seed = 10_000 + 100 * rep + per_block
        env, sched = dryrun.make_env(tmp / "run", "simulated-user", seed, drift=scale > 0)
        trials = dict(sched["trials"], h11a_block=per_block)
        for e in sched["sessions"]:
            if e["kind"] == "h11a":
                run_session(e, trials, env)
        r = report.unblinded(tmp / "run" / "sessions", tmp / "run" / "schedule", n_boot=N_BOOT)["H11a"]
        return {"scale": scale, "per_block": per_block, "rep": rep, "verdict": r["verdict"],
                "slope_fixed": r["slope_fixed"], "slope_adaptive": r["slope_adaptive"],
                "ci95_fixed": r["ci95_fixed"], "ci90_adaptive": r["ci90_adaptive"],
                "fixed_rises": r["fixed_rises"], "adaptive_stable": r["adaptive_stable"], "interaction": r["interaction"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def h11b_rep(rep):
    guards.install_write_guard()
    from analysis import report
    from sim import dryrun
    from sim.protocol import run_session
    tmp = Path(tempfile.mkdtemp(dir=config.ROOT / "scratch"))
    try:
        env, sched = dryrun.make_env(tmp / "run", "simulated-user", 20_000 + rep)
        for e in sched["sessions"]:
            if e["kind"] == "h11b":
                run_session(e, sched["trials"], env)
        r = report.unblinded(tmp / "run" / "sessions", tmp / "run" / "schedule", n_boot=N_BOOT)["H11b"]
        return {"rep": rep, "verdict": r["verdict"], "offline_r2": r["offline_r2"], "closed_score": r["closed_score"],
                "spearman": r["spearman"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


STABILITY = {"target_power": 0.80, "reps": 500, "n_boot": 2000, "base_per_block": 24, "multiple": 8,
             "session_limit_min": 30.0, "descriptive_session_sd": (0.05, 0.10)}
DAYS = (0, 14, 32, 144, 303, 463, 508)


def stability_power(sd, per_block, reps=STABILITY["reps"], n_boot=STABILITY["n_boot"], seed=0, session_sd=0.0):
    """P(adaptive_stable) when the true adaptive slope is 0."""
    rng = np.random.default_rng(seed)

    def cells():
        out = []
        for _ in DAYS:
            s = session_sd * rng.normal()
            out.append([s + sd * rng.normal(size=per_block) for _ in range(2)])
        return out
    hits = 0
    for _ in range(reps):
        fixed, adaptive = cells(), cells()
        hits += rules.h11a(list(DAYS), fixed, adaptive, n_boot=n_boot, seed=int(rng.integers(2**31)))["adaptive_stable"]
    return hits / reps


def pool_pilot(usabilities):
    """Pooled blinded SD (dof-weighted) and the session timings from pilot main stages."""
    sds = [u["closed_loop_pooled"]["blinded_log_t_sd"] for u in usabilities]
    dof = sum(x["dof"] for x in sds)
    sd = float(np.sqrt(sum(x["sd"] ** 2 * x["dof"] for x in sds) / dof))
    spt = float(np.mean([u["closed_loop_pooled"]["seconds_per_trial"] for u in usabilities]))
    fixed_min = float(np.mean([u["practice_minutes"] + u["calibration"]["minutes"]
                               + u["fit_seconds"]["adaptive_Kalman"] / 60
                               + sum(u["closed_loop_pooled"]["rest_seconds"]) / 60 for u in usabilities]))
    return {"sd": sd, "dof": dof, "seconds_per_trial": spt, "fixed_minutes": fixed_min, "n_pilot_sessions": len(usabilities)}


def cap_per_block(seconds_per_trial, fixed_minutes, limit=STABILITY["session_limit_min"], multiple=STABILITY["multiple"],
                  n_blocks=4):
    n = int((limit - fixed_minutes) * 60 / (n_blocks * seconds_per_trial)) // multiple * multiple
    return max(n, 0)


def required_per_block(sd, cap, power_fn=stability_power, base=STABILITY["base_per_block"],
                       multiple=STABILITY["multiple"], target=STABILITY["target_power"]):
    table = {}
    n = base
    while True:
        table[n] = power_fn(sd, n)
        if table[n] >= target:
            return {"per_block": n, "per_condition": 2 * n, "remedy": "none" if n == base else "raise trials",
                    "power": table}
        if n + multiple > cap:
            return {"per_block": max(n, base), "per_condition": 2 * max(n, base), "power": table,
                    "remedy": "stability arm descriptive"}
        n += multiple


def stability_main(paths):
    us = []
    for p in paths:
        u = json.loads(Path(p).read_text())
        tune = sorted(Path(p).parent.parent.glob("tune-*/usability.json"))[-1]
        u["practice_minutes"] = json.loads(tune.read_text())["block"]["minutes"]
        us.append(u)
    pp = pool_pilot(us)
    cap = cap_per_block(pp["seconds_per_trial"], pp["fixed_minutes"])
    req = required_per_block(pp["sd"], cap)
    req["descriptive_with_session_sd"] = {s: stability_power(pp["sd"], req["per_block"], session_sd=s)
                                          for s in STABILITY["descriptive_session_sd"]}
    head, dirty = logio.git_state()
    res = {"git_head": head, "git_dirty": dirty, "rule": STABILITY, "delta": rules.DELTA, "pilot": pp,
           "pilot_files": [str(p) for p in paths], "cap_per_block": cap, **req}
    (config.ROOT / "checks" / "power_stability.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def summarize(rows, keys):
    out = {}
    for row in rows:
        k = "|".join(f"{kk}={row[kk]}" for kk in keys)
        out.setdefault(k, []).append(row)
    summ = {}
    for k, rs in out.items():
        v = [r["verdict"] for r in rs]
        summ[k] = {"n": len(rs), **{f"P({x})": v.count(x) / len(rs) for x in ("supported", "not supported", "inconclusive")}}
        if "slope_fixed" in rs[0]:
            for part in ("fixed_rises", "adaptive_stable", "interaction"):
                summ[k][f"P({part})"] = float(np.mean([r[part] for r in rs]))
            summ[k]["mean_slope_fixed"] = float(np.mean([r["slope_fixed"] for r in rs]))
            summ[k]["mean_slope_adaptive"] = float(np.mean([r["slope_adaptive"] for r in rs]))
            summ[k]["mean_ci90_adaptive_width"] = float(np.mean([np.diff(r["ci90_adaptive"])[0] for r in rs]))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--h11b-reps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stability", nargs="+", metavar="USABILITY_JSON")
    a = ap.parse_args()
    guards.install_write_guard()
    if a.stability:
        return stability_main(a.stability)
    head, dirty = logio.git_state()
    jobs = [(s, n, r) for s in SCALES for n in PER_BLOCK for r in range(a.reps)]
    with Pool(a.workers) as pool:
        h11a = []
        for i, row in enumerate(pool.imap_unordered(h11a_rep, jobs)):
            h11a.append(row)
            print(f"H11a {i + 1}/{len(jobs)} scale {row['scale']} per_block {row['per_block']}: {row['verdict']}", flush=True)
        h11b = list(pool.imap_unordered(h11b_rep, range(a.h11b_reps)))
    from sim import dryrun
    res = {"git_head": head, "git_dirty": dirty, "n_boot": N_BOOT, "drift_unit": dryrun.DRIFT,
           "delta": __import__("analysis.rules", fromlist=["DELTA"]).DELTA,
           "H11a": summarize(h11a, ["scale", "per_block"]), "H11b": summarize(h11b, []),
           "H11a_rows": h11a, "H11b_rows": h11b}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({"H11a": res["H11a"], "H11b": res["H11b"]}, indent=1))


if __name__ == "__main__":
    main()
