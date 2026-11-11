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
    a = ap.parse_args()
    guards.install_write_guard()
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
