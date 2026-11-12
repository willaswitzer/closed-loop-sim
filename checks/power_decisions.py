"""Pre-freeze power decisions (Willa 2026-11-11, pre-registered in docs/decision-log.md):
which of H11a and H11b are confirmatory, and their trial counts per block.

Inputs: the pilot's main-stage usability.json files (blinded pooled within-block SD, seconds per
closed-loop trial, timings; checks/power.py pool_pilot) and checks/effect_update.json (Delta,
after E reports).
  H11a: confirmatory iff bootstrap interaction power >= 0.80 at 0.5 x Delta (the effect guard:
        humans compensate for a fixed decoder) at the pilot SD, session SD 0.05, endpoint
        design, for some count (multiples of 8 from 24) within the 30-min H11a cap; the smallest
        such count is used. Otherwise estimation only, at 24. Power at Delta reported (information).
        Pending (mode None) until checks/effect_update.json exists.
  H11b: the smallest count (multiples of 8 from 16) within the C session's 30-min cap with
        power >= 0.80 (registered reversal effect, session SD 0.05, pilot SD). Otherwise
        estimation only, at 16.
  C-session cap: practice block + calibration + the three decoders' fit times + 5 rests (the
  pilot's mean rest) + 6 blocks x trials x seconds per trial <= 30 min.
Output: checks/power_decisions.json (used by the schedule's trial counts and by the analysis).

    python checks/power_decisions.py --pilot pilot/P2/main-*/usability.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import config, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "power_decisions.json"
TARGET, SESSION_SD, LIMIT_MIN, MULT = 0.80, 0.05, 30.0, 8
REPS = 1000


def _load(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "checks" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def c_session_cap(seconds_per_trial, fixed_minutes, limit=LIMIT_MIN, n_blocks=6, mult=MULT):
    n = int((limit - fixed_minutes) * 60 / (n_blocks * seconds_per_trial)) // mult * mult
    return max(n, 0)


def smallest(power_fn, start, cap, mult=MULT, target=TARGET):
    """(count, table): the smallest count in start, start+8, ... <= cap with power >= target;
    count None when none reaches it."""
    table, n = {}, start
    while n <= cap:
        table[n] = power_fn(n)
        if table[n] >= target:
            return n, table
        n += mult
    return None, table


def h11a_decision(sd, cap, effect_slope, power_fn):
    n, table = smallest(lambda k: power_fn(0.5 * effect_slope, sd, k), 24, cap)
    info = {k: power_fn(effect_slope, sd, k) for k in table}
    return {"mode": "confirmatory" if n else "estimation", "per_block": n or 24, "cap_per_block": cap,
            "power_at_half_delta": table, "information_power_at_delta": info,
            "effect_slope": effect_slope, "pilot_sd": sd, "session_sd": SESSION_SD}


def h11b_decision(sd, cap, power_fn):
    n, table = smallest(lambda k: power_fn(sd, k), 16, cap)
    return {"mode": "confirmatory" if n else "estimation", "per_block": n or 16, "cap_per_block": cap,
            "power": table, "pilot_sd": sd, "session_sd": SESSION_SD}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", nargs="+", required=True)
    a = ap.parse_args()
    guards.install_write_guard()
    pw, dp, eu = _load("power"), _load("design_power"), _load("effect_update")
    us = []
    for p in a.pilot:
        u = json.loads(Path(p).read_text())
        tune = sorted(Path(p).parent.parent.glob("tune-*/usability.json"))[-1]
        u["practice_minutes"] = json.loads(tune.read_text())["block"]["minutes"]
        us.append(u)
    pp = pw.pool_pilot(us)
    sd, spt = pp["sd"], pp["seconds_per_trial"]
    fixed_c = float(np.mean([u["practice_minutes"] + u["calibration"]["minutes"]
                             + sum(v for k, v in u["fit_seconds"].items() if k.startswith("h11b_")) / 60
                             + 5 * np.mean(u["closed_loop_pooled"]["rest_seconds"]) / 60 for u in us]))
    head, dirty = logio.git_state()
    res = {"git_head": head, "git_dirty": dirty, "pilot": pp, "pilot_files": a.pilot, "reps": REPS}
    rng_seed = iter(range(1_000_000, 1_000_100))

    def h11b_power(sd_, n):
        rng = np.random.default_rng(next(rng_seed))
        return [dp.h11b_rep(rng, sd_, n, SESSION_SD) for _ in range(REPS)].count("supported") / REPS
    res["H11b"] = h11b_decision(sd, c_session_cap(spt, fixed_c), h11b_power)
    res["H11b"]["c_session_fixed_minutes"] = fixed_c
    eff_file = config.ROOT / "checks" / "effect_update.json"
    if eff_file.exists():
        eff = json.loads(eff_file.read_text())["effect"]["effect_slope"]
        days = eu.design_days()
        res["H11a"] = h11a_decision(sd, pw.cap_per_block(spt, pp["fixed_minutes"]), eff,
                                    lambda e, s, n: eu.interaction_power(days, e, s, n, SESSION_SD, next(rng_seed),
                                                                         reps=REPS))
    else:
        res["H11a"] = {"mode": None, "pending": "checks/effect_update.json (after E reports)"}
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
