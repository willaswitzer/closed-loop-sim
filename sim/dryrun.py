"""Dry run of the whole experiment without the webcam (design §8): the same protocol code as a
real session, driven by a simulated user or by monkey M's recorded day-0 velocities, in fast
(non-real-time) mode, writing to scratch/ (never sessions/ or pilot/).

Later recording days are blind until E reports (J-0), so a dry run uses SYNTHETIC drift for
them (sim.encoding.synthetic_drift, test only) unless --real-days is given and the blind
guard allows it.

    python -m sim.dryrun --driver simulated-user --out scratch/dryrun-1
"""
import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from . import build_encoding, config, data, guards, schedule
from .encoding import synthetic_drift
from .hands import RecordedTrace, SimulatedUser
from .loop import FastClock
from .protocol import Env, run_session

# test-only drift that grows with recording day (log scale): rotation and gain noise
DRIFT = {"rotation_deg_per_log10_day": 12.0, "gain_sd_per_log10_day": 0.15,
         "silent_per_log10_day": 0.04}


def drift_model(day0_model, day, seed=0):
    if day == 0:
        return day0_model
    x = np.log10(1 + day)
    return synthetic_drift(day0_model, DRIFT["rotation_deg_per_log10_day"] * x,
                           DRIFT["gain_sd_per_log10_day"] * x, DRIFT["silent_per_log10_day"] * x, seed + day)


def make_env(out, driver, seed, real_days=False, drift=True, user_kw=None):
    day0 = build_encoding.load_for_day(0)
    cache = {}

    def encoding_for_day(day):
        if day not in cache:
            if day == 0:
                cache[day] = day0
            elif real_days:
                cache[day] = build_encoding.load_for_day(day)
            else:
                cache[day] = drift_model(day0, day) if drift else day0
        return cache[day]

    rec = data.session(0)["velocity"]
    counter = {"n": 0}

    def hand_factory(session, label):
        counter["n"] += 1
        if driver == "simulated-user":
            return SimulatedUser(seed * 1000 + counter["n"], **(user_kw or {}))
        start = (counter["n"] * 7919) % len(rec)
        return RecordedTrace(np.roll(rec, -start, axis=0))

    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    sched_dir = Path(out) / "schedule"
    schedule.write(sched_dir, seed=seed)
    env = Env(encoding_for_day, hand_factory, Path(out) / "sessions", Path(out) / "fixed_decoder.pkl",
              lambda s, c: schedule.condition_of(s, c, sched_dir), targets, P, FastClock, log=lambda m: None)
    return env, schedule.load(sched_dir)


def run(out, driver="simulated-user", seed=0, sessions=None, real_days=False, drift=True, user_kw=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    env, sched = make_env(out, driver, seed, real_days, drift, user_kw)
    recs = []
    for entry in sched["sessions"]:
        if sessions and entry["session"] not in sessions:
            continue
        recs.append(run_session(entry, sched["trials"], env))
    (out / "dryrun.json").write_text(json.dumps({"driver": driver, "seed": seed, "real_days": real_days,
                                                 "synthetic_drift": None if real_days else (DRIFT if drift else "none"),
                                                 "finished": datetime.now().isoformat(timespec="seconds")}, indent=1))
    return out, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", choices=["simulated-user", "recorded"], default="simulated-user")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", nargs="*")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--real-days", action="store_true")
    a = ap.parse_args()
    guards.install_write_guard()
    out = a.out or (config.ROOT / "scratch" / f"dryrun-{datetime.now():%Y%m%d-%H%M%S}")
    path, recs = run(out, a.driver, a.seed, a.sessions, a.real_days, not a.no_drift)
    print(f"dry run written to {path} ({len(recs)} sessions)")


if __name__ == "__main__":
    main()
