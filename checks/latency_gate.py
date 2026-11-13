"""Known-answer 5: the latency gate, measured in real time with the tracker running.

For each in-loop decoder (Wiener, Kalman, GRU at the J-5 settings), fit on one dry-run
calibration block, then run 30,000 real-time ticks (10 min) of closed-loop control by the
simulated user while the tracker process runs the real MediaPipe landmarker on noise frames
(source="blank", the CPU load of tracking without a camera). Each tick also reads the
tracker's shared memory and draws the frame (pygame, dummy video driver: the CPU cost of
drawing without a window).

Gated, per decoder: compute time per tick (hand sample -> task update) p99.9 <= 20 ms, and
no missed tick (no tick starting more than 20 ms late). Reported, not gated: render time,
tracker inference time and frame rate.
Runs only on a quiet machine (sim/quiet.py; rule amended 2026-11-12, pre-registered before any
gate result: over 10 s, no process outside the own tree > 20% CPU, no python/docker process
outside it, system idle >= 70% excluding it; load averages recorded only), checked before the
run and again after it; both checks are recorded, and a run whose machine was not quiet at
either check does not count. Scheduled right
before the pilot.
Environment (pre-registered 2026-11-12, decision log 175ae62; criterion unchanged): before the
run, quit the Claude desktop app and turn on Do Not Disturb/Focus (it auto-updated and relaunched
itself frontmost during run 3). The gate declares an App Nap activity and runs under
`caffeinate -dimsu` (sim/environment.py), warns if the Claude desktop app is running, and starts
an external 1 s sampler (tools/sampler.sh: frontmost app, top processes by CPU) as its own
child; each decoder block's wall-clock start is recorded so stalls can be matched to it.
Output: checks/latency_gate.json, checks/latency_gate_sampler.log.

    python checks/latency_gate.py [--ticks 30000]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import build_encoding, config, data, decoders, guards, hands, logio  # noqa: E402
from sim.display import Renderer  # noqa: E402
from sim.loop import Block, RealClock, stall_table  # noqa: E402
from sim.tracking import Tracker  # noqa: E402

OUT = config.ROOT / "checks" / "latency_gate.json"
SAMPLER_OUT = config.ROOT / "checks" / "latency_gate_sampler.log"


class PollingUser(hands.SimulatedUser):
    """The simulated user, plus the per-tick read of the tracker's shared memory."""

    def __init__(self, tracker, *a, **k):
        super().__init__(*a, **k)
        self.tracker = tracker

    def sample(self, tick, view):
        self.tracker.latest()
        return super().sample(tick, view)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=30_000)
    a = ap.parse_args()
    guards.install_write_guard()
    from sim import quiet
    from sim import environment
    env_rec = environment.prepare("Experiment J latency gate")      # decision log 175ae62
    pre = quiet.check()
    if not pre["quiet"]:
        raise SystemExit(f"machine not quiet, latency gate not run: {pre}")
    head, dirty = logio.git_state()
    m = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    cal = Block("hand", m, 700_001, hands.SimulatedUser(700_002), targets, P, 60, 700_003).run().arrays()
    T = len(cal["tick"])
    fit = np.arange(T) < int(0.6 * T)
    val = (np.arange(T) >= int(0.6 * T)) & (np.arange(T) < int(0.75 * T))
    tracker = Tracker(source="blank").start()
    renderer = Renderer(P["workspace_half_cm"], fullscreen=False)
    # started last, right before the try, so the finally below always stops it (decision log 175ae62)
    sampler = subprocess.Popen([str(config.ROOT / "tools" / "sampler.sh"), str(SAMPLER_OUT)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = {"git_head": head, "git_dirty": dirty, "ticks": a.ticks, "hyper": decoders.HYPER,
           "encoding_fingerprint": m.fingerprint(), "quiet_before": pre, "environment": env_rec,
           "sampler": {"file": SAMPLER_OUT.name, "pid": sampler.pid, "interval_s": 1.0}, "decoders": {}}
    try:
        time.sleep(3)
        for kind in ("Wiener", "Kalman", "GRU"):
            d = decoders.fit(kind, cal["smoothed"], cal["hand_vel"].astype(np.float32), cal["hand_pos"], fit,
                             val if kind == "GRU" else None, clutched=cal["clutched"].astype(bool))
            b = Block("decoder", m, 700_010, PollingUser(tracker, 700_011), targets, dict(P, timeout_s=10.0),
                      10_000, 700_012, decoder=d, clock=RealClock(), renderer=renderer, max_ticks=a.ticks)
            wall0 = time.time()                     # matched to the sampler: stall wall time = wall0 + t_since_start_s
            b.run()
            if b.meta.get("aborted"):              # tracker death or quit: no gate result, not a decoder failure
                raise SystemExit(f"latency gate INVALID (not run to the end, no result written): {b.meta['aborted']}")
            c = np.array(b.rows["compute_ms"])
            late = 1e3 * np.array(b.rows["late_s"])
            r = np.array(b.rows["render_ms"])
            st = tracker.stats()
            res["decoders"][kind] = {
                "n_ticks": len(c), "compute_ms_p50": float(np.median(c)), "compute_ms_p999": float(np.percentile(c, 99.9)),
                "compute_ms_max": float(c.max()), "late_ms_max": float(late.max()),
                "missed_ticks": int((late > config.LATENCY_GATE_MS).sum()),
                "render_ms_p99": float(np.percentile(r, 99)), "tracker_fps": st["fps"],
                "tracker_inference_ms_last": st["inference_ms"]}
            g = res["decoders"][kind]
            g["pass"] = g["compute_ms_p999"] <= config.LATENCY_GATE_MS and g["missed_ticks"] == 0
            g["stalls"] = stall_table(b.arrays())               # recording only (Willa 2026-11-12)
            g["block_wall_start_epoch"] = wall0
            for st_ in g["stalls"]:
                st_["this"]["wall_epoch"] = wall0 + st_["this"]["t_since_start_s"]
            g["gc_total"] = {"collections": int(b.arrays()["gc_n"].sum()),
                             "ms_max_per_tick": float(b.arrays()["gc_ms"].max())}
            print(kind, g, flush=True)
    finally:
        tracker.stop()
        renderer.close()
        sampler.terminate()                          # our own child, stopped by its handle
        sampler.wait(timeout=5)
    res["quiet_after"] = quiet.check()
    res["machine_quiet"] = pre["quiet"] and res["quiet_after"]["quiet"]
    res["all_pass"] = res["machine_quiet"] and all(v["pass"] for v in res["decoders"].values())
    OUT.write_text(json.dumps(res, indent=1))
    print("ALL PASS" if res["all_pass"] else "GATE FAILED")


if __name__ == "__main__":
    main()
