"""Real sessions, the pilot and the camera check (webcam + display).

    python -m sim.runner camera-check            # tracking fps, inference time, latency; no task
    python -m sim.runner pilot [--gain G --radius R --min-cutoff C --beta B]
    python -m sim.runner session                 # the next scheduled session

Session preflight (refuses to start otherwise):
  - the spec is frozen (config.FREEZE_COMMIT) and HEAD descends from it; the tree is clean;
  - schedule/schedule.json is committed and the sealed key matches its hash;
  - the session is the next one in the schedule;
  - calendar rule (Willa 11-11): at most 2 sessions per calendar day, >= 2 h from the end of
    the previous session to the start of this one;
  - the recording day is allowed by the blind guard and its encoding model is in the manifest;
  - quiet machine (Willa 11-11; sim/quiet.py): load average < 1 and no other heavy Python
    process, recorded in session.json;
  - latency self-test: 500 real-time ticks with the camera running; p99.9 compute <= 20 ms and
    no tick late by more than 20 ms.
The pilot writes to pilot/ (the analysis refuses to read it), uses day 0 only, prints only
usability numbers (fps, latency, tracking loss, speed-clip ticks), never an outcome.
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import build_encoding, config, data, guards, logio, schedule
from .hands import CameraHand
from .loop import Block, RealClock
from .protocol import Env, run_session

SESSIONS = config.ROOT / "sessions"
PILOT = config.ROOT / "pilot"
MIN_GAP = timedelta(hours=2)
MAX_PER_DAY = 2


# ---------------------------------------------------------------- preflight
def _git(*args):
    return subprocess.run(["git", "-C", str(config.ROOT), *args], capture_output=True, text=True)


def check_git():
    if config.FREEZE_COMMIT is None:
        raise SystemExit("spec not frozen (config.FREEZE_COMMIT is None): real sessions are refused")
    head, dirty = logio.git_state()
    if dirty:
        raise SystemExit(f"working tree is dirty; commit before the session:\n  " + "\n  ".join(dirty))
    if _git("merge-base", "--is-ancestor", config.FREEZE_COMMIT, head).returncode != 0:
        raise SystemExit(f"HEAD {head[:10]} does not descend from the freeze commit {config.FREEZE_COMMIT[:10]}")
    if _git("ls-files", "--error-unmatch", "schedule/schedule.json").returncode != 0:
        raise SystemExit("schedule/schedule.json is not committed")
    return head


def completed_sessions(root=SESSIONS):
    out = []
    for p in sorted(Path(root).glob("*/session.json")):
        rec = json.loads(p.read_text())
        if "end" in rec:
            out.append(rec)
    return out


def check_calendar(done, now=None):
    """Willa 11-11: <= 2 sessions per calendar day, >= 2 h between them."""
    now = now or datetime.now()
    if done:
        last_end = max(datetime.fromisoformat(r["end"]) for r in done)
        if now - last_end < MIN_GAP:
            raise SystemExit(f"only {now - last_end} since the last session ended; the minimum gap is 2 h")
    today = sum(datetime.fromisoformat(r["start"]).date() == now.date() for r in done)
    if today >= MAX_PER_DAY:
        raise SystemExit(f"{today} sessions already started today; at most {MAX_PER_DAY} per calendar day")


def next_entry(sched, done):
    names = {r["session"] for r in done}
    for e in sched["sessions"]:
        if e["session"] not in names:
            return e
    raise SystemExit("all scheduled sessions are done")


def latency_selftest(enc, hand, targets, P, n_ticks=500):
    from .decoders import fit
    rng = np.random.default_rng(0)
    T = 3000
    X = np.abs(rng.normal(0.2, 0.1, (T, len(enc.b)))).astype(np.float32)
    y = rng.normal(0, 5, (T, 2)).astype(np.float32)
    dec = fit("GRU", X, y, np.cumsum(y, 0) * config.BIN, np.r_[np.ones(2400, bool), np.zeros(600, bool)],
              np.r_[np.zeros(2400, bool), np.ones(600, bool)], hyper={"hidden": 128, "seed": 1, "max_epochs": 1})
    b = Block("decoder", enc, 0, hand, targets, dict(P, timeout_s=1e9), 1, 0, decoder=dec, clock=RealClock(),
              max_ticks=n_ticks).run()
    c = np.array(b.rows["compute_ms"])
    late = 1e3 * np.array(b.rows["late_s"])
    res = {"compute_ms_p999": float(np.percentile(c, 99.9)), "compute_ms_max": float(c.max()),
           "late_ms_max": float(late.max()), "cam_age_ms_median": float(1e3 * np.median(b.rows["cam_age_s"]))}
    res["pass"] = res["compute_ms_p999"] <= config.LATENCY_GATE_MS and res["late_ms_max"] <= config.LATENCY_GATE_MS
    return res


# ---------------------------------------------------------------- shared real-time setup
def setup_camera(renderer, tracker):
    hand = CameraHand(tracker)
    while True:
        if renderer.message("Hold your hand at a comfortable centre position\nand press SPACE") == "quit":
            raise SystemExit("aborted at setup")
        seq, t, xy, ok, fist = tracker.latest()
        if ok:
            hand.set_origin(xy)
            return hand
        renderer.message("No hand detected - check lighting and framing", wait_key=False)
        time.sleep(1.5)


def rest(renderer):
    def _rest(seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            renderer.message(f"Rest: {int(t_end - time.time()) + 1} s", wait_key=False)
            time.sleep(0.2)
        renderer.message("Press SPACE to start the next block")
    return _rest


# ---------------------------------------------------------------- commands
def cmd_camera_check(a):
    from .display import Renderer
    from .tracking import Tracker
    tracker = Tracker("camera", a.camera).start()
    r = Renderer(config.TASK["workspace_half_cm"], fullscreen=False)
    try:
        hand = setup_camera(r, tracker)
        t_end = time.time() + a.seconds
        lost, n = 0, 0
        while time.time() < t_end:
            pos, v, ok, age, fist = hand.sample(n, None)
            lost += not ok
            n += 1
            st = tracker.stats()
            r.status = (f"fps {st['fps']:.0f}  inference {st['inference_ms']:.1f} ms  age {1e3 * age:.0f} ms"
                        f"  {'CLUTCH' if fist else ''}")
            if r.draw(pos, ((0, 0), 1.0)) == "quit":
                break
            time.sleep(config.BIN)
        print(json.dumps({**tracker.stats(), "tracking_lost_frac": lost / max(n, 1)}, indent=1))
    finally:
        tracker.stop()
        r.close()


def cmd_pilot(a):
    from .display import Renderer
    from .tracking import Tracker
    from .decoders import fit
    guards.check_day(0)
    tr = dict(config.TRACKING)
    P = dict(config.TASK)
    if a.gain is not None:
        tr["gain_cm_per_unit"] = a.gain
    if a.radius is not None:
        P["target_radius_cm"] = P["center_radius_cm"] = a.radius
    if a.min_cutoff is not None:
        tr["one_euro_min_cutoff"] = a.min_cutoff
    if a.beta is not None:
        tr["one_euro_beta"] = a.beta
    enc = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P["target_distance_cm"] = dist
    out = PILOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    tracker = Tracker("camera", a.camera).start()
    r = Renderer(P["workspace_half_cm"], fullscreen=not a.window)
    try:
        hand = setup_camera(r, tracker)
        hand.p = tr
        lat = latency_selftest(enc, hand, targets, P)
        usability = {"latency_selftest": lat, "tracking": tr, "task": P, "blocks": {}}
        seq = [("practice", "hand", 16), ("calibration", "hand", 60)]
        cal = None
        for label, mode, n in seq:
            if r.message(f"Pilot: {label} ({n} trials)\nPress SPACE") == "quit":
                return
            b = Block(mode, enc, 1, hand, targets, P, n, 1, clock=RealClock(), renderer=r,
                      meta={"pilot": True, "label": label}).run()
            logio.save_block(b, out, label, {"pilot_params": {"tracking": tr}})
            usability["blocks"][label] = _usability(b, enc)
            cal = b if label == "calibration" else cal
        A = cal.arrays()
        dec = fit("Kalman", A["smoothed"], A["hand_vel"].astype(np.float32), A["hand_pos"], np.ones(len(A["tick"]), bool))
        if r.message("Pilot: one closed-loop block (24 trials)\nPress SPACE") != "quit":
            b = Block("decoder", enc, 2, hand, targets, P, 24, 2, decoder=dec, clock=RealClock(), renderer=r,
                      meta={"pilot": True, "label": "closed_loop"}).run()
            logio.save_block(b, out, "closed_loop", {"pilot_params": {"tracking": tr}})
            usability["blocks"]["closed_loop"] = _usability(b, enc)
        (out / "usability.json").write_text(json.dumps(usability, indent=1))
        print(json.dumps(usability, indent=1))
    finally:
        tracker.stop()
        r.close()


def _usability(b, enc):
    """Usability numbers only (no outcome): duration, tracking loss, latency, speed clipping."""
    A = b.arrays()
    sp = np.hypot(*A["hand_vel"].T) if len(A["tick"]) else np.zeros(0)
    return {"minutes": len(A["tick"]) * config.BIN / 60, "tracking_lost_frac": float(1 - A["tracked"].mean()),
            "clutched_frac": float(A["clutched"].mean()),
            "compute_ms_p999": float(np.percentile(A["compute_ms"], 99.9)),
            "late_ms_max": float(1e3 * A["late_s"].max()),
            "render_ms_p99": float(np.percentile(A["render_ms"], 99)),
            "cam_age_ms_median": float(1e3 * np.median(A["cam_age_s"])),
            "speed_clipped_frac": float((sp > enc.speed_clip).mean())}


def cmd_session(a):
    from .display import Renderer
    from .tracking import Tracker
    check_git()
    sched = schedule.load()
    done = completed_sessions()
    check_calendar(done)
    entry = next_entry(sched, done)
    if a.expect and a.expect != entry["session"]:
        raise SystemExit(f"the next session is {entry['session']}, not {a.expect}")
    guards.check_day(entry["day"])
    from . import quiet
    q = quiet.check()
    if not q["quiet"]:
        raise SystemExit(f"machine not quiet; close other heavy processes first: {q}")
    enc_cache = {}
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    tracker = Tracker("camera", a.camera).start()
    r = Renderer(P["workspace_half_cm"])
    try:
        hand = setup_camera(r, tracker)
        lat = latency_selftest(build_encoding.load_for_day(entry["day"]), hand, targets, P)
        if not lat["pass"]:
            raise SystemExit(f"latency self-test failed: {lat}")

        def enc_for(day):
            if day not in enc_cache:
                enc_cache[day] = build_encoding.load_for_day(day)
            return enc_cache[day]

        def resolve(session, code):
            return schedule.condition_of(session, code)

        env = Env(enc_for, lambda s, l: hand, SESSIONS, SESSIONS / "fixed_decoder.pkl", resolve, targets, P,
                  RealClock, renderer=r, rest=rest(r))
        if r.message(f"Session {entry['session']}\nPress SPACE to begin") == "quit":
            return
        rec = run_session(entry, sched["trials"], env)
        rec["latency_selftest"] = lat
        rec["quiet_check"] = q
        (SESSIONS / entry["session"] / "session.json").write_text(json.dumps(rec, indent=1))
        print(f"session {entry['session']} done; commit sessions/{entry['session']} now")
    finally:
        tracker.stop()
        r.close()


def main():
    guards.install_write_guard()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("camera-check")
    c.add_argument("--seconds", type=float, default=30)
    c.add_argument("--camera", type=int, default=0)
    p = sub.add_parser("pilot")
    for k in ("gain", "radius", "min-cutoff", "beta"):
        p.add_argument(f"--{k}", type=float)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--window", action="store_true")
    s = sub.add_parser("session")
    s.add_argument("--expect", help="refuse unless this is the next scheduled session")
    s.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    {"camera-check": cmd_camera_check, "pilot": cmd_pilot, "session": cmd_session}[a.cmd](a)


if __name__ == "__main__":
    main()
