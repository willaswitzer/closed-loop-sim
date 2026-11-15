"""Real sessions, the pilot and the camera check (webcam + display).

    python -m sim.runner camera-check            # tracking fps, inference time, latency; no task
    python -m sim.runner pilot --session P1 --stage tune|main [...]   # sim/pilot.py
    python -m sim.runner session                 # the next scheduled session
    python -m sim.runner abort --session S3 --reason "..."   # a leftover attempt (§5.5)
    python -m sim.runner abort-a2 --session C2   # amendment A2 on a completed session
    python -m sim.runner practice                # once, after C3 and before S1 (sim/practice.py); A3 camera check first

Environment (decision log 175ae62): sessions and the practice declare an App Nap activity, run
under caffeinate -dimsu and WARN if the Claude desktop app is running (sim/environment.py);
recorded as "environment". Quit the Claude desktop app and turn on Focus first.
Session preflight (refuses to start otherwise):
  - the spec is frozen (config.FREEZE_COMMIT) and HEAD descends from it; the tree is clean;
  - schedule/schedule.json is committed and the sealed key matches its hash;
  - the session is the next one in the schedule;
  - calendar rule (Willa 11-11): at most 2 sessions per calendar day, >= 2 h from the end of
    the previous session to the start of this one;
  - the recording day is allowed by the blind guard and its encoding model is in the manifest;
  - quiet machine (Willa 11-11, amended 11-12; sim/quiet.py): over 10 s, no process outside the
    simulator's tree above 20% CPU (WindowServer exempt), no python or docker process outside it,
    and system idle >= 70% (load averages recorded only); recorded in session.json (the pilot runs
    the same check and records it in usability.json);
  - camera check (amendment A3, decision log 1522338): 10 s with the hand at the marker,
    >= 25 fps and < 1% tracking lost, recorded as "camera_preflight";
  - latency self-test: 500 real-time ticks with the camera running; p99.9 compute <= 20 ms and
    no tick late by more than 20 ms.
Aborted attempts (§5.5, Willa 11-11; sim/attempts.py): an attempt that raises (quit key,
crash, Ctrl-C) gets its reason written to abort.json and is moved to sessions/_aborted/
before anything else; a leftover directory (power loss) is aborted with the `abort` command
and a typed reason. A redo uses the schedule's seeds + the attempt index; at most 2 redos.
The pilot (sim/pilot.py) writes to pilot/, uses day 0 only, and never shows a decoder outcome.
"""
import argparse
import json
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import attempts, build_encoding, config, data, guards, logio, schedule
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


SELFTEST_MSG = "Timing self-test, about 15 s.\nPlease keep your hand still.\nEsc stops."


class SelfTestAborted(SystemExit):
    """Esc or a window-quit during the timing self-test: an abort (discomfort is a stop criterion)."""


class _WaitPump:
    """Stand-in renderer for the self-test block (Willa 2026-11-12): processes window events every
    tick so the window keeps responding, draws nothing; other keys are discarded."""

    def __init__(self, renderer):
        self.r, self.status, self.calls = renderer, "", 0

    def draw(self, *a, **k):
        self.calls += 1
        return "quit" if self.r.events() == "quit" else None


def _selftest_abort(why):
    return SelfTestAborted(f"aborted during the timing self-test: {why} (stop criterion; nothing was recorded)")


def latency_selftest(enc, hand, targets, P, n_ticks=500, renderer=None):
    """Timing self-test before a block (measurement and criterion unchanged). With a renderer
    (Willa 2026-11-12): a wait message, the window kept responsive throughout, Esc/window-quit
    aborts at once (SelfTestAborted), and every other key pressed during the wait is discarded."""
    import threading
    from .decoders import fit
    if renderer is not None and renderer.message(SELFTEST_MSG, wait_key=False) == "quit":
        raise _selftest_abort("Esc or window quit")
    rng = np.random.default_rng(0)
    T = 3000
    X = np.abs(rng.normal(0.2, 0.1, (T, len(enc.b)))).astype(np.float32)
    y = rng.normal(0, 5, (T, 2)).astype(np.float32)
    box = {}

    def _fit():
        try:
            box["dec"] = fit("GRU", X, y, np.cumsum(y, 0) * config.BIN, np.r_[np.ones(2400, bool), np.zeros(600, bool)],
                             np.r_[np.zeros(2400, bool), np.ones(600, bool)],
                             hyper={"hidden": 128, "seed": 1, "max_epochs": 1},
                             clutched=np.zeros(T, bool))      # synthetic timing data: no clutch
        except BaseException as e:                         # noqa: BLE001 - re-raised below
            box["err"] = e
    th = threading.Thread(target=_fit, daemon=True)
    th.start()
    while th.is_alive():                                   # keep the window responding during the fit
        if renderer is not None and renderer.events() == "quit":
            raise _selftest_abort("Esc or window quit")
        th.join(0.02)
    if "err" in box:
        raise box["err"]
    pump = _WaitPump(renderer) if renderer is not None else None
    b = Block("decoder", enc, 0, hand, targets, dict(P, timeout_s=1e9), 1, 0, decoder=box["dec"], clock=RealClock(),
              renderer=pump, max_ticks=n_ticks).run()
    if b.meta.get("aborted"):
        raise _selftest_abort(b.meta["aborted"])
    if renderer is not None:
        renderer.discard_events()                          # nothing pressed during the wait acts on the next screen
    c = np.array(b.rows["compute_ms"])
    late = 1e3 * np.array(b.rows["late_s"])
    res = {"compute_ms_p999": float(np.percentile(c, 99.9)), "compute_ms_max": float(c.max()),
           "late_ms_max": float(late.max()), "cam_age_ms_median": float(1e3 * np.median(b.rows["cam_age_s"]))}
    res["pass"] = res["compute_ms_p999"] <= config.LATENCY_GATE_MS and res["late_ms_max"] <= config.LATENCY_GATE_MS
    return res


# ---------------------------------------------------------------- shared real-time setup
def _scale_of(tracker):
    fn = getattr(tracker, "hand_scale", None)
    if fn is None:
        return None
    return fn()


def _preview_of(tracker):
    fn = getattr(tracker, "preview", None)
    if fn is None:
        return None
    view = fn()
    if view is None:
        return None
    return mirrored(view)


def reference_screen(renderer, tracker, ref, lines):
    """The "hold your hand at centre and press SPACE" screen (Willa 2026-11-12): the live camera
    preview with the setup reference marker and "hand at reference: yes/no". SPACE is accepted only
    with the hand at the reference (reference.TOLERANCE); with no reference built, with a hand. The
    preview is switched on for this screen only and off before returning, so it is gone when the
    block starts. Returns (xy, record): the hand's image position at SPACE and reference.setup_record."""
    from . import reference
    enable = getattr(tracker, "preview_enable", None)
    if enable is not None:
        enable()
    try:
        while True:
            if not tracker.alive():
                raise SystemExit(f"the tracker process stopped: {tracker.error() or 'exited'}")
            seq, t, xy, ok, fist = tracker.latest()
            scale = _scale_of(tracker)
            here = None
            at = False
            if ok:
                here = xy
                # position AND (Willa 2026-11-12, after P2) distance: hand scale within reference.SCALE_RANGE
                at = ref is None or (reference.at_reference(xy, ref["position"], reference.TOLERANCE,
                                                            ref.get("aspect", reference.ASPECT))
                                     and reference.distance_ok(scale, ref))
            shown = list(lines) + [reference.status_line(here, ref, scale=scale)]
            if not ok:
                shown.append("No hand detected - check lighting and framing")
            elif not at:
                shown.append("SPACE works once the hand is at the marker")
            else:
                shown.append("Press SPACE")
            view = _preview_of(tracker)
            if view is not None:
                k = renderer.preview(view, shown, marker=reference.mirrored_marker(ref), marker_radius=reference.TOLERANCE)
            else:
                k = renderer.message_live("\n".join(shown))
            if k == "quit":
                raise SystemExit("stopped at the hand-position screen")
            if k == "space" and at:
                return xy, reference.setup_record(xy, _scale_of(tracker), ref)
            time.sleep(config.BIN)
    finally:
        disable = getattr(tracker, "preview_disable", None)
        if disable is not None:
            disable()


def setup_camera(renderer, tracker, params=config.TRACKING, ref=None):
    """Every session's setup: the hand origin is set where the hand is when SPACE is accepted on the
    reference screen (Willa 2026-11-12: only at the setup reference). hand.setup records the origin
    (image units), the check and the hand scale; every Block copies it into its log."""
    from . import reference
    if ref is None:
        ref = reference.load()
    hand = CameraHand(tracker, params)
    xy, rec = reference_screen(renderer, tracker, ref, ["Hold your hand at a comfortable centre position,",
                                                         "on the yellow marker"])
    hand.set_origin(xy)
    hand.setup = rec
    hand.reference = ref
    return hand


def pre_block(renderer, tracker, hand, label):
    """Before every block (Willa 2026-11-12): the reference screen again; the origin is not reset.
    hand.pre_block is copied into that block's log by Block.run and then cleared."""
    xy, rec = reference_screen(renderer, tracker, getattr(hand, "reference", None),
                               [f"{label}: hold your hand at centre, on the yellow marker"])
    rec["label"] = label
    hand.pre_block = rec


def rest(renderer):
    def _rest(seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            if renderer.message(f"Rest: {int(t_end - time.time()) + 1} s", wait_key=False) == "quit":
                raise SystemExit("stopped during a rest (Esc, window closed or SIGTERM)")
            time.sleep(0.2)
        if renderer.message("Press SPACE to start the next block") == "quit":
            raise SystemExit("stopped before the next block (Esc, window closed or SIGTERM)")
    return _rest


# ---------------------------------------------------------------- commands
def cmd_camera_check(a):
    print(json.dumps(camera_check(a.seconds, a.camera), indent=1))


def mirrored(view):
    """Selfie view for the setup preview: flip the image and the landmarks left-right."""
    img, lms = view
    img = img[:, ::-1]
    if lms is not None:
        lms = lms.copy()
        lms[:, 0] = 1.0 - lms[:, 0]
    return img, lms


def _alive(tracker):
    if not tracker.alive():
        raise SystemExit(f"the tracker process stopped: {tracker.error() or 'exited'} (camera not available? "
                         "check macOS camera permission for the terminal app, then run again)")


def preview_until_space(r, tracker, lines, need_hand=True, ref=None):
    """Setup steps only: the live preview until SPACE (with a hand detected, if need_hand). ref
    (Willa 2026-11-12): draw the setup reference and show whether the hand is at it."""
    from . import reference
    while True:
        _alive(tracker)
        view = mirrored(tracker.preview())
        shown = list(lines)
        marker = None
        if ref is not None:
            seq, t, xy, ok, fist = tracker.latest()
            here = None
            if ok:
                here = xy
            shown.append(reference.status_line(here, ref))
            marker = reference.mirrored_marker(ref)
        k = r.preview(view, shown, marker=marker, marker_radius=reference.TOLERANCE)
        if k == "quit":
            raise SystemExit("stopped at setup")
        if k == "space" and (view[1] is not None or not need_hand):
            return
        time.sleep(config.BIN)


def camera_check(seconds, camera):
    """Frame rate, inference time, tracking loss and rest jitter (setup numbers only), with the
    live camera preview (Willa 2026-11-12: setup steps show the camera and the landmarks)."""
    from .display import Renderer
    from .hands import CameraHand
    from .tracking import Tracker
    from . import reference
    from .pilot import JITTER_HOLD_S, jitter_sd
    ref = reference.load()                     # Willa 2026-11-12: the setup reference marker
    tracker = Tracker("camera", camera, preview=True).start()
    r = Renderer(config.TASK["workspace_half_cm"], fullscreen=False)
    try:
        preview_until_space(r, tracker, ["Hold your hand at a comfortable centre position, palm to the camera,",
                                         "on the yellow marker. Press SPACE when it says HAND DETECTED."], ref=ref)
        hand = CameraHand(tracker, config.TRACKING)
        xy0 = tracker.latest()[2]
        hand.set_origin(xy0)
        setup = reference.setup_record(xy0, _scale_of(tracker), ref)
        preview_until_space(r, tracker, [f"Next: hold your hand still for {JITTER_HOLD_S:.0f} s.",
                                         "Press SPACE to start."], ref=ref)
        still, n = [], 0
        t_end = time.time() + JITTER_HOLD_S
        while time.time() < t_end:
            _alive(tracker)
            pos, v, ok, age, fist = hand.sample(n, None)
            still.append(pos)
            n += 1
            if r.preview(mirrored(tracker.preview()), [f"Hold still: {t_end - time.time():.0f} s"]) == "quit":
                raise SystemExit("stopped during the camera check")
            time.sleep(config.BIN)
        jitter = jitter_sd(still)
        t_end = time.time() + seconds
        lost, n = 0, 0
        scales = []
        while time.time() < t_end:
            _alive(tracker)
            pos, v, ok, age, fist = hand.sample(n, None)
            lost += not ok
            n += 1
            if ok and np.isfinite(hand.last_scale):
                scales.append(hand.last_scale)
            st = tracker.stats()
            r.status = f"fps {st['fps']:.0f}  inference {st['inference_ms']:.1f} ms  age {1e3 * age:.0f} ms"
            if r.preview(mirrored(tracker.preview()),
                         [f"Move your hand slowly around your comfortable range: {t_end - time.time():.0f} s",
                          "CLUTCH (fist)" if fist else ""]) == "quit":
                break
            time.sleep(config.BIN)
        scale_median = None
        if scales:
            scale_median = float(np.median(scales))
        return {**tracker.stats(), "tracking_lost_frac": lost / max(n, 1), "rest_jitter_sd_cm": jitter,
                "setup": setup, "hand_scale_median": scale_median}
    finally:
        tracker.stop()
        r.close()


def cmd_smoke(a):
    from .smoke import cmd_smoke as run_smoke
    run_smoke(a)


def cmd_pilot(a):
    from .pilot import cmd_pilot as run_pilot
    run_pilot(a)


def paths_to_commit(session):
    """What to commit after a session (decision log 769194c): its directory, plus S1's fixed decoder,
    which S2-S8 load; left untracked, it would make the tree dirty and the runner would refuse S2."""
    paths = [f"sessions/{session}"]
    if session == "S1":
        paths.append("sessions/fixed_decoder.pkl")
    return paths


def check_no_leftover(sessions_dir, name):
    d = Path(sessions_dir) / name
    if d.exists():
        raise SystemExit(f"{d} exists from an unfinished attempt; record why with\n"
                         f"  python -m sim.runner abort --session {name} --reason \"...\"")


def cmd_practice(a):
    """Pre-S1 practice: hand-control blocks only, on day 0's model, until sim/practice.py's rule."""
    from . import practice, quiet
    from .display import Renderer
    from .tracking import Tracker
    check_git()
    sched = schedule.load()
    entry = next_entry(sched, completed_sessions())
    if entry["session"] != "S1":
        raise SystemExit(f"the pre-S1 practice runs after C3, right before S1 (next session: {entry['session']})")
    from . import environment
    env_rec = environment.prepare("Experiment J practice")     # decision log 175ae62
    q = quiet.check()
    if not q["quiet"]:
        raise SystemExit(f"machine not quiet: {q}")
    enc = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    out = SESSIONS / practice.DIRNAME
    tracker = Tracker("camera", a.camera, preview=True, preview_on=False).start()   # Willa 2026-11-12
    r = Renderer(P["workspace_half_cm"])
    try:
        hand = setup_camera(r, tracker)
        cam = camera_preflight(r, tracker)             # amendment A3, practice too (decision log, 2026-11-15)

        def make_block(i):
            if r.message(f"Practice block {i + 1} (hand control, {practice.TRIALS} trials)\n\n"
                         + "\n".join(config.INSTRUCTIONS) + "\n\nPress SPACE") == "quit":
                raise SystemExit("practice stopped; rerun to start it again")
            pre_block(r, tracker, hand, f"Practice block {i + 1}")          # Willa 2026-11-12
            b = Block("hand", enc, 500 + i, hand, targets, P, practice.TRIALS, 500 + i, clock=RealClock(),
                      renderer=r, meta={"label": f"practice_{i + 1}"}).run()
            logio.save_block(b, out, f"practice_{i + 1:02d}")
            if b.meta.get("aborted"):
                raise SystemExit(f"practice stopped ({b.meta['aborted']}); rerun to start it again")
            return b.mode, b.task.trials, P["timeout_s"]
        rec = practice.run(SESSIONS, make_block)
        rec["quiet_check"] = q
        rec["environment"] = env_rec
        rec["camera_preflight"] = cam
        rec["setup"] = hand.setup                      # Willa 2026-11-12: origin and the reference check
        (out / "practice.json").write_text(json.dumps(rec, indent=1))
        print(f"practice done ({rec['reason']}); commit sessions/{practice.DIRNAME}")
    finally:
        tracker.stop()
        r.close()


def cmd_abort(a):
    n = attempts.next_attempt(SESSIONS, a.session)
    dest = attempts.record_abort(SESSIONS, a.session, n, a.reason, SESSIONS / "fixed_decoder.pkl")
    print(f"attempt {n} of {a.session} aborted ({a.reason}); moved to {dest}. Commit it.")


def abort_completed_under_a2(sessions_dir, sched, name):
    """Amendment A2 applied to a session that completed before A2 existed (decision log 1522338).
    Reads only the calibration trial spans and per-tick tracking. Refuses if the session passes A2,
    or if a later scheduled session is complete (nothing that depends on it is moved)."""
    from .protocol import a2_reason, calibration_quality_from_log
    sessions_dir = Path(sessions_dir)
    names = [e["session"] for e in sched["sessions"]]
    if name not in names:
        raise SystemExit(f"{name} is not a scheduled session")
    rec_path = sessions_dir / name / "session.json"
    if not rec_path.exists() or "end" not in json.loads(rec_path.read_text()):
        raise SystemExit(f"{name} is not a completed session; use the abort command")
    later = [n for n in names[names.index(name) + 1:]
             if (sessions_dir / n / "session.json").exists() and "end" in json.loads((sessions_dir / n / "session.json").read_text())]
    if later:
        raise SystemExit(f"{name}: later sessions are complete ({', '.join(later)}); A2 is not applied after the fact here")
    q = calibration_quality_from_log(sessions_dir / name)
    if q["pass"]:
        raise SystemExit(f"{name} passes A2 ({q['excluded']} of {q['n_trials']} calibration trials excluded); not aborted")
    attempt = json.loads(rec_path.read_text()).get("attempt", 0)
    if attempt != attempts.next_attempt(sessions_dir, name):
        raise SystemExit(f"{name}: session.json attempt {attempt} does not match the abort records")
    reason = a2_reason(q) + " (applied after the session completed; amendment logged after its blinded usability, no outcome seen)"
    return attempts.record_abort(sessions_dir, name, attempt, reason, sessions_dir / "fixed_decoder.pkl",
                                 completed_under="A2", extra={"calibration_quality": q})


def cmd_abort_a2(a):
    dest = abort_completed_under_a2(SESSIONS, schedule.load(), a.session)
    print(f"{a.session} aborted under A2; moved to {dest}. Commit sessions/{attempts.ABORTED}/{dest.name}.")


CAMERA_PREFLIGHT_S = 10.0
CAMERA_MIN_FPS = 25.0
CAMERA_MAX_LOST = 0.01


def camera_preflight_result(polls_ok, frames, seconds):
    """Amendment A3: frame rate (new frames / s) >= 25 and tracking lost on < 1% of 20 ms polls."""
    n = len(polls_ok)
    lost = 1 - float(np.mean(polls_ok)) if n else 1.0
    fps = frames / seconds if seconds > 0 else 0.0
    return {"rule": "A3 (decision log 1522338): >= 25 fps and < 1% tracking lost over 10 s, hand at the marker",
            "seconds": float(seconds), "polls": n, "frames": int(frames), "fps": fps, "tracking_lost_frac": lost,
            "min_fps": CAMERA_MIN_FPS, "max_lost": CAMERA_MAX_LOST,
            "pass": fps >= CAMERA_MIN_FPS and lost < CAMERA_MAX_LOST}


def camera_preflight(renderer, tracker, seconds=CAMERA_PREFLIGHT_S, clock=time.monotonic, sleep=time.sleep):
    """Amendment A3, every session's preflight: hold the hand at the marker for 10 s. Refuses
    (SystemExit, nothing written to the session directory) unless camera_preflight_result passes."""
    if renderer is not None and renderer.message(
            f"Camera check, {seconds:.0f} s.\nHold your hand still on the marker.\nPress SPACE to start") == "quit":
        raise SystemExit("stopped at the camera check")
    seq0 = tracker.latest()[0]
    oks = []
    t0 = clock()
    while clock() - t0 < seconds:
        if not tracker.alive():
            raise SystemExit(f"the tracker process stopped: {tracker.error() or 'exited'}")
        oks.append(tracker.latest()[3])
        if renderer is not None and renderer.message_live(f"Camera check: {seconds - (clock() - t0):.0f} s") == "quit":
            raise SystemExit("stopped at the camera check")
        sleep(config.BIN)
    res = camera_preflight_result(oks, tracker.latest()[0] - seq0, clock() - t0)
    if not res["pass"]:
        raise SystemExit(f"camera check failed (amendment A3): {res['fps']:.1f} fps, "
                         f"{100 * res['tracking_lost_frac']:.2f}% tracking lost; check lighting and framing. {res}")
    return res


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
    check_no_leftover(SESSIONS, entry["session"])
    if entry["session"] == "S1":
        from . import practice
        practice.check_done(SESSIONS)
    attempt = attempts.next_attempt(SESSIONS, entry["session"])
    guards.check_day(entry["day"])
    from . import environment, quiet
    env_rec = environment.prepare(f"Experiment J session {entry['session']}")   # decision log 175ae62
    q = quiet.check()
    if not q["quiet"]:
        raise SystemExit(f"machine not quiet; close other heavy processes first: {q}")
    enc_cache = {}
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    tracker = Tracker("camera", a.camera, preview=True, preview_on=False).start()   # Willa 2026-11-12
    r = Renderer(P["workspace_half_cm"])
    try:
        hand = setup_camera(r, tracker)
        cam = camera_preflight(r, tracker)             # amendment A3 (decision log 1522338)
        lat = latency_selftest(build_encoding.load_for_day(entry["day"]), hand, targets, P, renderer=r)
        if not lat["pass"]:
            raise SystemExit(f"latency self-test failed: {lat}")

        def enc_for(day):
            if day not in enc_cache:
                enc_cache[day] = build_encoding.load_for_day(day)
            return enc_cache[day]

        def resolve(session, code):
            return schedule.condition_of(session, code)

        env = Env(enc_for, lambda s, l: hand, SESSIONS, SESSIONS / "fixed_decoder.pkl", resolve, targets, P,
                  RealClock, renderer=r, rest=rest(r), pre_block=lambda label: pre_block(r, tracker, hand, label))
        if r.message(f"Session {entry['session']}\n\n" + "\n".join(config.INSTRUCTIONS)
                     + "\n\nPress SPACE to begin") == "quit":
            return
        try:
            rec = run_session(entry, sched["trials"], env, attempt=attempt)
        except BaseException as e:            # quit key, crash, Ctrl-C: reason first, then move aside
            if (SESSIONS / entry["session"]).exists():
                dest = attempts.record_abort(SESSIONS, entry["session"], attempt,
                                             f"automatic: {type(e).__name__}: {e}", SESSIONS / "fixed_decoder.pkl")
                print(f"attempt {attempt} aborted and moved to {dest}; commit it")
            raise
        rec["camera_preflight"] = cam
        rec["latency_selftest"] = lat
        rec["quiet_check"] = q
        rec["environment"] = env_rec
        rec["setup"] = hand.setup                      # Willa 2026-11-12: origin and the reference check
        (SESSIONS / entry["session"] / "session.json").write_text(json.dumps(rec, indent=1))
        print(f"session {entry['session']} done; commit now: {' '.join(paths_to_commit(entry['session']))}")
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
    p.add_argument("--session", choices=["P1", "P2", "P3"], required=True)
    p.add_argument("--stage", choices=["tune", "main"], required=True)
    for k in ("gain", "radius", "min-cutoff", "beta", "fist-ratio"):
        p.add_argument(f"--{k}", type=float)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--window", action="store_true")
    s = sub.add_parser("session")
    s.add_argument("--expect", help="refuse unless this is the next scheduled session")
    s.add_argument("--camera", type=int, default=0)
    pr = sub.add_parser("practice")
    pr.add_argument("--camera", type=int, default=0)
    sm = sub.add_parser("smoke")
    sm.add_argument("--step", choices=["camera", "fist", "hand", "decoder"], required=True)
    sm.add_argument("--camera", type=int, default=0)
    sm.add_argument("--seconds", type=float, default=30)
    sm.add_argument("--window", action="store_true")
    ab = sub.add_parser("abort")
    ab.add_argument("--session", required=True)
    ab.add_argument("--reason", required=True)
    a2 = sub.add_parser("abort-a2", help="amendment A2 applied to a completed session")
    a2.add_argument("--session", required=True)
    a = ap.parse_args()
    {"camera-check": cmd_camera_check, "pilot": cmd_pilot, "session": cmd_session, "abort": cmd_abort, "abort-a2": cmd_abort_a2,
     "practice": cmd_practice, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    main()
