import math

import numpy as np
import pytest

from sim import config, hands, tracking


def hand(curl):
    """21 synthetic landmarks: wrist at origin, MCPs at radius 1; fingertips at distance
    2 (open) shrinking to ~0.9 as curl -> 1 (fist)."""
    lms = [(0.0, 0.0)] * 21
    for f, (mcp, tip) in enumerate([(5, 8), (9, 12), (13, 16), (17, 20)]):
        a = math.radians(-30 + 20 * f)
        lms[mcp] = (math.sin(a), -math.cos(a))
        r = 2.0 - 1.1 * curl
        lms[tip] = (r * math.sin(a), -r * math.cos(a))
    return lms


def test_fist_ratio_separates_open_and_fist():
    assert tracking.fist_ratio(hand(0.0)) > 1.8
    assert tracking.fist_ratio(hand(1.0)) < 1.0
    assert tracking.fist_ratio(hand(0.0)) > config.TRACKING["fist_ratio"] > tracking.fist_ratio(hand(1.0))


def test_model_hash():
    if not tracking.MODEL.exists():
        pytest.skip("hand_landmarker.task not downloaded")
    tracking.check_model()


def test_one_euro_converges_and_smooths():
    f = hands.OneEuro(1.0, 0.05)
    rng = np.random.default_rng(0)
    out = [f(t / 30, np.array([5.0, -2.0]) + rng.normal(0, 0.2, 2)) for t in range(300)]
    out = np.array(out[100:])
    assert np.allclose(out.mean(0), [5, -2], atol=0.05) and out.std(0).max() < 0.1


class FakeTracker:
    def __init__(self):
        self.frames = []

    def latest(self):
        return self.frames[-1] if self.frames else (0, 0.0, (0.5, 0.5), False, False)


def test_camera_hand_mapping_loss_and_clutch():
    clock = {"t": 0.0}
    tr = FakeTracker()
    p = dict(config.TRACKING, one_euro_min_cutoff=1e6, one_euro_beta=0.0)   # filter ~ identity
    h = hands.CameraHand(tr, p, clock=lambda: clock["t"])
    h.set_origin((0.5, 0.5))
    tr.frames.append((1, 0.0, (0.5, 0.5), True, False))
    clock["t"] = 0.01
    pos, v, ok, age, cl = h.sample(0, None)
    assert ok and np.allclose(pos, 0) and not cl
    tr.frames.append((2, 0.033, (0.4, 0.5), True, False))      # hand moved left in the image = right
    clock["t"] = 0.033
    pos, v, ok, age, cl = h.sample(1, None)
    assert pos[0] > 0 and abs(pos[1]) < 1e-9
    tr.frames.append((3, 0.066, (0.4, 0.5), True, True))
    clock["t"] = 0.07
    *_, cl = h.sample(2, None)
    assert cl
    clock["t"] = 0.07 + config.TRACKING["loss_timeout_s"] + 0.01
    pos2, v, ok, age, cl = h.sample(3, None)
    assert not ok and np.all(v == 0) and not cl


# ---- setup preview (Willa 2026-11-12): camera and fist checks only, never in a block

def test_preview_tracker_shares_frames_and_records(tmp_path):
    import time
    import cv2
    import numpy as np
    from sim.tracking import PREVIEW_H, PREVIEW_W, Tracker
    t = Tracker(source="blank", preview=True).start()
    try:
        time.sleep(1.0)
        img, lms = t.preview()
        assert img.shape == (PREVIEW_H, PREVIEW_W, 3) and img.std() > 10       # noise frames arrive
        assert lms is None                                                    # no hand in noise
        clip = tmp_path / "c.mp4"
        t.record_start(clip)
        time.sleep(1.0)
        t.record_stop()
        assert t.proc.is_alive()
    finally:
        t.stop()
    cap = cv2.VideoCapture(str(clip))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert n > 5


def test_block_trackers_have_no_preview():
    import pytest as _pt
    from sim.tracking import Tracker
    t = Tracker(source="blank")                       # not started: the default has no preview at all
    assert t.preview() is None
    with _pt.raises(RuntimeError, match="setup steps only"):
        t.record_start("x.mp4")


def test_only_setup_steps_create_preview_trackers():
    """Source scan. Willa 2026-11-12: the camera check and the fist recorder have an always-on
    preview. Willa 2026-11-12: block paths (sessions, practice, pilot, smoke) start a preview tracker
    with the preview switched OFF (preview_on=False), switched on only on the hand-position screen
    (tests/test_reference.py checks it is off in every block); the latency gate keeps a plain tracker."""
    import re
    from sim import config
    hits = {}
    for f in list((config.ROOT / "sim").glob("*.py")) + list((config.ROOT / "checks").glob("*.py")):
        for m in re.finditer(r"Tracker\([^)]*\)", f.read_text()):
            hits.setdefault(f.name, []).append(m.group(0))
    always_on = set()
    switched = set()
    for f, calls in hits.items():
        for call in calls:
            if "preview=True" in call and "preview_on=False" in call:
                switched.add(f)
            elif "preview=True" in call:
                always_on.add(f)
    assert always_on == {"runner.py", "fist_check.py"}, always_on
    assert switched == {"runner.py", "pilot.py", "smoke.py"}, switched
    src = (config.ROOT / "sim" / "runner.py").read_text()
    body = src[src.index("def camera_check("):src.index("def cmd_smoke(")]
    assert body.count("preview=True") == 1 and "preview_on" not in body


def test_block_never_draws_the_preview():
    import numpy as np
    from sim import config, data, hands
    from sim.loop import Block
    from tests.test_loop import toy_model
    calls = {"draw": 0, "preview": 0}

    class R:
        def draw(self, *a, **k):
            calls["draw"] += 1

        def preview(self, *a, **k):
            calls["preview"] += 1
    v = data.session(0)["velocity"][:200].astype(np.float64)
    Block("oracle", toy_model(), 0, hands.RecordedTrace(v), data.target_layout(0)[0], dict(config.TASK, timeout_s=1e9),
          1, 0, renderer=R(), max_ticks=200).run()
    assert calls["draw"] == 200 and calls["preview"] == 0


# ---- (a) tracker death aborts blocks; start() needs the camera open and a first frame (Willa 2026-11-12)

def test_start_reports_ready_only_after_first_frame():
    from sim.tracking import Tracker
    t = Tracker(source="blank").start()
    try:
        assert t.alive() and t.stats()["frames"] >= 1 and t.error() == ""
    finally:
        t.stop()


def test_start_fails_with_reason_when_the_camera_cannot_open():
    import pytest as _pt
    from sim.tracking import Tracker
    with _pt.raises(RuntimeError, match="camera 97 did not open"):
        Tracker(source="camera", camera_index=97).start(timeout=20)


class _DyingTracker:
    def __init__(self, die_at):
        self.die_at, self.tick = die_at, 0

    def alive(self):
        return self.tick < self.die_at

    def error(self):
        return "RuntimeError: camera unplugged"


def test_tracker_death_aborts_block_at_once_and_is_not_a_failure():
    import numpy as np
    from sim import config, data, hands
    from sim.loop import Block
    from tests.test_loop import toy_model
    tr = _DyingTracker(die_at=700)

    class Hand(hands.RecordedTrace):
        tracker = tr

        def sample(self, tick, view):
            tr.tick = tick + 1
            return super().sample(tick, view)
    v = data.session(0)["velocity"][:3000].astype(np.float64)
    tg, dist = data.target_layout(0)
    b = Block("hand", toy_model(), 0, Hand(v), tg, dict(config.TASK, target_distance_cm=dist), 50, 0,
              max_ticks=3000).run()
    assert b.meta["aborted"] == "tracker process died: RuntimeError: camera unplugged"
    assert b.meta["abort_cause"] == "tracker" and b.meta["n_ticks"] == 700 and not b.meta["completed"]
    assert all(t["end_tick"] < 700 for t in b.trials())          # the trial in progress is never scored
    assert len(b.trials()) < 50


def test_real_tracker_death_is_detected():
    from sim.tracking import Tracker
    t = Tracker(source="blank").start()
    try:
        t.proc.kill()                                           # our own child process object
        t.proc.join(5)
        assert not t.alive()
    finally:
        t.stop()


def test_tracker_death_in_a_session_goes_to_the_abort_record(tmp_path, monkeypatch):
    import json
    import pytest as _pt
    from sim import attempts, protocol
    from tests.test_attempts import SEEDS, _Enc

    class _DeadTrackerBlock:
        def __init__(self, *a, **k):
            self.meta = {"completed": False, "n_ticks": 3, "aborted": "tracker process died: RuntimeError: x",
                         "abort_cause": "tracker"}
            self.rows = {"compute_ms": [0.1], "late_s": [0.0]}

        def run(self):
            return self
    monkeypatch.setattr(protocol, "Block", _DeadTrackerBlock)
    monkeypatch.setattr(protocol.logio, "save_block", lambda *a, **k: None)
    env = protocol.Env(lambda d: _Enc(), lambda s, l: None, tmp_path, tmp_path / "fixed.pkl", None, [], {},
                       lambda: None, log=lambda m: None)
    entry = {"session": "S3", "day": 14, "kind": "h11a", "seeds": SEEDS, "blocks": ["AB", "CD", "CD", "AB"]}
    with _pt.raises(protocol.SessionAborted, match="tracker process died") as e:
        protocol.run_session(entry, {"practice": 16}, env, attempt=0)
    dest = attempts.record_abort(tmp_path, "S3", 0, f"automatic: SessionAborted: {e.value}")
    assert "tracker process died" in json.loads((dest / "abort.json").read_text())["reason"]


# ---- (b) window-quit (window closed, SIGTERM) handled in every loop

def test_window_quit_event_handled_everywhere():
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import numpy as np
    import pygame
    from sim.display import Renderer
    r = Renderer(14.0, fullscreen=False, size=(200, 200))
    try:
        view = (np.zeros((240, 320, 3), np.uint8), None)
        for call in (lambda: r.draw((0, 0), ((0, 0), 1.0)), lambda: r.message("x"),
                     lambda: r.message("x", wait_key=False), lambda: r.preview(view)):
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            assert call() == "quit"
    finally:
        r.close()


def test_sigterm_ends_a_waiting_window_loop_cleanly():
    """SDL turns SIGTERM into a quit event; a loop waiting for SPACE must return 'quit' and exit."""
    import signal
    import subprocess
    import sys
    import time
    code = ("import os; os.environ['SDL_VIDEODRIVER'] = 'dummy'\n"
            "from sim.display import Renderer\n"
            "r = Renderer(14.0, fullscreen=False, size=(200, 200))\n"
            "print('READY', flush=True)\n"
            "res = r.message('waiting for space')\n"
            "print('RESULT', res, flush=True)\n"
            "r.close()\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "READY"
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)                          # our own child (Popen object)
        out, _ = p.communicate(timeout=10)
        assert "RESULT quit" in out and p.returncode == 0
    finally:
        if p.poll() is None:
            p.kill()


def test_clip_frame_rate_is_the_measured_one(tmp_path):
    """Willa 2026-11-12: a recorded clip carries the tracker's measured frame rate, not a fixed 30."""
    import time
    import cv2
    from sim.tracking import Tracker
    t = Tracker(source="blank", preview=True, blank_fps=15.0).start()        # 15 fps: a fixed 30 label would fail
    try:
        time.sleep(1.5)                                       # let the fps estimate settle
        measured = t.stats()["fps"]
        clip = tmp_path / "c.mp4"
        t.record_start(clip)
        time.sleep(1.0)
        t.record_stop()
    finally:
        t.stop()
    cap = cv2.VideoCapture(str(clip))
    header = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert abs(header - measured) / measured < 0.1 and abs(header - 30) > 5, (header, measured)


# ---- camera hand velocity from consecutive frames (Willa 2026-11-12, decision log)

LATENCY_S = 0.029        # P1 block 1: median camera frame age 29 ms at the tick


def _constant_speed_run(jitter_ms=0.0, n_ticks=60, frame_s=0.032, speed_norm=0.2, seed=0, latency_s=LATENCY_S):
    """Hand moving at a constant speed (normalized image units/s, leftwards = +x cm), ~32 ms
    frames with optional capture-time jitter, each delivered latency_s after capture (as the
    real camera), sampled at 20 ms ticks. Returns per-tick (pos, v, tracked) and the true
    speed in cm/s."""
    rng = np.random.default_rng(seed)
    clock = {"t": 0.0}
    tr = FakeTracker()
    p = dict(config.TRACKING, one_euro_min_cutoff=1e6, one_euro_beta=0.0)   # filter ~ identity
    h = hands.CameraHand(tr, p, clock=lambda: clock["t"])
    h.set_origin((0.5, 0.5))
    caps = np.arange(0, n_ticks * config.BIN + frame_s, frame_s)
    caps = caps + rng.uniform(-jitter_ms, jitter_ms, len(caps)) / 1e3
    caps[0] = 0.0
    out, k = [], 0
    for tick in range(n_ticks):
        now = 0.001 + tick * config.BIN
        while k < len(caps) and caps[k] + latency_s <= now:
            tr.frames.append((k + 1, float(caps[k]), (0.5 - speed_norm * caps[k], 0.5), True, False))
            k += 1
        clock["t"] = now
        pos, v, ok, age, cl = h.sample(tick, None)
        out.append((pos, v, ok))
    return out, speed_norm * p["gain_cm_per_unit"]


def test_camera_hand_velocity_is_flat_at_constant_speed():
    out, speed = _constant_speed_run()
    v = np.array([o[1] for o in out])[5:]                  # after the first two frames
    assert np.allclose(v[:, 0], speed, rtol=1e-4) and np.allclose(v[:, 1], 0, atol=1e-9)
    assert np.ptp(v[:, 0]) < 1e-4 * speed                   # no tick-to-tick saw-tooth
    # the old estimate (tick-to-tick difference of the extrapolated position) does saw-tooth here
    pos = np.array([o[0] for o in out])
    old = np.diff(pos[:, 0]) / config.BIN
    assert np.ptp(old[5:]) > 0.3 * speed


def test_camera_hand_velocity_flat_with_frame_time_jitter():
    out, speed = _constant_speed_run(jitter_ms=3.0, seed=1)
    v = np.array([o[1] for o in out])[5:]
    assert np.allclose(v[:, 0], speed, rtol=1e-4)


def test_camera_hand_position_unchanged_by_velocity_change():
    """Position = latest frame extrapolated by at most one frame interval (as before)."""
    out, speed = _constant_speed_run(jitter_ms=3.0, seed=2)
    pos = np.array([o[0] for o in out])
    # at constant speed the extrapolated position is the true position at t1 + min(now - t1, t1 - t0)
    caps = np.arange(0, 60 * config.BIN + 0.032, 0.032)
    rng = np.random.default_rng(2)
    caps = caps + rng.uniform(-3.0, 3.0, len(caps)) / 1e3
    caps[0] = 0.0
    for tick in range(2, 60):
        now = 0.001 + tick * config.BIN
        seen = caps[caps + LATENCY_S <= now]
        if len(seen) < 2:
            continue
        t0, t1 = seen[-2], seen[-1]
        expect = speed * (t1 + min(now - t1, t1 - t0))
        assert abs(pos[tick, 0] - expect) < 1e-5 * speed      # filter ~ identity, not exact


def test_camera_hand_velocity_zero_across_a_loss_until_two_new_frames():
    clock = {"t": 0.0}
    tr = FakeTracker()
    p = dict(config.TRACKING, one_euro_min_cutoff=1e6, one_euro_beta=0.0)
    h = hands.CameraHand(tr, p, clock=lambda: clock["t"])
    h.set_origin((0.5, 0.5))
    for i, t in enumerate((0.0, 0.032)):
        tr.frames.append((i + 1, t, (0.5 - 0.2 * t, 0.5), True, False))
        clock["t"] = t + 0.001
        _, v, ok, *_ = h.sample(i, None)
    assert ok and v[0] > 0
    clock["t"] = 0.032 + p["loss_timeout_s"] + 0.05            # no frames: tracking lost
    _, v, ok, *_ = h.sample(2, None)
    assert not ok and np.all(v == 0)
    t = clock["t"]                                               # hand reappears far away
    tr.frames.append((3, t, (0.2, 0.5), True, False))
    clock["t"] = t + 0.001
    _, v, ok, *_ = h.sample(3, None)
    assert ok and np.all(v == 0)                                 # no velocity across the gap
    tr.frames.append((4, t + 0.032, (0.2 - 0.2 * 0.032, 0.5), True, False))
    clock["t"] = t + 0.033
    _, v, ok, *_ = h.sample(4, None)
    assert ok and np.isclose(v[0], 0.2 * p["gain_cm_per_unit"], rtol=1e-4)
