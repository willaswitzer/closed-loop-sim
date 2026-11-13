"""Pre-freeze usability changes (Willa 2026-11-12; decision log): the setup reference and the
hand-position screen before every block, the per-tick hand scale, the setup origin in every block's
log, and the speed-clip target judged on ticks driving the encoder."""
import math
import re

import numpy as np
import pytest

from sim import config, reference

REF = {"source": "test", "position": [0.40, 0.55], "hand_scale": 0.10, "aspect": 0.75}


# ---------------------------------------------------------------- reference maths
def test_hand_scale_and_offset_use_image_width_units():
    lms = [(0.5, 0.5)] * 21
    lms = list(lms)
    lms[0] = (0.5, 0.6)
    lms[5] = (0.5, 0.4)                                   # 0.2 of the height = 0.15 of the width
    assert math.isclose(reference.hand_scale(lms), 0.15)
    dx, dy, d = reference.offset((0.43, 0.55), REF["position"])
    assert math.isclose(dx, 0.03) and dy == 0 and math.isclose(d, 0.03)
    assert reference.at_reference((0.40 + 0.049, 0.55), REF["position"])
    assert not reference.at_reference((0.40 + 0.051, 0.55), REF["position"])
    assert reference.at_reference((0.40, 0.55 + 0.06), REF["position"])     # 0.06 of the height = 0.045 widths


def test_status_line_says_yes_or_which_way_in_the_mirrored_view():
    assert reference.status_line((0.41, 0.55), REF).startswith("hand at reference: yes")
    # raw x larger = the hand shows to the left of the marker in the selfie view: move right
    assert "move right" in reference.status_line((0.50, 0.55), REF)
    assert "move left" in reference.status_line((0.30, 0.55), REF)
    assert "move up" in reference.status_line((0.40, 0.70), REF)       # image y points down
    assert reference.status_line(None, REF) == "hand at reference: no hand"
    assert reference.mirrored_marker(REF) == (0.60, 0.55)


def test_summarize_medians_whole_clip_and_held_part():
    def frame(x):
        lms = [(x, 0.5)] * 21
        lms = list(lms)
        lms[0] = (x, 0.6)
        return lms
    frames = [frame(0.4)] * 10 + [None] * 2 + [frame(0.6)] * 30
    out = reference.summarize(frames, fps=2.0, hold_s=5.0)
    assert out["held_still"]["frames"] == 10 and out["held_still"]["position"][0] == 0.4
    assert out["whole_clip"]["frames_with_hand"] == 40 and out["whole_clip"]["position"][0] == 0.6


def test_setup_record_logs_origin_check_and_scale():
    rec = reference.setup_record((0.42, 0.55), 0.11, REF)
    assert rec["origin_xy"] == [0.42, 0.55] and rec["at_reference"] and math.isclose(rec["hand_scale_ratio"], 1.1)
    none = reference.setup_record((0.42, 0.55), float("nan"), None)
    assert none["reference"] is None and none["hand_scale"] is None


def test_committed_reference_names_its_clip_and_hash():
    ref = reference.load()
    if ref is None:
        pytest.skip("reference not built yet")
    assert ref["clip"] == reference.REFERENCE_CLIP.name and len(ref["clip_sha256"]) == 64
    assert ref["tolerance"] == reference.TOLERANCE and 0 < ref["hand_scale"] < 1
    assert ref["parts"]["whole_clip"]["frames_with_hand"] >= 0.9 * ref["parts"]["whole_clip"]["frames"]


# ---------------------------------------------------------------- speed-clip target
def test_speed_clip_target_counts_only_ticks_driving_the_encoder():
    from sim import pilot
    v = np.zeros((1000, 2))
    clutched = np.zeros(1000, bool)
    v[:80, 0] = 40.0                  # 80 fast ticks while clutched (repositioning)
    clutched[:100] = True
    v[500:510, 0] = 30.0              # 10 fast ticks while driving
    out = pilot.speed_clip_fracs(v, clutched, 21.4)
    assert out["speed_clipped_frac"] == 0.09                          # all ticks: 90 of 1000
    assert math.isclose(out["speed_clipped_frac_driving"], 10 / 900)  # driving ticks only
    assert out["driving_ticks"] == 900


def test_usability_judges_the_target_on_driving_ticks_and_reports_both():
    from sim import data, hands, pilot
    from sim.loop import Block
    from tests.test_loop import toy_model
    v = data.session(0)["velocity"][:3000].astype(np.float64)
    tg, dist = data.target_layout(0)
    enc = toy_model()
    b = Block("hand", enc, 0, hands.RecordedTrace(v), tg, dict(config.TASK, target_distance_cm=dist), 4, 0,
              max_ticks=3000).run()
    u = pilot._hand_block_usability(b, enc)
    t = u["speed_clip_target"]
    assert t["on"] == "ticks driving the encoder (not clutched)"
    assert t["met"] == (u["speed_clipped_frac_driving"] <= 0.02)
    assert t["all_ticks_frac"] == u["speed_clipped_frac"]
    assert u["hand_scale_median"] is None                              # a recorded trace has no camera


# ---------------------------------------------------------------- the hand-position screen
class FakeTracker:
    """latest() replays positions; the preview can be switched like the real one."""

    def __init__(self, positions):
        self.positions = list(positions)
        self.i = 0
        self.on = False
        self.enabled_ever = False

    def alive(self):
        return True

    def error(self):
        return ""

    def latest(self):
        xy = self.positions[min(self.i, len(self.positions) - 1)]
        self.i += 1
        if xy is None:
            return self.i, 0.0, (0.0, 0.0), False, False
        return self.i, 0.0, xy, True, False

    def hand_scale(self):
        return 0.1

    def preview_enable(self):
        self.on = True
        self.enabled_ever = True

    def preview_disable(self):
        self.on = False

    def preview_active(self):
        return self.on

    def preview(self):
        if not self.on:
            return None
        return np.zeros((240, 320, 3), np.uint8), None


class FakeRenderer:
    """Presses SPACE on every frame; counts preview frames before and after the block starts."""

    def __init__(self):
        self.preview_calls = 0
        self.preview_after_start = 0
        self.started = False
        self.markers = []
        self.status = ""

    def preview(self, view, lines, marker=None, marker_radius=None):
        self.preview_calls += 1
        if self.started:
            self.preview_after_start += 1
        self.markers.append(marker)
        return "space"

    def message_live(self, text):
        return "space"

    def message(self, text, wait_key=True):
        return None

    def draw(self, *a, **k):
        self.started = True
        return None


def test_space_is_accepted_only_at_the_reference_and_the_preview_is_off_after():
    from sim import runner
    far, near = (0.60, 0.55), (0.41, 0.55)
    tr = FakeTracker([None, far, far, near])
    r = FakeRenderer()
    xy, rec = runner.reference_screen(r, tr, REF, ["hold"])
    assert xy == near and rec["at_reference"]                 # SPACE on the first three frames was ignored
    assert r.preview_calls == 4 and r.markers[0] == (0.60, 0.55)
    assert tr.enabled_ever and not tr.preview_active()


def test_without_a_reference_space_needs_only_a_hand():
    from sim import runner
    tr = FakeTracker([None, (0.9, 0.9)])
    xy, rec = runner.reference_screen(FakeRenderer(), tr, None, ["hold"])
    assert xy == (0.9, 0.9) and rec["reference"] is None


def test_no_preview_is_drawn_after_space_and_the_block_logs_setup_and_pre_block():
    """Willa 2026-11-12: the preview disappears as soon as the block starts."""
    from sim import data, runner
    from sim.loop import Block
    from tests.test_loop import toy_model
    tr = FakeTracker([(0.41, 0.55)] * 5)
    r = FakeRenderer()
    hand = runner.setup_camera(r, tr, ref=REF)
    runner.pre_block(r, tr, hand, "tune")
    before = r.preview_calls
    assert before == 2 and not tr.preview_active()

    class Hand:                                   # a camera-like hand with the setup records, driven by a trace
        def __init__(self, src, v):
            from sim import hands
            self.trace = hands.RecordedTrace(v)
            self.tracker, self.setup, self.pre_block, self.last_scale = tr, src.setup, src.pre_block, 0.1

        def sample(self, tick, view):
            return self.trace.sample(tick, view)
    v = data.session(0)["velocity"][:200].astype(np.float64)
    h = Hand(hand, v)
    b = Block("oracle", toy_model(), 0, h, data.target_layout(0)[0], dict(config.TASK, timeout_s=1e9), 1, 0,
              renderer=r, max_ticks=200).run()
    assert r.started and r.preview_after_start == 0 and r.preview_calls == before
    assert b.meta["setup"]["origin_xy"] == [0.41, 0.55] and b.meta["setup"]["hand_scale"] == 0.1
    assert b.meta["pre_block"]["label"] == "tune" and b.meta["pre_block"]["at_reference"]
    assert h.pre_block is None                                         # consumed by this block
    A = b.arrays()
    assert len(A["hand_scale"]) == 200 and np.allclose(A["hand_scale"], 0.1)


def test_a_block_refuses_to_start_with_the_preview_on():
    from sim import data, hands
    from sim.loop import Block
    from tests.test_loop import toy_model
    tr = FakeTracker([(0.4, 0.55)])
    tr.preview_enable()

    class Hand(hands.RecordedTrace):
        tracker = tr
    v = data.session(0)["velocity"][:50].astype(np.float64)
    with pytest.raises(RuntimeError, match="preview is still on"):
        Block("oracle", toy_model(), 0, Hand(v), data.target_layout(0)[0], dict(config.TASK), 1, 0, max_ticks=50).run()


def test_every_block_path_shows_the_hand_position_screen_first():
    """Source scan: pilot, smoke and practice call pre_block before every Block; sessions through
    Env.pre_block, which run_block calls before its Block; their trackers start with the preview off."""
    src = {}
    for f in ("pilot.py", "smoke.py", "runner.py", "protocol.py"):
        src[f] = (config.ROOT / "sim" / f).read_text()
    for f in ("pilot.py", "smoke.py"):
        body = src[f]
        assert body.count("pre_block(r, tracker, hand, label)") == 1
        assert body.index("pre_block(r, tracker, hand, label)") < body.index("b = Block(")
    practice = src["runner.py"][src["runner.py"].index("def cmd_practice("):src["runner.py"].index("def cmd_abort(")]
    assert practice.index("pre_block(r, tracker, hand") < practice.index("b = Block(")
    session = src["runner.py"][src["runner.py"].index("def cmd_session("):]
    assert "pre_block=lambda label: pre_block(r, tracker, hand, label)" in session
    run_block = src["protocol.py"][src["protocol.py"].index("def run_block("):]
    assert run_block.index("env.pre_block(label)") < run_block.index("b = Block(")
    for f in ("pilot.py", "smoke.py", "runner.py"):
        for m in re.finditer(r"Tracker\([^)]*\)", src[f]):
            call = m.group(0)
            if "preview=True" in call and f == "runner.py" and "preview_on" not in call:
                continue                                       # camera check: preview on throughout
            if "preview=True" in call:
                assert "preview_on=False" in call, (f, call)


def test_real_tracker_preview_switches_off_and_logs_scale():
    import time
    from sim.tracking import Tracker
    t = Tracker(source="blank", preview=True, preview_on=False).start()
    try:
        time.sleep(0.5)
        assert t.preview() is None and not t.preview_active()
        t.preview_enable()
        time.sleep(0.5)
        img, lms = t.preview()
        assert img.std() > 10 and lms is None
        t.preview_disable()
        assert t.preview() is None
        assert math.isnan(t.hand_scale())                    # noise frames: no hand
    finally:
        t.stop()


# ---------------------------------------------------------------- distance check (Willa 2026-11-12, after P2)
def test_distance_check_says_closer_or_farther_and_uses_the_held_still_scale():
    ref = dict(REF, hand_scale=0.20, parts={"held_still": {"hand_scale": 0.10}})
    assert reference.screen_scale(ref) == 0.10
    assert reference.distance_ok(0.0851, ref) and reference.distance_ok(0.1149, ref)
    assert not reference.distance_ok(0.084, ref) and not reference.distance_ok(0.116, ref)
    assert not reference.distance_ok(float("nan"), ref)
    assert "move closer" in reference.status_line((0.40, 0.55), ref, scale=0.08)     # hand too small: too far away
    assert "move farther" in reference.status_line((0.40, 0.55), ref, scale=0.12)
    assert reference.status_line((0.40, 0.55), ref, scale=0.10).startswith("hand at reference: yes")
    assert reference.status_line((0.40, 0.55), ref, scale=0.08).startswith("hand at reference: no (position ok")
    rec = reference.setup_record((0.40, 0.55), 0.08, ref)
    assert rec["position_ok"] and not rec["distance_ok"] and not rec["at_reference"]
    assert math.isclose(rec["hand_scale_ratio"], 0.8) and math.isclose(rec["hand_scale_ratio_whole_clip"], 0.4)


def test_space_is_refused_at_the_right_position_but_the_wrong_distance():
    from sim import runner

    class Scaled(FakeTracker):
        def __init__(self, positions, scales):
            super().__init__(positions)
            self.scales = list(scales)
            self.j = 0

        def hand_scale(self):
            s = self.scales[min(self.j, len(self.scales) - 1)]
            self.j += 1
            return s
    near = (0.41, 0.55)
    tr = Scaled([near] * 4, [0.07, 0.13, 0.10, 0.10])          # too far, too close, then right
    r = FakeRenderer()
    xy, rec = runner.reference_screen(r, tr, REF, ["hold"])
    assert r.preview_calls == 3 and rec["at_reference"] and rec["distance_ok"]
    assert not tr.preview_active()
