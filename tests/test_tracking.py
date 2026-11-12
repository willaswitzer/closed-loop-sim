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
    """Source scan: preview=True appears only in the camera check and the fist recorder; every
    block path (sessions, practice, pilot, smoke blocks, latency gate) starts a plain tracker."""
    import re
    from sim import config
    hits = {}
    for f in list((config.ROOT / "sim").glob("*.py")) + list((config.ROOT / "checks").glob("*.py")):
        for m in re.finditer(r"Tracker\([^)]*\)", f.read_text()):
            hits.setdefault(f.name, []).append("preview=True" in m.group(0))
    with_preview = {f for f, v in hits.items() if any(v)}
    assert with_preview == {"runner.py", "fist_check.py"}, with_preview
    src = (config.ROOT / "sim" / "runner.py").read_text()
    body = src[src.index("def camera_check("):src.index("def cmd_smoke(")]
    assert src.count("preview=True") == body.count("preview=True") == 1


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
