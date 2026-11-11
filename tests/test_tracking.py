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
