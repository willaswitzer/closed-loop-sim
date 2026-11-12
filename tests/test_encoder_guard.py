"""Closed-loop encoder guard (Willa 2026-11-12, decision log f77e6b3): velocity clip to the
speed clip (direction kept) and a per-channel rate+count ceiling = ceil(1.5 x monkey max count
per bin); closed loop only (Block), offline simulate unchanged."""
import numpy as np

from sim import build_encoding, config, data, rate_ceiling
from sim.encoding import VEL_SCALE, Simulator
from sim.loop import Block


def _enc():
    return build_encoding.load_for_day(0)


class _ConstantHand:
    """A hand moving at a constant velocity (cm/s), always tracked, never clutched."""

    def __init__(self, v):
        self.v, self.pos = np.asarray(v, dtype=np.float64), np.zeros(2)

    def sample(self, tick, view):
        self.pos = self.pos + self.v * config.BIN
        return self.pos.copy(), self.v.copy(), True, 0.0, False


def test_ceiling_file_matches_its_rule_and_the_model_channels():
    enc = _enc()
    c = rate_ceiling.ceiling_for(enc)
    import json
    e = json.loads(rate_ceiling.PATH.read_text())["0"]
    assert e["margin"] == 1.5 and len(c) == len(enc.b)
    assert all(ce == int(np.ceil(1.5 * m)) for ce, m in zip(e["ceiling"], e["max_count_per_bin"]))
    assert e["channels"] == list(enc.meta["channels"])


def test_60_cm_s_hand_never_produces_counts_above_the_ceiling():
    enc = _enc()
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    b = Block("hand", enc, 11, _ConstantHand((60.0 * np.cos(0.7), 60.0 * np.sin(0.7))), targets, P, 4, 12,
              max_ticks=1500).run()
    A = b.arrays()
    ceil = rate_ceiling.ceiling_for(enc)
    assert (A["counts"] <= ceil).all() and (A["rate"] <= ceil + 1e-6).all()
    g = b.meta["encoder_guard"]
    assert g["ceiling"] and g["vel_clipped_ticks"] == len(A["tick"]) and A["enc_vel_clipped"].all()
    assert g["ceiling_hit_channel_ticks"] == int(A["enc_ceiling_hits"].sum())


def test_velocity_clip_keeps_the_direction_and_sets_the_norm_to_the_clip():
    enc = _enc()
    s = Simulator(enc, 0, guard=True)
    v = np.array([-27.9, 26.3])
    s.step(v, np.zeros(2))
    got = s.buf[0][:2] * VEL_SCALE
    assert np.isclose(np.hypot(*got), enc.speed_clip)
    assert np.allclose(got / np.hypot(*got), v / np.hypot(*v))
    assert s.vel_clipped_ticks == 1 and s.last_vel_clipped
    s.step(np.array([3.0, -4.0]), np.zeros(2))                        # below the clip: untouched
    assert np.allclose(s.buf[0][:2] * VEL_SCALE, [3.0, -4.0]) and s.vel_clipped_ticks == 1


def _feedback_run(sim, ticks=400, gain=200.0):
    """Runaway scenario: the next 'hand' velocity is the previous tick's summed counts above
    baseline, along a fixed direction (positive feedback through the encoder)."""
    u = np.array([np.cos(1.0), np.sin(1.0)])
    v, out = np.zeros(2), []
    base = None
    for _ in range(ticks):
        c = sim.step(v, np.zeros(2))
        base = c.sum() if base is None else base
        v = gain * max(c.sum() - base, 0.0) / 50.0 * u + 30.0 * u
        out.append(c)
    return np.array(out)


def test_runaway_feedback_stays_bounded_with_the_guard():
    enc = _enc()
    ceil = rate_ceiling.ceiling_for(enc)
    unguarded = _feedback_run(Simulator(enc, 5))
    guarded_sim = Simulator(enc, 5, guard=True, ceiling=ceil)
    guarded = _feedback_run(guarded_sim)
    assert unguarded.sum(1).max() > 10 * ceil.sum()                   # the scenario does run away
    assert (guarded <= ceil).all() and guarded.sum(1).max() <= ceil.sum()
    assert guarded_sim.vel_clipped_ticks > 0


def test_guard_changes_nothing_when_it_never_binds():
    """Below the clip and the ceiling, guarded and unguarded simulators are bit-identical (the
    basis of the results check: no guard event means an unchanged output)."""
    enc = _enc()
    # realistic input: P1 calibration-like smooth reaches (8 s per cycle, peak 6 cm/s, +-3 cm)
    t = np.arange(600) * config.BIN
    w = 2 * np.pi / 8.0
    p = 3.0 * np.column_stack([np.sin(w * t), np.sin(2 * w * t) / 2])
    v = 3.0 * w * np.column_stack([np.cos(w * t), np.cos(2 * w * t)])
    a, b = Simulator(enc, 9), Simulator(enc, 9, guard=True, ceiling=rate_ceiling.ceiling_for(enc))
    ca = np.array([a.step(v[t], p[t]) for t in range(600)])
    cb = np.array([b.step(v[t], p[t]) for t in range(600)])
    assert b.vel_clipped_ticks == 0 and b.ceiling_hit_ticks == 0
    assert np.array_equal(ca, cb)


def test_offline_simulate_is_unguarded():
    enc = _enc()
    v = np.tile([40.0, 0.0], (50, 1))                                 # above the clip
    p = np.zeros((50, 2))
    off = enc.simulate(v, seed=4, position=p)
    s = Simulator(enc, 4)
    plain = np.array([s.step(v[t], p[t]) for t in range(50)])
    g = Simulator(enc, 4, guard=True)
    guarded = np.array([g.step(v[t], p[t]) for t in range(50)])
    assert np.array_equal(off, plain) and not np.array_equal(off, guarded)


def test_block_without_a_recording_day_model_still_clips_velocity():
    enc = _enc()
    import copy
    m = copy.deepcopy(enc)
    m.meta = dict(m.meta, source="synthetic")
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    b = Block("hand", m, 1, _ConstantHand((50.0, 0.0)), targets, P, 2, 2, max_ticks=100).run()
    assert b.meta["encoder_guard"]["vel_clipped_ticks"] == 100 and not b.meta["encoder_guard"]["ceiling"]


def test_silent_channel_with_zero_ceiling_is_not_a_hit():
    """Counter fix: a silent channel (rate 0) with ceiling 0 (monkey max 0) never counts as a hit."""
    import copy
    enc = copy.deepcopy(_enc())
    enc.silent = np.zeros(len(enc.b), bool)
    enc.silent[0] = True
    ceil = np.full(len(enc.b), 1e9)
    ceil[0] = 0.0
    s = Simulator(enc, 0, guard=True, ceiling=ceil)
    for _ in range(50):
        c = s.step(np.array([2.0, 1.0]), np.zeros(2))
        assert c[0] == 0
    assert s.ceiling_hit_ticks == 0 and s.ceiling_hit_channel_ticks == 0
