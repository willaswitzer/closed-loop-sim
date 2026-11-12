import numpy as np
import pytest

from sim import config, data, hands
from sim.encoding import EncodingModel
from sim.loop import Block

P = dict(config.TASK, timeout_s=1e9)


def toy_model(C=8, seed=0):
    rng = np.random.default_rng(seed)
    return EncodingModel(rng.uniform(-2, -1, C), rng.normal(0, 0.3, (C, 6)), 2, 0, 21.0,
                         rng.normal(0, 0.2, (C, 2)), 0.8, np.zeros(C, bool), {"source": "fit"})


def test_perfect_decoder_recorded_trace():
    """Known-answer 4: with the decoder replaced by an oracle, the cursor equals the hand trace
    (up to the start offset) to 1e-9 cm over 10 min of monkey M's recorded day-0 velocity."""
    v = data.session(0)["velocity"][:30_000].astype(np.float64)
    P_or = dict(P, target_hold_s=1e9)                       # never completes: the whole trace is one trial
    b = Block("oracle", toy_model(), 0, hands.RecordedTrace(v), data.target_layout(0)[0], P_or, 1, 0,
              max_ticks=30_000).run()
    A = b.arrays()
    assert len(A["tick"]) == 30_000
    s = 25                                                  # after the 0.5 s delay (cursor held at center)
    err = (A["cursor"][s:] - A["cursor"][s]) - (A["hand_pos"][s:] - A["hand_pos"][s])
    assert np.abs(err).max() < 1e-9


def test_perfect_decoder_simulated_user_with_clutch():
    """Same with the simulated user (bounded hand, clutch): the oracle cursor moves exactly as
    the hand moves while unclutched and holds while clutched."""
    b = Block("oracle", toy_model(), 0, hands.SimulatedUser(1, hand_range_cm=10.0), data.target_layout(0)[0],
              dict(config.TASK), 12, 0).run()
    A = b.arrays()
    assert A["clutched"].any()
    dh = np.diff(A["hand_pos"], axis=0)
    dc = np.diff(A["cursor"], axis=0)
    moving = ~A["clutched"][1:] & ~A["reset"][1:]
    assert np.abs(dc[moving] - dh[moving]).max() < 1e-9
    assert np.abs(dc[A["clutched"][1:] & ~A["reset"][1:]]).max() < 1e-12


def test_clutch_feeds_zero_intent():
    m = toy_model()
    m.A = np.zeros((8, 0))
    b = Block("hand", m, 0, hands.SimulatedUser(1, hand_range_cm=10.0), data.target_layout(0)[0],
              dict(config.TASK), 12, 0).run()
    A = b.arrays()
    rest = m.glm_rate_batch(np.zeros((1, 2)))[0]
    idx = np.flatnonzero(A["clutched"])
    run = [i for i in idx if np.all(A["clutched"][max(0, i - m.n_lags):i + 1])]
    assert run and np.allclose(A["rate"][run], rest, rtol=1e-5)


def _run(seed_enc=0, perturb_at=None, n=600):
    v = data.session(0)["velocity"][:n].astype(np.float64).copy()
    if perturb_at is not None:
        v[perturb_at] += 10.0
    from sim import decoders
    rng = np.random.default_rng(0)
    X = np.abs(rng.normal(0.3, 0.1, (500, 8))).astype(np.float32)
    y = rng.normal(0, 3, (500, 2)).astype(np.float32)
    dec = decoders.fit("Wiener", X, y, None, np.ones(500, bool), hyper={"n_lags": 3, "alpha": 10.0})
    return Block("decoder", toy_model(), seed_enc, hands.RecordedTrace(v), data.target_layout(0)[0], P, 1, 0,
                 decoder=dec, max_ticks=n).run().arrays()


def test_causality_end_to_end():
    """Known-answer 6: perturbing the hand velocity at tick t changes nothing earlier. (The
    encoding RNG draws are rate-dependent, so counts at and after t may change.)"""
    a, b = _run(), _run(perturb_at=300)
    for k in ("rate", "counts", "smoothed", "decoded", "cursor"):
        assert np.array_equal(a[k][:300], b[k][:300]), k
    assert not np.array_equal(a["rate"][300], b["rate"][300])


def test_determinism():
    """Known-answer 7: same seeds and the same input trace give identical logs."""
    a, b = _run(), _run()
    for k in a:
        if k not in ("compute_ms", "render_ms", "late_s"):
            assert np.array_equal(a[k], b[k]), k
    c = _run(seed_enc=1)
    assert not np.array_equal(a["counts"], c["counts"])


def test_compute_time_quick():
    """Quick version of the latency gate (the full gate is checks/latency_gate.py)."""
    a = _run(n=2000)
    assert np.percentile(a["compute_ms"], 99.9) < config.LATENCY_GATE_MS


def test_intended_position_holds_while_clutched():
    b = Block("hand", toy_model(), 0, hands.SimulatedUser(1, hand_range_cm=10.0), data.target_layout(0)[0],
              dict(config.TASK), 12, 0).run()
    A = b.arrays()
    cl = A["clutched"][1:] & A["clutched"][:-1] & ~A["reset"][1:]
    assert cl.any()
    d = np.diff(A["intended_pos"], axis=0)
    assert np.abs(d[cl]).max() < 1e-12
    # on reset ticks the intended position is logged before the recentring, the cursor after it
    unclamped = np.all(np.abs(A["cursor"]) < config.TASK["workspace_half_cm"], axis=1) & ~A["reset"]
    assert np.allclose(A["intended_pos"][unclamped], A["cursor"][unclamped], atol=1e-9)


class _BrokenDecoder:
    """Pushes the cursor to the workspace corner whatever the input."""
    kind = "broken"

    def fingerprint(self):
        return "broken"

    def reset(self):
        pass

    def step(self, x):
        return np.array([40.0, 40.0], np.float32)


def test_block_completes_scheduled_trials_whatever_the_decoder():
    """Willa 2026-11-12: outward trial count per block is set by the schedule, not by decoder
    quality; each outward trial starts with the cursor at the center (recentred, fixed delay)."""
    n = 5
    P2 = dict(config.TASK, timeout_s=2.0)
    b = Block("decoder", toy_model(), 0, hands.SimulatedUser(1, hand_range_cm=10.0), data.target_layout(0)[0],
              P2, n, 0, decoder=_BrokenDecoder()).run()
    tr = b.trials()
    A = b.arrays()
    assert b.meta["completed"] and len(tr) == n and not any(t["success"] for t in tr)
    for t in tr:
        i = int(np.flatnonzero(A["tick"] == t["onset_tick"])[0])
        assert np.allclose(A["cursor"][i - 1], 0.0)              # at the center when the target appears
        j = int(np.flatnonzero(A["tick"] == t["end_tick"])[0])
        assert A["reset"][j] and np.abs(A["cursor"][j - 1]).max() > 5.0 and np.allclose(A["cursor"][j], 0.0)
    assert len(A["tick"]) == n * (25 + 100)                       # n x (0.5 s delay + 2 s timeout)
