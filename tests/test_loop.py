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
    b = Block("oracle", toy_model(), 0, hands.RecordedTrace(v), data.target_layout(0)[0], P, 1, 0,
              max_ticks=30_000).run()
    A = b.arrays()
    assert len(A["tick"]) == 30_000
    err = (A["cursor"] - A["cursor"][0]) - (A["hand_pos"] - A["hand_pos"][0])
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
    unclamped = np.all(np.abs(A["cursor"]) < config.TASK["workspace_half_cm"], axis=1)
    assert np.allclose(A["intended_pos"][unclamped], A["cursor"][unclamped], atol=1e-9)


def test_outward_timeout_resets_cursor_in_the_loop():
    """Willa 2026-11-12: the loop moves the cursor to the center on the timeout tick (hand mode
    here; decoder and oracle modes share the same reset path)."""
    v = np.zeros((600, 2))
    v[50:100] = 30.0                                         # out to the workspace corner, then still
    P2 = dict(config.TASK, timeout_s=2.0)
    a = Block("hand", toy_model(), 0, hands.RecordedTrace(v), data.target_layout(0)[0], P2, 2, 0,
              max_ticks=600).run()
    tr0 = a.trials()[0]
    A = a.arrays()
    i = int(np.flatnonzero(A["tick"] == tr0["end_tick"])[0])
    assert not tr0["success"] and A["reset"][i] and np.allclose(A["cursor"][i], 0.0)
    assert np.abs(A["cursor"][i - 1]).max() > 5.0             # it was far out before the reset
    assert len(a.trials()) == 2                              # the next trial started without a timed return
