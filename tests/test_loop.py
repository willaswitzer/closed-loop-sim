import numpy as np
import pytest

from sim import config, data, hands
from sim.encoding import EncodingModel
from sim.loop import Block

P = dict(config.TASK, timeout_s=1e9)
TIMING = ("t_hand_ms", "t_enc_ms", "t_decoder_ms", "t_task_ms", "t_overhead_ms", "gc_ms", "gc_n", "gc_gen",
          "t_since_start_s")                                  # wall-clock: not deterministic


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
    dec = decoders.fit("Wiener", X, y, None, np.ones(500, bool), hyper={"n_lags": 3, "alpha": 10.0}, clutched=np.zeros(500, bool))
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
        if k not in ("compute_ms", "render_ms", "late_s") + TIMING:
            assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k   # hand_scale is NaN without a camera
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


# ---- re-anchoring at every recentre (Willa 2026-11-12)

@pytest.fixture(scope="module")
def day0_blocks():
    from sim import build_encoding, decoders
    enc = build_encoding.load_for_day(0)
    tg, dist = data.target_layout(0)
    P0 = dict(config.TASK, target_distance_cm=dist)
    cal = Block("hand", enc, 1, hands.SimulatedUser(1, hand_range_cm=10.0), tg, P0, 60, 1).run()
    A = cal.arrays()
    dec = decoders.fit("Kalman", A["smoothed"], A["hand_vel"].astype(np.float32), A["hand_pos"],
                       np.ones(len(A["tick"]), bool), clutched=A["clutched"].astype(bool))
    d = Block("decoder", enc, 2, hands.SimulatedUser(2, hand_range_cm=10.0), tg, P0, 40, 2, decoder=dec).run()
    o = Block("oracle", enc, 1, hands.SimulatedUser(1, hand_range_cm=10.0), tg, P0, 60, 1).run()
    hd = Block("hand", enc, 1, hands.SimulatedUser(1, hand_range_cm=10.0), tg, P0, 60, 1, task_rule="delay").run()
    return enc, cal, d, o, hd


def test_intended_position_resets_at_every_recentre(day0_blocks):
    """At every reset tick the origin is re-anchored: the next tick's intended position is the
    hand's displacement over that one tick (decoder mode, with clutching)."""
    _, _, d, _, _ = day0_blocks
    A = d.arrays()
    assert A["clutched"].any()
    j = np.flatnonzero(A["reset"][:-1])
    j = j[~A["clutched"][j + 1]]
    assert len(j) > 100
    assert np.allclose(A["intended_pos"][j + 1], A["hand_pos"][j + 1] - A["hand_pos"][j], atol=1e-9)


def test_perfect_decoder_position_term_matches_hand_mode_same_rule(day0_blocks):
    """Under the same task rule, a perfect decoder (oracle mode) gives the position term the same
    distribution of inputs as hand mode: re-anchoring makes the modes equivalent. Quantiles of
    clip(p)/POS_SCALE within 0.05 feature units. (Across the two rules, calibration's
    center-hold blocks vs decoder blocks, they differ by design: Willa 2026-11-12.)"""
    from sim.encoding import POS_SCALE
    enc, _, _, o, hd = day0_blocks
    f = lambda b: np.clip(b.arrays()["intended_pos"], -enc.pos_clip, enc.pos_clip) / POS_SCALE
    q = [1, 5, 25, 50, 75, 95, 99]
    assert np.abs(np.percentile(f(o), q, axis=0) - np.percentile(f(hd), q, axis=0)).max() < 0.05


def test_position_input_stays_in_fit_range_in_failing_trials():
    """Willa 2026-11-12: within-trial excursions are accepted; the position term's clipped input
    (what the simulator actually uses) stays within the encoding model's fit range in decoder
    mode, including long failing trials with clutching, and saturates at its edge there."""
    from sim import build_encoding
    from sim.encoding import POS_SCALE, lead
    enc = build_encoding.load_for_day(0)
    assert "pos" in enc.terms
    s0 = data.session(0)
    train, _, _ = data.splits(0)
    fit_in = np.clip(lead(s0["position"].astype(np.float64), enc.tau)[train], -enc.pos_clip, enc.pos_clip) / POS_SCALE
    lo, hi = fit_in.min(0), fit_in.max(0)
    tg, dist = data.target_layout(0)
    P0 = dict(config.TASK, target_distance_cm=dist)
    b = Block("decoder", enc, 3, hands.SimulatedUser(3), tg, P0, 6, 3, decoder=_BrokenDecoder())
    seen, step = [], b.enc.step

    def rec(v, p=None):
        out = step(v, p)
        seen.append(b.enc.phi[-2:].copy())
        return out
    b.enc.step = rec
    b.run()
    A, tr = b.arrays(), b.trials()
    ph = np.array(seen)
    assert len(tr) == 6 and not any(t["success"] for t in tr) and A["clutched"].any()
    assert np.abs(A["intended_pos"]).max() > enc.pos_clip                   # the raw position does leave the range
    assert np.all(ph >= lo - 1e-12) and np.all(ph <= hi + 1e-12)            # the term's input never does
    assert np.isclose(np.abs(ph).max(), enc.pos_clip / POS_SCALE)          # it saturates at the edge



# ---- calibration rule vs decoder rule; clutched bins never fitted (Willa 2026-11-12)

def test_calibration_blocks_have_return_trials_and_center_holds_decoder_blocks_do_not():
    tg, dist = data.target_layout(0)
    P0 = dict(config.TASK, target_distance_cm=dist)
    hand = Block("hand", toy_model(), 0, hands.SimulatedUser(1, hand_range_cm=10.0), tg, P0, 6, 0)
    assert hand.task.rule == "center_hold"
    hand.run()
    ev = [e[1] for e in hand.task.events]
    A = hand.arrays()
    hold = int(round(P0["center_hold_s"] / config.BIN))
    for t in hand.trials():                                     # each reach began after a center hold
        i = int(np.flatnonzero(A["tick"] == t["onset_tick"])[0])
        c = A["cursor"][i - hold:i]
        assert np.all(np.hypot(c[:, 0], c[:, 1]) <= P0["center_radius_cm"] + 1e-9)
    ends = [t["end_tick"] for t in hand.trials()]
    assert not any(A["reset"][np.isin(A["tick"], ends)])        # no recentre after an outward trial
    assert "center_on" in ev and "delay_on" not in ev           # return trials
    for mode, kw in (("decoder", {"decoder": _BrokenDecoder()}), ("oracle", {})):
        b = Block(mode, toy_model(), 0, hands.SimulatedUser(1, hand_range_cm=10.0), tg, dict(P0, timeout_s=2.0), 4, 0, **kw)
        assert b.task.rule == "delay"
        b.run()
        ev = [e[1] for e in b.task.events]
        assert "center_on" not in ev and "delay_on" in ev and "center_timeout_reset" not in ev


def test_clutched_bins_never_enter_a_fit(monkeypatch):
    """Fail if a clutched bin reaches any fitted decoder's training, early-stopping or
    calibration-mean bins, at every call path (decoders.fit requires the mask)."""
    from sim import decoders
    rng = np.random.default_rng(0)
    T, C = 3000, 6
    X = np.abs(rng.normal(0.4, 0.1, (T, C))).astype(np.float32)
    y = rng.normal(0, 5, (T, 2)).astype(np.float32)
    cl = np.zeros(T, bool)
    cl[500:700] = cl[2500:2600] = True
    X[cl] = 50.0                                                # poison: would move any mean it entered
    with pytest.raises(TypeError):
        decoders.fit("Kalman", X, y, np.cumsum(y, 0) * 0.02, np.ones(T, bool))      # no mask: refused
    seen = {}
    for kind, cls in (("Wiener", decoders.WienerDecoder), ("Kalman", decoders.KalmanDecoder), ("GRU", decoders.GRUDecoder)):
        orig = cls.fit

        def spy(self, Xk, yk, mask, *a, _k=kind, _o=orig, **kw):
            seen[_k] = (np.asarray(mask, bool).copy(), a[0] if (a and _k == "GRU") else kw.get("val_mask"))
            return _o(self, Xk, yk, mask, *a, **kw)
        monkeypatch.setattr(cls, "fit", spy)
    val = np.zeros(T, bool)
    val[2400:] = True
    for kind, h in (("Wiener", {"n_lags": 3, "alpha": 10.0}), ("Kalman", {"lag": 0, "q_scale": 1.0, "r_shrink": 0.5, "state": "vel"}),
                    ("GRU", {"hidden": 8, "seed": 1, "max_epochs": 1})):
        d = decoders.fit(kind, X, y, np.cumsum(y, 0) * 0.02, ~val, val if kind == "GRU" else None, hyper=h, clutched=cl)
        m, v = seen[kind]
        assert not (m & cl).any(), kind
        if v is not None:
            assert not (np.asarray(v, bool) & cl).any(), kind
        assert d.cal_mean.max() < 5.0, kind                     # the poisoned bins never entered the mean



def test_per_tick_timing_fields_present_and_gc_attributed():
    """Willa 2026-11-12 (recording only): every block logs per-tick component timing and GC
    events; the components plus overhead account for compute; a collection forced inside the
    hand sample of tick 40 is logged at tick 40 with its generation."""
    import gc

    class GCTrace(hands.RecordedTrace):
        def sample(self, tick, view):
            if tick == 40:
                gc.collect(2)
            return super().sample(tick, view)
    v = data.session(0)["velocity"][:300].astype(np.float64)
    b = Block("oracle", toy_model(), 0, GCTrace(v), data.target_layout(0)[0], P, 1, 0, max_ticks=300).run()
    A = b.arrays()
    for k in TIMING:
        assert k in A and len(A[k]) == len(A["tick"]) == 300, k
    assert A["gc_n"][40] >= 1 and A["gc_gen"][40] == 2 and A["gc_ms"][40] > 0
    assert A["t_hand_ms"][40] >= A["gc_ms"][40] * 0.9                    # the collection ran inside the hand sample
    parts = A["t_hand_ms"] + A["t_enc_ms"] + A["t_decoder_ms"] + A["t_task_ms"]
    assert np.all(parts <= A["compute_ms"] + 1e-3)
    assert np.all(np.diff(A["t_since_start_s"]) >= 0)
    assert gc.callbacks == [] or all(getattr(c, "__name__", "") != "_gc_cb" for c in gc.callbacks)   # removed after run
