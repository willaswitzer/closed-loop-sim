from datetime import datetime, timedelta

import pytest

from sim import config, runner


def rec(name, start, end):
    return {"session": name, "start": start.isoformat(), "end": end.isoformat()}


def test_calendar_gap_and_daily_cap():
    now = datetime(2026, 11, 14, 18, 0)
    runner.check_calendar([], now)
    runner.check_calendar([rec("C1", now - timedelta(hours=3), now - timedelta(hours=2, minutes=30))], now)
    with pytest.raises(SystemExit, match="2 h"):
        runner.check_calendar([rec("C1", now - timedelta(hours=2), now - timedelta(hours=1, minutes=40))], now)
    two = [rec("C1", now.replace(hour=8), now.replace(hour=8, minute=25)),
           rec("C2", now.replace(hour=11), now.replace(hour=11, minute=25))]
    with pytest.raises(SystemExit, match="per calendar day"):
        runner.check_calendar(two, now)
    runner.check_calendar(two, now + timedelta(days=1, hours=-10))


def test_session_refused_until_freeze(monkeypatch):
    monkeypatch.setattr(config, "FREEZE_COMMIT", None)       # spec frozen 2026-11-13: test the refusal itself
    with pytest.raises(SystemExit, match="not frozen"):
        runner.check_git()


def test_next_entry_in_order():
    sched = {"sessions": [{"session": "C1"}, {"session": "C2"}, {"session": "S1"}]}
    assert runner.next_entry(sched, [])["session"] == "C1"
    assert runner.next_entry(sched, [{"session": "C1"}])["session"] == "C2"
    with pytest.raises(SystemExit):
        runner.next_entry(sched, [{"session": s} for s in ("C1", "C2", "S1")])


# ---- the timing self-test's wait (Willa 2026-11-12: usability fix; measurement unchanged)

def _selftest_env():
    import os
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import numpy as np
    from sim import config, data, hands
    from sim.display import Renderer
    from tests.test_loop import toy_model
    v = data.session(0)["velocity"][:2000].astype(np.float64)
    tg, dist = data.target_layout(0)
    return toy_model(), v, tg, dict(config.TASK, target_distance_cm=dist), Renderer(14.0, fullscreen=False, size=(200, 200)), hands


def test_selftest_discards_keys_pressed_during_the_wait_and_keeps_responding():
    """SPACE pressed during the wait (fit and ticks) never reaches the next screen; the window is
    serviced on every self-test tick."""
    import pygame
    from sim import runner
    enc, v, tg, P, r, hands = _selftest_env()
    calls = {"n": 0}
    real = r.events

    def counting():
        calls["n"] += 1
        return real()
    r.events = counting

    class Hand(hands.RecordedTrace):
        def sample(self, tick, view):
            if tick in (5, 250):
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
            return super().sample(tick, view)
    try:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))      # pressed during the fit
        res = runner.latency_selftest(enc, Hand(v), tg, P, n_ticks=500, renderer=r)
        assert "pass" in res
        assert pygame.event.get() == []                       # nothing left for the next screen
        assert calls["n"] >= 500                              # events processed on every tick (and during the fit)
    finally:
        r.close()


def test_selftest_abort_key_during_the_wait_aborts_at_once():
    import pygame
    import pytest
    from sim import runner
    enc, v, tg, P, r, hands = _selftest_env()
    seen = {"last": -1}

    class Hand(hands.RecordedTrace):
        def sample(self, tick, view):
            seen["last"] = tick
            if tick == 100:
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
            return super().sample(tick, view)
    try:
        with pytest.raises(runner.SelfTestAborted, match="aborted during the timing self-test: quit key"):
            runner.latency_selftest(enc, Hand(v), tg, P, n_ticks=500, renderer=r)
        assert seen["last"] == 100                            # stopped on the tick the key arrived
        pygame.event.post(pygame.event.Event(pygame.QUIT))   # a window-quit during the fit: aborted too
        with pytest.raises(runner.SelfTestAborted, match="Esc or window quit"):
            runner.latency_selftest(enc, Hand(v), tg, P, n_ticks=500, renderer=r)
    finally:
        r.close()


def test_paths_to_commit_include_s1_fixed_decoder():
    """Decision log 769194c: S1's fixed decoder is committed with S1, or the tree stays dirty and S2 is refused."""
    assert runner.paths_to_commit("S1") == ["sessions/S1", "sessions/fixed_decoder.pkl"]
    assert runner.paths_to_commit("S2") == ["sessions/S2"] and runner.paths_to_commit("C2") == ["sessions/C2"]
    assert runner.SESSIONS / "fixed_decoder.pkl" == config.ROOT / runner.paths_to_commit("S1")[1]
