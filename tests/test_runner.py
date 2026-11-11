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


def test_session_refused_until_freeze():
    assert config.FREEZE_COMMIT is None
    with pytest.raises(SystemExit, match="not frozen"):
        runner.check_git()


def test_next_entry_in_order():
    sched = {"sessions": [{"session": "C1"}, {"session": "C2"}, {"session": "S1"}]}
    assert runner.next_entry(sched, [])["session"] == "C1"
    assert runner.next_entry(sched, [{"session": "C1"}])["session"] == "C2"
    with pytest.raises(SystemExit):
        runner.next_entry(sched, [{"session": s} for s in ("C1", "C2", "S1")])
