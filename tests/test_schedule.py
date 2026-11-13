import hashlib
import json

import pytest

from sim import schedule


def test_structure(tmp_path):
    sch = schedule.write(tmp_path, seed=7)
    names = [s["session"] for s in sch["sessions"]]
    assert names == ["C1", "C2"] + [f"S{i}" for i in range(1, 9)]
    days = [s["day"] for s in sch["sessions"]]
    assert days[:3] == [0, 0, 0] and days[-1] == 0
    assert sorted(days[3:9]) == sorted(schedule.ENDPOINT_DAYS) == [0, 0, 0] + [schedule.config.H11A_LATE_DAY] * 3   # endpoint design
    assert days[2] == 0                                                 # S1 on day 0, first
    key = json.loads((tmp_path / "key-sealed.json").read_text())["key"]
    firsts = []
    for s in sch["sessions"][:2]:
        b = s["blocks"]
        assert b == [b[0], b[1], b[2], b[2], b[1], b[0]]
        assert sorted(key[s["session"]].values()) == sorted(schedule.DECODERS)
        firsts.append(key[s["session"]][b[0]])
    assert firsts[0] != firsts[1]
    patterns = []
    for s in sch["sessions"][2:]:
        b = s["blocks"]
        assert b[0] == b[3] and b[1] == b[2] and b[0] != b[1]
        assert sorted(key[s["session"]].values()) == ["adaptive", "fixed"]
        patterns.append(key[s["session"]][b[0]])
    assert all(p != q for p, q in zip(patterns, patterns[1:]))      # ABBA / BAAB alternate
    assert "fixed" not in json.dumps(sch) and "adaptive" not in json.dumps(sch)


def test_key_hash_checked(tmp_path):
    sch = schedule.write(tmp_path, seed=1)
    code = sch["sessions"][2]["blocks"][0]
    assert schedule.condition_of("S1", code, tmp_path) in ("fixed", "adaptive")
    (tmp_path / "key-sealed.json").write_text("{}")
    with pytest.raises(RuntimeError):
        schedule.condition_of("S1", code, tmp_path)


def test_generated_once(tmp_path):
    schedule.write(tmp_path, seed=1)
    with pytest.raises(FileExistsError):
        schedule.write(tmp_path, seed=2)


def test_seeded_reproducible():
    a, ka = schedule.make(5)
    b, kb = schedule.make(5)
    assert a == b and ka == kb


def test_trial_counts_come_from_the_committed_config(tmp_path, monkeypatch):
    """Willa 2026-11-12: config.TRIALS_PER_BLOCK is the one source (H11a 24, H11b 32); no override."""
    import inspect
    assert schedule.config.TRIALS_PER_BLOCK == {"practice": 16, "calibration": 60, "h11a_block": 24, "h11b_block": 32}
    sch = schedule.write(tmp_path, seed=3)
    assert sch["trials"] == schedule.config.TRIALS_PER_BLOCK
    assert "trials" not in inspect.signature(schedule.make).parameters
    assert "trials" not in inspect.signature(schedule.write).parameters
    monkeypatch.setitem(schedule.config.TRIALS_PER_BLOCK, "h11b_block", 40)   # follows the config value
    assert schedule.make(3)[0]["trials"]["h11b_block"] == 40


def test_h11b_sessions_use_day0_only():
    """Willa 2026-11-12: H11b (C1, C2) must not use any late-day model."""
    for seed in range(20):
        s, _ = schedule.make(seed)
        h11b = [e for e in s["sessions"] if e["kind"] == "h11b"]
        assert [e["session"] for e in h11b] == ["C1", "C2"] and all(e["day"] == 0 for e in h11b)
