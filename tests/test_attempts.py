"""Aborted sessions and redos (design §5.5; Willa 2026-11-11): reason logged first, seeds =
schedule seeds + attempt index, at most 2 redos."""
import json
import pickle

import numpy as np
import pytest

from sim import attempts, protocol, runner, schedule

SEEDS = {"practice": 10, "calibration": 20, "fit": 30, "blocks": [40, 41, 42, 43], "tasks": [50, 51, 52, 53, 54, 55]}


def test_seed_derivation_is_base_plus_attempt():
    assert attempts.seeds_for_attempt(SEEDS, 0) == SEEDS
    s2 = attempts.seeds_for_attempt(SEEDS, 2)
    assert s2 == {"practice": 12, "calibration": 22, "fit": 32, "blocks": [42, 43, 44, 45],
                  "tasks": [52, 53, 54, 55, 56, 57]}
    assert attempts.seeds_for_attempt(SEEDS, 2) == s2                    # deterministic
    sched, _ = schedule.make(seed=5)
    e = sched["sessions"][3]
    s1 = attempts.seeds_for_attempt(e["seeds"], 1)
    assert s1["fit"] == e["seeds"]["fit"] + 1 and s1["blocks"] == [b + 1 for b in e["seeds"]["blocks"]]


def _attempt_dir(root, name="S3"):
    d = root / name
    d.mkdir(parents=True)
    (d / "00_practice.json").write_text("{}")
    return d


def test_redo_cap_two(tmp_path):
    for a in range(3):
        assert attempts.next_attempt(tmp_path, "S3") == a
        _attempt_dir(tmp_path)
        attempts.record_abort(tmp_path, "S3", a, f"reason {a}")
    with pytest.raises(SystemExit, match="at most 2 redos"):
        attempts.next_attempt(tmp_path, "S3")
    assert attempts.next_attempt(tmp_path, "S4") == 0                     # per session
    assert [r["reason"] for r in attempts.aborted_attempts(tmp_path, "S3")] == ["reason 0", "reason 1", "reason 2"]


def test_abort_writes_reason_then_moves(tmp_path):
    _attempt_dir(tmp_path)
    with pytest.raises(ValueError, match="needs a reason"):
        attempts.record_abort(tmp_path, "S3", 0, "  ")
    dest = attempts.record_abort(tmp_path, "S3", 0, "fatigue")
    assert not (tmp_path / "S3").exists() and dest == tmp_path / "_aborted" / "S3-a0"
    rec = json.loads((dest / "abort.json").read_text())
    assert rec["reason"] == "fatigue" and rec["attempt"] == 0 and rec["files_in_attempt"] == ["00_practice.json"]


def test_completed_session_cannot_be_aborted(tmp_path):
    d = _attempt_dir(tmp_path)
    (d / "session.json").write_text(json.dumps({"end": "2026-11-12T10:25:00"}))
    with pytest.raises(RuntimeError, match="completed"):
        attempts.record_abort(tmp_path, "S3", 0, "oops")


def test_aborted_s1_takes_its_fixed_decoder_along(tmp_path):
    _attempt_dir(tmp_path, "S1")
    store = tmp_path / "fixed_decoder.pkl"
    store.write_bytes(pickle.dumps({"session": "S1"}))
    dest = attempts.record_abort(tmp_path, "S1", 0, "crash", store)
    assert not store.exists() and (dest / "fixed_decoder.pkl").exists()
    assert json.loads((dest / "abort.json").read_text())["moved_fixed_decoder"] is True


def test_runner_refuses_leftover_attempt(tmp_path):
    _attempt_dir(tmp_path)
    with pytest.raises(SystemExit, match="unfinished attempt"):
        runner.check_no_leftover(tmp_path, "S3")
    runner.check_no_leftover(tmp_path, "S4")


class _QuitBlock:
    seeds = []

    def __init__(self, mode, enc, enc_seed, hand, targets, params, n, task_seed, **kw):
        _QuitBlock.seeds.append((enc_seed, task_seed))
        self.rows = {"compute_ms": [1.0], "late_s": [0.0]}
        self.meta = {"completed": False, "n_ticks": 1, "aborted": "quit key"}

    def run(self):
        return self


class _Enc:
    def fingerprint(self):
        return "enc"


def test_quit_key_aborts_the_session_with_attempt_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "Block", _QuitBlock)
    monkeypatch.setattr(protocol.logio, "save_block", lambda *a, **k: None)
    env = protocol.Env(lambda d: _Enc(), lambda s, l: None, tmp_path, tmp_path / "fixed.pkl", None, [], {},
                       lambda: None, log=lambda m: None)
    entry = {"session": "S3", "day": 14, "kind": "h11a", "seeds": SEEDS, "blocks": ["AB", "CD", "CD", "AB"]}
    _QuitBlock.seeds = []
    with pytest.raises(protocol.SessionAborted, match="quit key"):
        protocol.run_session(entry, {"practice": 16}, env, attempt=1)
    assert _QuitBlock.seeds == [(SEEDS["practice"] + 1, SEEDS["tasks"][0] + 1)]
    dest = attempts.record_abort(tmp_path, "S3", 1, "automatic: SessionAborted: quit key")
    assert (dest / "abort.json").exists()
