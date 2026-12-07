"""Amendments A2 (calibration-quality rule) and A3 (camera check in the session preflight);
decision log 1522338 (Willa 2026-11-14, post-freeze, outcome-blind)."""
import json
import subprocess

import numpy as np
import pytest

from sim import attempts, config, dryrun, protocol, runner
from sim.protocol import (CalibrationQualityAbort, calibration_quality, calibration_quality_from_log,
                          IDENTITY_SIDECAR)


# ---------------------------------------------------------------- A2: the rule
def _spans(n, length=100):
    return [(i * length, (i + 1) * length - 1) for i in range(n)]


def _tracked(n, bad, length=100, lost_per_bad=20):
    tr = np.ones(n * length, bool)
    for i in range(bad):
        tr[i * length:i * length + lost_per_bad] = False      # 20% of the trial's ticks lost
    return tr


def test_a2_threshold_is_more_than_ten_percent():
    assert calibration_quality(_tracked(60, 6), _spans(60))["pass"]          # 10.0%: passes
    q = calibration_quality(_tracked(60, 7), _spans(60))
    assert not q["pass"] and q["excluded"] == 7 and q["n_trials"] == 60
    assert protocol.CAL_EXCLUDED_FRAC == 0.10


def test_a2_uses_the_existing_trial_exclusion_rule():
    tr = np.ones(6000, bool)
    for i in range(60):                                       # exactly 10% of every trial lost: not excluded
        tr[i * 100:i * 100 + 10] = False
    assert calibration_quality(tr, _spans(60))["excluded"] == 0
    tr[0:11] = False                                          # 11%: excluded
    assert calibration_quality(tr, _spans(60))["excluded"] == 1


class _LosesTracking:
    """Wraps a simulated hand: tracking lost on 30 of every 100 ticks."""

    def __init__(self, inner):
        self.inner = inner

    def sample(self, tick, view):
        pos, v, ok, age, cl = self.inner.sample(tick, view)
        return pos, v, ok and (tick % 100) >= 30, age, cl


@pytest.fixture(scope="module")
def dry_c1(tmp_path_factory):
    out = tmp_path_factory.mktemp("a2") / "run"
    path, recs = dryrun.run(out, seed=3, sessions=["C1"])
    return path, recs[0]


def test_a2_recorded_for_a_passing_session_and_matches_the_log_reader(dry_c1):
    path, rec = dry_c1
    q = rec["calibration_quality"]
    assert q["pass"] and q["n_trials"] == 60
    assert calibration_quality_from_log(path / "sessions" / "C1") == q


def test_a2_aborts_in_session_before_any_fit(tmp_path):
    env, sched = dryrun.make_env(tmp_path / "x", "simulated-user", 4)
    inner = env.hand_factory
    env.hand_factory = lambda s, l: _LosesTracking(inner(s, l)) if l == "01_calibration" else inner(s, l)
    entry = next(e for e in sched["sessions"] if e["session"] == "C1")
    with pytest.raises(CalibrationQualityAbort, match="A2 calibration-quality rule"):
        protocol.run_session(entry, sched["trials"], env)
    d = env.out_dir / "C1"
    assert (d / "01_calibration.json").exists()
    assert not (d / "02_offline.npz").exists() and not (d / "session.json").exists()
    assert not list(d.glob("*_block_*"))
    # the runner's automatic path then records it (the attempt is not complete)
    dest = attempts.record_abort(env.out_dir, "C1", 0, "automatic: CalibrationQualityAbort: ...")
    assert attempts.next_attempt(env.out_dir, "C1") == 1 and (dest / "01_calibration.npz").exists()


def test_a2_on_the_real_c1_passes():
    d = config.ROOT / "sessions" / "C1"
    if not d.exists():
        pytest.skip("no C1 records")
    q = calibration_quality_from_log(d)
    assert q["pass"] and q["excluded"] == 0 and q["n_trials"] == 60


def test_a2_on_the_real_c2_fails():
    # 2026-12-07 (Willa; test maintenance, no analysis change): checks C2-a0, the attempt aborted under A2.
    # It used to take sessions/C2 first, which since 2026-11-18 is the completed attempt 1 (passes A2).
    d = config.ROOT / "sessions" / "_aborted" / "C2-a0"
    if not (d / "01_calibration.json").exists():
        pytest.skip("no C2-a0 records")
    q = calibration_quality_from_log(d)
    assert not q["pass"] and q["excluded"] == 13 and q["n_trials"] == 60


# ---------------------------------------------------------------- A2: completed sessions
SCHED = {"sessions": [{"session": "C1"}, {"session": "C2"}, {"session": "C3"}]}


def _completed(root, name, bad, attempt=0):
    d = root / name
    d.mkdir(parents=True)
    spans = _spans(60)
    (d / "01_calibration.json").write_text(json.dumps(
        {"meta": {}, "trials": [{"onset_tick": a, "end_tick": b} for a, b in spans], "events": []}))
    np.savez_compressed(d / "01_calibration.npz", tracked=_tracked(60, bad))
    (d / "session.json").write_text(json.dumps({"session": name, "attempt": attempt, "start": "2026-11-14T23:24:08",
                                                "end": "2026-11-14T23:53:24"}))
    (d / IDENTITY_SIDECAR).write_text("{}")
    return d


def test_completed_session_failing_a2_is_aborted_and_redone(tmp_path):
    _completed(tmp_path, "C1", 0)
    _completed(tmp_path, "C2", 13)
    dest = runner.abort_completed_under_a2(tmp_path, SCHED, "C2")
    assert dest == tmp_path / "_aborted" / "C2-a0" and not (tmp_path / "C2").exists()
    rec = json.loads((dest / "abort.json").read_text())
    assert rec["completed_before_abort"] and rec["aborted_under"] == "A2"
    assert rec["calibration_quality"]["excluded"] == 13 and "A2" in rec["reason"]
    assert (dest / "session.json").exists() and (dest / "01_calibration.npz").exists()      # data kept
    assert attempts.next_attempt(tmp_path, "C2") == 1
    done = runner.completed_sessions(tmp_path)
    assert [r["session"] for r in done] == ["C1"]
    assert runner.next_entry(SCHED, done)["session"] == "C2"


def test_completed_session_passing_a2_is_refused(tmp_path):
    _completed(tmp_path, "C1", 6)
    with pytest.raises(SystemExit, match="passes A2"):
        runner.abort_completed_under_a2(tmp_path, SCHED, "C1")
    assert (tmp_path / "C1" / "session.json").exists()


def test_a2_after_the_fact_refused_once_a_later_session_is_complete(tmp_path):
    _completed(tmp_path, "C2", 13)
    _completed(tmp_path, "C3", 0)
    with pytest.raises(SystemExit, match="later sessions are complete"):
        runner.abort_completed_under_a2(tmp_path, SCHED, "C2")


def test_a2_after_the_fact_needs_a_completed_session(tmp_path):
    d = _completed(tmp_path, "C2", 13)
    (d / "session.json").write_text(json.dumps({"session": "C2"}))
    with pytest.raises(SystemExit, match="not a completed session"):
        runner.abort_completed_under_a2(tmp_path, SCHED, "C2")


def test_plain_abort_still_refuses_completed_sessions(tmp_path):
    _completed(tmp_path, "C2", 13)
    with pytest.raises(RuntimeError, match="completed"):
        attempts.record_abort(tmp_path, "C2", 0, "oops")


def test_sealed_sidecar_in_an_aborted_attempt_is_committed_after_unblinding():
    # 2026-12-07 (Willa, publication prep): was test_sealed_sidecar_in_an_aborted_attempt_is_gitignored.
    # Before unblinding both paths were gitignored; after unblinding (2026-12-07 02:03:27 -0500) the
    # sidecars, aborted attempts included, were committed (23b80ea). Both must now be tracked and not ignored.
    for p in (f"sessions/C2/{IDENTITY_SIDECAR}", f"sessions/_aborted/C2-a0/{IDENTITY_SIDECAR}"):
        r = subprocess.run(["git", "check-ignore", "--no-index", "-q", p], cwd=config.ROOT)
        assert r.returncode == 1, p
        r = subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=config.ROOT, capture_output=True)
        assert r.returncode == 0, p


# ---------------------------------------------------------------- A3
class _FakeTime:
    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s


class _FakeTracker:
    def __init__(self, ft, fps, lost_every=None):
        self.ft, self.fps, self.lost_every, self.n = ft, fps, lost_every, 0

    def alive(self):
        return True

    def error(self):
        return None

    def latest(self):
        self.n += 1
        ok = not (self.lost_every and self.n % self.lost_every == 0)
        return int(self.ft.t * self.fps), self.ft.t, (0.5, 0.5), ok, False


def _check(fps, lost_every=None):
    ft = _FakeTime()
    return runner.camera_preflight(None, _FakeTracker(ft, fps, lost_every), clock=ft.clock, sleep=ft.sleep)


def test_a3_passes_a_good_camera():
    res = _check(30)
    assert res["pass"] and 29 <= res["fps"] <= 31 and res["tracking_lost_frac"] == 0
    assert 495 <= res["polls"] <= 505 and res["seconds"] >= 10


def test_a3_refuses_low_frame_rate():
    with pytest.raises(SystemExit, match="camera check failed"):
        _check(20)


def test_a3_refuses_tracking_loss_of_one_percent_or_more():
    with pytest.raises(SystemExit, match="camera check failed"):
        _check(30, lost_every=50)                 # 2% of polls


def test_a3_thresholds():
    assert runner.camera_preflight_result([True] * 990 + [False] * 9, 300, 10.0)["pass"]    # 0.9%
    assert not runner.camera_preflight_result([True] * 99 + [False], 300, 10.0)["pass"]      # 1.0%
    assert not runner.camera_preflight_result([True] * 500, 249, 10.0)["pass"]               # 24.9 fps
    assert runner.camera_preflight_result([True] * 500, 250, 10.0)["pass"]                   # 25 fps


def test_a3_runs_in_the_session_preflight_before_the_latency_selftest():
    import inspect
    src = inspect.getsource(runner.cmd_session)
    assert src.index("camera_preflight(") < src.index("latency_selftest(")
    assert 'rec["camera_preflight"] = cam' in src


def test_a3_runs_in_the_practice_before_any_block_is_written():
    import inspect
    src = inspect.getsource(runner.cmd_practice)
    assert src.index("setup_camera(") < src.index("camera_preflight(") < src.index("practice.run(")
    assert src.index("camera_preflight(") < src.index("def make_block")
    assert 'rec["camera_preflight"] = cam' in src

