"""Protocol through the dry-run path: fixed decoder stored once in S1 and reused unchanged;
logs carry codes, never conditions."""
import json
import pickle

import pytest

from sim import dryrun


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("dr") / "run"
    path, recs = dryrun.run(out, seed=11, sessions=["S1", "S2"])
    return path, {r["session"]: r for r in recs}


def test_fixed_decoder_reused(run):
    path, recs = run
    assert recs["S1"]["fixed_fingerprint"] == recs["S1"]["adaptive_fingerprint"]
    assert recs["S2"]["fixed_fingerprint"] == recs["S1"]["fixed_fingerprint"]
    assert recs["S2"]["adaptive_fingerprint"] != recs["S1"]["adaptive_fingerprint"]
    st = pickle.loads((path / "fixed_decoder.pkl").read_bytes())
    assert st["session"] == "S1"


def test_logs_blinded(run):
    path, _ = run
    for p in (path / "sessions").rglob("*.json"):
        text = p.read_text()
        assert '"fixed"' not in text.replace('"fixed_fingerprint"', "") and '"adaptive"' not in text


def test_second_s1_refused(run, tmp_path):
    from sim.protocol import run_session
    path, _ = run
    env, sched = dryrun.make_env(tmp_path / "again", "simulated-user", 11)
    env.fixed_store = path / "fixed_decoder.pkl"
    with pytest.raises(FileExistsError):
        run_session(next(e for e in sched["sessions"] if e["session"] == "S1"), sched["trials"], env)


def test_block_sequence(run):
    path, _ = run
    from sim.protocol import IDENTITY_SIDECAR          # amendment A1: the sealed sidecar is not a block
    names = sorted(p.stem for p in (path / "sessions" / "S1").glob("*.json")
                   if p.stem != "session" and p.name != IDENTITY_SIDECAR)
    assert names[0] == "00_practice" and names[1] == "01_calibration" and len(names) == 6


def test_session_length_recorded_and_all_scheduled_trials_run(run):
    """Willa 2026-11-12: sessions always complete all scheduled trials (30 min is a planning target);
    session.json records the actual length."""
    from sim import config
    path, recs = run
    for name, r in recs.items():
        rec = json.loads((path / "sessions" / name / "session.json").read_text())
        assert rec["wall_minutes"] > 0 and rec["rest_minutes"] >= 0
        assert abs(rec["block_minutes"] - sum(b["n_ticks"] for b in rec["blocks"]) * config.BIN / 60) < 1e-9
        assert rec["over_planning_target"] == (rec["wall_minutes"] > config.SESSION_PLANNING_TARGET_MIN)
        for b in rec["blocks"]:
            assert b["completed"]
            if "code" in b:
                trials = json.loads((path / "sessions" / name / f"{b['label']}.json").read_text())["trials"]
                assert len(trials) == config.TRIALS_PER_BLOCK["h11a_block"]
