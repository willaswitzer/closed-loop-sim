"""Pre-S1 practice (Willa 2026-11-11): hand-control blocks until the median acquisition time
changes by < 5% between the last two blocks, capped at 6; done once; S1 refuses without it."""
import json

import pytest

from sim import practice
from sim.task import Trial


def test_rule():
    assert practice.rule([1.4]) == (False, None)
    assert practice.rule([1.4, 1.2])[0] is False                  # 14% change
    done, why = practice.rule([1.4, 1.2, 1.15])                   # 4.2%
    assert done and why.startswith("converged")
    assert practice.rule([1.0, 1.05])[0] is False                 # exactly 5% is not < 5%
    done, why = practice.rule([2.0, 1.6, 1.3, 1.1, 0.95, 0.85])
    assert done and why.startswith("cap")
    assert practice.TRIALS == 16 and practice.MAX_BLOCKS == 6 and practice.TOL == 0.05


def _block(acq_ticks):
    trials = [Trial(i, 0, (7.8, 0), 100 * i, (0, 0), [100 * i + a], True, 100 * i + a + 25, 100 * i + a)
              for i, a in enumerate(acq_ticks)]
    return "hand", trials, 10.0


def test_run_stops_on_rule_and_once_only(tmp_path):
    medians = [70, 60, 58]                                         # ticks: 1.4, 1.2, 1.16 s
    rec = practice.run(tmp_path, lambda i: _block([medians[i]] * 16), log=lambda m: None)
    assert len(rec["blocks"]) == 3 and rec["done"] and rec["reason"].startswith("converged")
    with pytest.raises(SystemExit, match="done once"):
        practice.run(tmp_path, lambda i: _block([50] * 16), log=lambda m: None)
    practice.check_done(tmp_path)


def test_decoder_blocks_refused_and_s1_needs_practice(tmp_path):
    with pytest.raises(SystemExit, match="pre-S1 practice"):
        practice.check_done(tmp_path)
    with pytest.raises((RuntimeError, PermissionError)):
        practice.run(tmp_path, lambda i: ("decoder", [], 10.0), log=lambda m: None)
    with pytest.raises(SystemExit, match="pre-S1 practice"):
        practice.check_done(tmp_path)


def test_restart_keeps_stopped_logs(tmp_path):
    d = tmp_path / practice.DIRNAME
    d.mkdir()
    (d / "practice_01.json").write_text("{}")
    practice.run(tmp_path, lambda i: _block([60] * 16), log=lambda m: None)
    kept = list(d.glob("stopped-*/practice_01.json"))
    assert len(kept) == 1 and json.loads((d / "practice.json").read_text())["done"]
