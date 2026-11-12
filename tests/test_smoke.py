"""The smoke test (Willa 2026-11-12): output under smoke/, refused by the analysis, never shows
a task outcome."""
import types

import numpy as np
import pytest

from sim import config, data, hands, smoke
from sim.loop import Block
from tests.test_loop import toy_model

OUTCOME_WORDS = ("success", "acq", "acquisition", "path_eff", "bits", "median_t", "hand_control", "timeout")


def _walk(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield prefix + str(k)
            yield from _walk(v, prefix + str(k) + ".")
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v, prefix)


def test_usability_record_has_no_task_outcome():
    v = data.session(0)["velocity"][:3000].astype(np.float64)
    tg, dist = data.target_layout(0)
    b = Block("hand", toy_model(), 0, hands.RecordedTrace(v), tg, dict(config.TASK, target_distance_cm=dist), 4, 0,
              max_ticks=3000).run()
    rec = smoke.safety_only(b, toy_model())
    keys = [k.lower() for k in _walk(rec)]
    assert "stalls" in rec and "tracking_lost_frac" in rec
    assert not [k for k in keys if any(w in k for w in OUTCOME_WORDS)], keys


def test_run_dir_under_smoke_and_decoder_needs_hand(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "SMOKE", tmp_path / "smoke")
    with pytest.raises(SystemExit, match="start with --step camera"):
        smoke.run_dir()
    d = smoke.run_dir(new=True)
    assert d.parent.name == "smoke" and (d / "README.txt").read_text().startswith("Smoke test")
    assert smoke.run_dir() == d
    with pytest.raises(SystemExit, match="run --step hand first"):
        smoke.step_decoder(types.SimpleNamespace(camera=0, window=True), d)
