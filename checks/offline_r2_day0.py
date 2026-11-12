"""Day-0 fresh-block offline R² of the fixed velocity Kalman under the current default task rules
(Willa 2026-11-12), INFORMATION ONLY. Fit as checks/effect_update.py's fixed decoder (60-trial
hand-mode calibration block, seed SEED_BASE + 1, clutched bins excluded); scored, normalized as
online, on the last 25% of a FRESH calibration block (seed SEED_BASE + 5). Reference values:
0.527 under the old rule, 0.311 under the fixed-delay calibration. Stop rule: below 0.48, stop
and report. Output: checks/offline_r2_day0.json.

    python checks/offline_r2_day0.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import build_encoding, config, data, decoders, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "offline_r2_day0.json"
STOP_BELOW = 0.48


def main():
    guards.install_write_guard()
    head, dirty = logio.git_state()
    spec = importlib.util.spec_from_file_location("eu", config.ROOT / "checks" / "effect_update.py")
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    enc0 = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    fixed, cal_fit = eu.calibration(enc0, eu.SEED_BASE + 1, targets, P)
    _, cal_fresh = eu.calibration(enc0, eu.SEED_BASE + 5, targets, P)
    X, y, _, T = cal_fresh
    held = np.arange(T) >= int(0.75 * T)
    r = decoders.r2(y[held], decoders.batch_predict(fixed, X)[held])
    res = {"status": "INFORMATION ONLY", "git_head": head, "git_dirty": dirty,
           "fixed_decoder_fingerprint": fixed.fingerprint(), "r2_fresh_block_last25": r,
           "in_sample_last25": eu.offline_r2(fixed, cal_fit), "n_bins_fit_block": int(cal_fit[3]),
           "reference": {"old_rule": 0.527, "fixed_delay_calibration": 0.311}, "stop_below": STOP_BELOW,
           "stop": bool(r < STOP_BELOW)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
