"""Offline real-kinematics replay on day 508 with online normalization (Willa 2026-11-12),
INFORMATION ONLY: not used for any decision.

J's velocity Kalman (sim/decoders.py HYPER) is trained on REAL day-0 binned data (day-0
training block, smoothed electrode-pooled channels, as E does). Scored with the online
normalization (causal 60 s EMA from the calibration mean, run over each recording from its
start; batch_predict) and, for reference, without it, on:
  day 0:  the real day-0 test block (the K denominator);
  (a) the REAL day-508 recording;
  (b) spikes from the day-508 encoding model driven by the monkey's real day-508 kinematics
      (seed 0, as the gates).
Scored bins: the day-508 test block (last 15% of rewarded trials) and all rewarded-trial bins.
K = R2(day 508) / R2(day-0 test). E's PVA Kalman (all units): naive K 0.095, re-normalized 0.208.
Output: checks/replay_real508.json.

    python checks/replay_real508.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import build_encoding, config, data, decoders, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "replay_real508.json"
DAY = 508


def main():
    guards.install_write_guard()
    guards.check_day(DAY)
    head, dirty = logio.git_state()
    labels, _ = data.day0_channels()
    s0, s5 = data.session(0), data.session(DAY)
    Y0, _ = data.pooled_channels(0, labels)
    Y5, _ = data.pooled_channels(DAY, labels)
    train, _, test = data.splits(0)
    _, _, test5 = data.splits(DAY)
    X0, X5 = data.smooth(Y0.astype(np.float32)), data.smooth(Y5.astype(np.float32))
    v0, v5 = s0["velocity"].astype(np.float32), s5["velocity"].astype(np.float32)
    kal = decoders.fit("Kalman", X0, v0, s0["position"], train, clutched=np.zeros(len(X0), bool))   # real monkey data: no clutch
    enc5 = build_encoding.load_for_day(DAY)
    sim5 = enc5.simulate(s5["velocity"], seed=0, position=s5["position"], already_led=False)
    Xs5 = data.smooth(sim5.astype(np.float32))
    res = {"status": "INFORMATION ONLY: not used for any decision (Willa 2026-11-12)", "git_head": head,
           "git_dirty": dirty, "day": DAY, "decoder": "J velocity Kalman, HYPER " + json.dumps(decoders.HYPER["Kalman"]),
           "n_channels_read": int(kal.keep.sum()), "norm_tau_s": decoders.NORM_TAU_S,
           "E_PVA_Kalman_all_units": {"naive_K": 0.095, "renormalized_K": 0.208}}
    for norm in (True, False):
        tag = "normalized" if norm else "raw (reference)"
        p0 = decoders.batch_predict(kal, X0, normalize=norm)
        r0 = decoders.r2(v0[test], p0[test])
        pa = decoders.batch_predict(kal, X5, normalize=norm)
        pb = decoders.batch_predict(kal, Xs5, normalize=norm)
        out = {"R2_day0_test": r0}
        for name, m in (("day508_test_block", test5), ("day508_all_rewarded", s5["trial_ids"] >= 0)):
            ra, rb = decoders.r2(v5[m], pa[m]), decoders.r2(v5[m], pb[m])
            out[name] = {"a_real": {"R2": ra, "K": ra / r0}, "b_simulated": {"R2": rb, "K": rb / r0},
                         "excess_drift_R2_b_minus_a": rb - ra}
        res[tag] = out
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
