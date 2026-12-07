"""Fixed constants of Experiment J. Values marked "set at pilot, 2026-11-12 (P2)" were set at the pilot (docs/pilot-protocol.md §3), then frozen."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# motor-decoding checkout (read-only): $MOTOR_DECODING_ROOT, else a sibling of this repo (../motor-decoding)
MD_ROOT = Path(os.environ.get("MOTOR_DECODING_ROOT") or ROOT.parent / "motor-decoding").expanduser().resolve()
MD_DATA = MD_ROOT / "data" / "sub-M"
MD_CACHE = MD_ROOT / "data" / "cache"              # read-only (bit-identity test only)
CACHE = ROOT / "data" / "cache"                    # this repo's own cache (gitignored)

BIN = 0.02                 # s; one simulator tick
SMOOTH_SD_BINS = 2.5       # decoder input smoothing (Experiment A / E)
MIN_RATE_HZ = 0.5          # E's channel filter on day 0's training block

# Recording days (days since 2014-02-03) -> monkey M center-out session date (J-12)
DAY0 = 0
RECORDING_DAYS = {0: "20140203", 14: "20140217", 32: "20140307", 144: "20140627",
                  303: "20141203", 463: "20150512", 508: "20150626"}

# J-0: sessions after day 0 may be read only once E's monkey-M verdicts are committed in
# motor-decoding. Set to that commit's hash (Willa's OK) to unlock; None keeps day 0 only.
E_REPORTED_COMMIT = "3276336c30a711f9cb367ef85b74b2576890de1a"

# H11a endpoint design (Willa 2026-11-11): S2-S7 = 3 x day 0 + 3 x this late day. 508 unless its
# encoding model fails the J-19 gates after the post-E rebuild; then sim/endpoint.py's fallback
# (the latest recording day passing all gates), set here by a dated amendment.
H11A_LATE_DAY = 508          # amendment 2026-11-12 (Willa): no late day qualified; H11a estimation only, on 508 (fails G5 only)

# Spec freeze (step 4). None: real sessions refuse to start.
FREEZE_COMMIT = "c980ef28622e110058d0a0265323e6ea3cb8bfcd"   # spec frozen 2026-11-13 (docs/specs/experiment-j-v1.md; Willa's OK)

# Task (J-10). Values marked "set at pilot, 2026-11-12 (P2)" were set at the pilot (decision log).
TASK = {
    "n_targets": 8,
    "target_distance_cm": None,   # read from day 0's trials table (sim.data.target_layout)
    "target_radius_cm": 1.5,      # set at pilot, 2026-11-12 (P2)
    "center_radius_cm": 1.5,      # set at pilot, 2026-11-12 (P2)
    "center_hold_s": 0.3,         # unused by the task since 2026-11-12 (fixed delay); kept
    "intertrial_delay_s": 0.5,    # Willa 2026-11-12: fixed delay after every outward trial, no hold
    "target_hold_s": 0.5,
    "timeout_s": 10.0,
    "workspace_half_cm": 14.0,    # cursor is clamped to +-this on each axis
}
TRACKING = {
    "landmark": 5,                # J-2: index-finger MCP
    "gain_cm_per_unit": 50.0,     # set at pilot, 2026-11-12 (P2); was 30.0 (P1 tuning block 3, gain only): normalized image units -> cm
    "one_euro_min_cutoff": 1.0,   # set at pilot, 2026-11-12 (P2)
    "one_euro_beta": 0.05,        # set at pilot, 2026-11-12 (P2)
    "loss_timeout_s": 0.2,        # no landmark for > 200 ms = tracking loss
    "fist_ratio": 1.284,          # set at pilot, 2026-11-12 (P2); J-20 clutch threshold (sim/tracking.py fist_ratio); P1 tuning set 2026-11-12 (checks/fist_threshold.json), was 1.3
}
LATENCY_GATE_MS = 20.0
# Trials per block in every scheduled session (sim/schedule.py reads only this; Willa 2026-11-12, decision
# log a05c028 / 14f3911): H11b 32 per block (estimation only; C session est. 23-25 min), H11a 24.
TRIALS_PER_BLOCK = {"practice": 16, "calibration": 60, "h11a_block": 24, "h11b_block": 32}
# Planning target only (Willa 2026-11-12): sessions always run all scheduled trials; the actual length
# is recorded in session.json and flagged (information) when it exceeds this. Never a stop rule.
SESSION_PLANNING_TARGET_MIN = 30.0
# Read identically at every session, practice and pilot block (frozen with the spec; Willa 2026-11-11/12)
INSTRUCTIONS = ("Clutch when your hand nears the edge of your comfortable range or of the camera view;",
                "otherwise keep steering. Acquisition time includes clutch time.",
                "Make smooth, moderate-speed reaches; don't flick.")
SPEED_CLIP_TARGET = 0.02          # pilot usability target: <= 2% of a hand block's ticks driving the encoder (not clutched) above its speed clip (2026-11-12)
TIMING_FLAG_MISSED_TICKS = 5      # Willa 2026-11-12: a block with more missed ticks (> 20 ms late) is flagged
