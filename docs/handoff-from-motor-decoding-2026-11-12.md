# Handoff: changes made in closed-loop-sim by the motor-decoding session, 2026-11-12 (evening)

Willa sent simulator prompts to the motor-decoding Claude session by mistake. That session acted on them in
this repo from about 19:46 to 20:40 and then stopped at Willa's request. Everything it did here is listed below,
so the simulator session can review, keep or undo it. The neural activity is simulated.

## Commits (on top of c0b0cf5)
- **c9b9c82**: pre-freeze usability changes (after P2 tuning block 1).
  - Files: `sim/reference.py` (new), `sim/tracking.py`, `sim/hands.py`, `sim/loop.py`, `sim/display.py`,
    `sim/runner.py`, `sim/pilot.py`, `sim/smoke.py`, `sim/protocol.py`, `sim/config.py`;
    `tests/test_reference.py` (new, 13 tests), `tests/test_tracking.py`, `tests/test_pilot.py`,
    `tests/test_loop.py`; `docs/pilot-protocol.md` (speed-clip correction; new §8);
    `docs/decision-log.md` (2 entries).
  - Behaviour:
    - The setup reference marker and "hand at reference: yes/no" (0.05 image widths) on the camera check,
      every setup and a new hand-position screen before every block (`runner.reference_screen`,
      `runner.pre_block`; sessions through `Env.pre_block`). SPACE is accepted only at the reference.
    - Block paths start a preview tracker with the preview off (`preview_on=False`). It is switched on only
      on that screen, and `Block` refuses to start while it is on.
    - Per-tick `hand_scale` (wrist to index knuckle) in every block, plus `meta.setup` (origin, check, scale)
      and `meta.pre_block`. A median hand scale is reported per hand block.
    - The speed-clip usability target counts ticks driving the encoder (`speed_clipped_frac_driving`). The
      all-ticks `speed_clipped_frac` is still reported.
  - Tests: full suite 205 passed, 1 skipped (that test needed the reference, built in 5e76ad3).
  - Test edits:
    - `test_only_setup_steps_create_preview_trackers` is rewritten for the switched preview.
    - The pilot test's fakes got `alive()` and `message_live`, and `reference.load` is patched there.
    - `test_determinism` compares float arrays with `equal_nan` (`hand_scale` is NaN without a camera).
- **5e76ad3**: `pilot/reference_P1.json`, built by `python -m sim.reference build` from P1's fist-check
  accept-open clip (sha256 f2cb5847d1f7).
  - Whole-clip median position (0.476, 0.450), hand scale 0.206.
  - Held-still part: (0.476, 0.431), hand scale 0.177.
  - 599 of 599 frames had a hand.
  - Willa chose this clip because P1 tuning block 3's image position cannot be rebuilt: the setup origin was
    never logged.
- P2 tuning block 2 and the P2 main stage ran at 5e76ad3 (Willa ran them).

## Decision-log entries added (docs/decision-log.md)
1. "Pre-freeze usability changes: setup reference, hand-position screen before every block, hand scale and
   origin logged" (committed, c9b9c82). It includes a correction: my P2-block-1 comparison's "median hand
   position" shift was relative to each session's own origin.
2. "Speed-clip usability target: definition corrected to ticks driving the encoder", with the timing
   disclosed (committed, c9b9c82).
3. "Pre-freeze usability: distance check on the hand-position screen; P2 observations": **UNCOMMITTED**.

## Uncommitted in the working tree (not reviewed by Willa; keep or `git checkout` them)
- **Distance check** (Willa's request after P2):
  - `sim/reference.py`: `SCALE_RANGE` 0.85–1.15, `screen_scale` (the reference clip's held-still hand scale,
    0.177; my choice, not Willa's; the whole-clip ratio is logged too), `distance_ok`, the "move closer" /
    "move farther" text, and `setup_record` fields `position_ok`, `distance_ok` and
    `hand_scale_ratio_whole_clip`. `at_reference` now needs position and distance.
  - `sim/runner.py`: `reference_screen` requires the distance too.
  - `tests/test_reference.py`: 2 new tests. `tests/test_reference.py` passed 15 of 15. The full suite was
    started and stopped before it finished, so it is **not run** on this state.
  - `docs/pilot-protocol.md` §8: one sentence on the distance check.
- `docs/lab-notebook.md`: a "Pilot session P2" entry.
  - It has the numbers from P2's records, and the questionnaire (fatigue 2, eye strain 0, lag 3).
  - It records two observations: decoder-block speed clip 2.8–3.4% of driving ticks; hand scale 0.173 at
    setup, 0.211 in calibration, and 0.229–0.240 in the decoder blocks.
  - It gives no formal pilot verdict. Accidental clutches, whether the length was acceptable and any unclear
    instructions are not recorded.
- `docs/decision-log.md`: entry 3 above.
- Untracked, written by Willa's P2 runs, **not committed by me**: `pilot/P2/` (tuning blocks 1 and 2, main
  stage) and `pilot/fixed_decoder.pkl` (P2's fixed decoder).

## Not done (from Willa's last simulator message)
- No formal evaluation of P2 against the pilot-complete criteria was reported, and none is written anywhere.
- P2's records were not committed.
- The power rerun was not started, and `checks/power_decisions.py` was not run.

## Processes
- **Mine:** none running. A full-suite pytest (about 20:38) was stopped. Read-only Python analysis of P1 and
  P2 logs ended.
- **Not mine, still running:** the simulator session's watcher `power_after_p2.zsh` (PID 28777; PID file
  `scratch/pids/power-after-p2.pid`). It polls once a minute and **exec's `checks/power.py` as soon as P2's
  main-stage usability.json exists, no pilot runs, and `git status` is clean**. The tree is dirty now (the
  uncommitted files above), so it waits. Committing or cleaning everything will start the power run within a
  minute.
- Note: that watcher runs plain `checks/power.py`. The protocol's pre-freeze rerun is
  `checks/power.py --stability <usability.json>`.
