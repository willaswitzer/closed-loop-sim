# Lab notebook — Experiment J

## 2026-11-11
- Design v0 drafted and Willa's choices applied (cddff7f). README carries the dated H11 definition and the H11a/H11b split.
- Build (step 2): vendored code and read-only loader (bit-identical to motor-decoding's day-0 cache; E's 75 channels reproduced), encoding model, streaming decoders (= vendored batch predictions), task, loop, tracker process, display, schedule with sealed key, protocol, dry run, runner, analysis. 70 tests pass.
- Dry run, simulated user: the whole 10-session experiment runs in about a minute. Found and fixed: runaway hand (bounded to ±20 cm); block-level collapse from cursor–hand offset drift (clutch, J-20, approved).
- `_fit_rho` bug fixed; day-0 model rebuilt on a clean tree (0441f6d).
- J-19 encoding check: **4 of 5 gates fail** (see decision log). Nothing changed in the model; options are with Willa. Post hoc diagnostics suggest G1 and G3 as specified are not attainable on this test block (noise ceiling; within-session drift), while G5 is a real shortfall consistent with the J-3 limit.
- J-5 selection, the latency gate and the J-16 power check run on the current model and are **provisional** until the encoding decision; they are rerun if the model changes.
- Light work while E runs: pilot protocol drafted (`docs/pilot-protocol.md`); the 10-session analysis (`analysis/final.py`) written and tested on synthetic sessions (14 tests). On synthetic data with trial SD 0.3, "adaptive stable" was not resolved with a true slope of 0; the power check on the final model decides whether 48 trials per cell are enough.
- Pilot command implemented per the protocol (stages, coded ABBA blocks, blinded pooled SD, fist tuning/acceptance sets, fit timing); aborted-session redos (reason first, seeds + attempt, ≤ 2 redos); power remedy for the stability arm pre-registered. Found and fixed: pilot filter flags were ignored; a float edge in the fist-check pass test.

## 2026-11-12 — Pilot session P1 (simulated neural activity; I am the only participant)
Commit at start: 10b6353. Quiet check before setup: idle 0.929, no heavy, python or docker process.

**Step 1, camera check** (`sim.runner camera-check --seconds 30`; needs >= 25 fps, tracking lost < 1%, rest jitter SD <= 0.1 cm):
- Try 1 (17:02): 23.3 fps ✗, tracking lost 0.0%, jitter 0.034 cm. Camera at the top of the screen; posture during try 1: not recorded.
- Change: brighter front light added.
- Try 2: 31.9 fps, tracking lost 0.0%, jitter 0.091 cm (all pass). **Posture not as in sessions: elbow NOT resting on the desk.** Recorded as-is; not representative.
- Try 3 (Willa's call, before seeing any further result): redo with the session posture (elbow resting), same lighting and camera; try 3 is the representative camera check for the pilot.
- **Try 3 (representative): 31.4 fps, tracking lost 0.0%, rest jitter 0.024 cm (all pass).** Session posture (elbow resting), try-2 lighting, camera unchanged.

**Step 2, fist check:**
- Tuning set (17:10–17:11, session posture): threshold 1.284 (fist p99 0.790, open p01 1.778; no overlap; 582 open / 584 fist frames). Committed as TRACKING.fist_ratio (e927b08; was 1.3).
- Acceptance set (17:14–17:15): **PASS**, false-clutch 0.0%, missed-clutch 0.0% (583 open / 583 fist frames, no frames without a hand). Committed (checks/fist_check.json).

**Step 3, tuning (hand control):**
- Block 1 (17:16, 87600f7; gain 30, radius 1.5, filter 1.0/0.05, fist 1.284; **old velocity**): success 16/16, median 0.93 s, tracking lost 0.0%, self-test pass, speed clip 6.6% ✗ (target ≤ 2%), clutch 0%. Willa: elbow lifted/moved and no clutch practice, so block 1 does not inform the gain decision. Filter impression: didn't notice shake or lag (Willa, blocks 1–3).
- Speed-clip finding → velocity amendment (decision log 2ed6b18, code 7ab6e56): velocity from consecutive frames, held between frames; position unchanged. Block 1 stays as run on the old velocity.
- Block 2 (17:25, 7ab6e56, new velocity; same settings; elbow resting): success 16/16, median 3.69 s ✗ (0.8–1.3), tracking lost 1.4%, speed clip 1.1% ✓, clutch 13% of ticks (11 clutches). Willa: some targets out of reach with the elbow resting → gain too low. Hardest targets: the up ones (Willa). Filter: didn't notice (Willa).
  - From the log: every trial needing a clutch had an up/down component (45°, 90°, 135°, 225°, 270°, 315°); the pure left/right targets needed none. Unclutched vertical hand range 0.41 image heights (2nd–98th pct; 0.37–0.46 for 5–95 / 1–99); room from the mean trial-start position: 0.183 up, 0.228 down. At gain 30 the 7.8 cm target needs 0.26.
  - Block 3: gain only, 30 → 50 (7.8 cm needs 0.156 = 85% of the room up, 68% down; rest jitter scales to ≈ 0.04 cm, limit 0.1).
- Block 3 (17:31, 7ab6e56; gain 50, all else unchanged): success 16/16, median 1.29 s ✓ (0.8–1.3, near the upper edge), tracking lost 0.0%, speed clip 0.5% ✓, clutch 5.7% of ticks; 0 missed ticks; self-test pass. 3 of 16 trials needed a clutch (135°, 225°, 90°); the other 13 took 1.00–1.74 s. Willa: filter — didn't notice shake or lag; gain 50 comfortable; arm fatigue 0/10 before the main stage. No 4th tuning block (no reason to change the filter or radius).

**Steps 4–6, main stage** (17:34, 7ab6e56, `--gain 50`):
- Calibration (60 trials) completed; healthy encoder (≤ 81 counts per tick). Willa, on the calibration block: "glitches as i described".
- Rehearsal block 1 (first coded block): Willa pressed Esc after ~93 s, because the cursor was pinned to the top/bottom edge, sometimes spiked left/right, and didn't respond to the hand. Cause (decision log f77e6b3): encoder runaway from an unclipped velocity input, not the decoder or the participant. P1 stopped there (stop criterion: simulator unusable).
- Fix: closed-loop encoder guard (19ff86e, ceilings cfe7bcf). The P1 fixed decoder was archived unused (`pilot/archive/P1-aborted-fixed_decoder.pkl`); P2 makes its own.

**Step 7, after the session:** arm fatigue 1/10, eye strain 0/10, perceived lag 1/10. Length: not assessable (stopped early). Instructions: no unclear instruction reported.
- P2: tomorrow morning (Willa), on the guarded encoder.
