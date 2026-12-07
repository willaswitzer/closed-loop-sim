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

## 2026-11-12 — Pilot session P2 (simulated neural activity; I am the only participant)
Guarded encoder (19ff86e, ceilings cfe7bcf); HYPER Wiener alpha 1e3 (c0b0cf5). Settings throughout: gain 50, radius 1.5, filter 1.0/0.05, fist 1.284, landmark 5 (`--gain 50`; every other value the default). Quiet check passed before each stage (idle 0.964, 0.930, 0.955). Camera check (step 1; Willa, recorded after the session): try 1 23.2 fps ✗, tracking lost 0%, rest jitter 0.051 cm; light added; try 2 31.06 fps ✓, tracking lost 0% ✓, rest jitter 0.097 cm ✓ (limit 0.1).

**Tuning (hand control):**
- Block 1 (19:43, c0b0cf5): success 16/16, median acquisition 2.26 s ✗ (0.8–1.3), tracking lost 0.0%, clutch 10.8% of ticks (12 clutches, 11 of 16 trials; clutch-free trials median 1.34 s), speed clip 3.2% of all ticks; 0.7% of driving ticks (computed from the log afterwards; 89 of the 111 over-clip ticks were clutched repositioning). Comparison with P1 block 3 (same settings): larger range of motion in the image (5–95%: 0.38 vs 0.32 image widths horizontally, 0.28 vs 0.22 vertically), clutches on 7 of 8 targets. Posture/hand position, not a setting (Willa).
- Pre-freeze usability changes between blocks 1 and 2 (c9b9c82, reference 5e76ad3; decision log): hand-position screen with the P1 reference marker before every block (SPACE only at the marker), per-tick hand scale, setup origin logged in every block; speed-clip target counted on driving ticks.
- Block 2 (20:15, 5e76ad3): success 16/16, median 1.24 s ✓, tracking lost 0.0%, clutch 2.6%, speed clip 0.28% of driving ticks ✓ (0.28% all), hand scale median 0.209; setup at the reference (scale ratio 0.98 to the whole-clip reference).

**Main stage** (20:20–20:34, 5e76ad3, `--gain 50`; params same as the last tuning block):
- Setup at the reference (0.035 image widths off; hand scale 0.173, 0.84 of the whole-clip reference 0.206). Latency self-test pass (compute p99.9 1.91 ms).
- Calibration, 60 trials: success 60/60, median 1.09 s ✓, tracking lost 0.0%, clutch 0.4%, speed clip 0.38% of driving ticks ✓ (0.58% all), hand scale median 0.211. Fit times: adaptive Kalman 0.03 s, H11b Wiener 0.03 s, Kalman 0.01 s, GRU 3.17 s. The fixed decoder is stored as `pilot/fixed_decoder.pkl` (P1's was archived unused).
- Closed-loop rehearsal, 4 × 24 trials ABBA (codes XG, RM; key not printed): tracking lost 0.0–0.81% per block, 0–1 of 24 trials excluded per block, compute p99.9 ≤ 0.42 ms, late ≤ 0.03 ms. Pooled, without labels: blinded within-block SD of log acquisition time 0.598 (dof 91, 4 blocks), 4.40 s per trial, clutch 6.0%, rests 61.7 / 62.1 / 61.5 s.
- **Observations, not failures (Willa):** in the decoder blocks the hand speed exceeds the encoder's speed clip on ~3% of driving ticks (2.8–3.4% per block; the 2% target applies to hand blocks); the encoder guard clipped 123–191 ticks per block. The hand scale drifted from 0.173 at setup to 0.229–0.240 in the decoder blocks (calibration 0.211), i.e. the hand came closer to the camera, or opened wider, over the session.

**After the session:** arm fatigue 2/10, eye strain 0/10, perceived lag 3/10. Accidental clutches in the closed-loop blocks: none noticed (Willa, after the session). Length acceptability and unclear instructions: not recorded.

**Formal evaluation against "the pilot is done" (docs/pilot-protocol.md §4; simulator session, 2026-11-12, from `pilot/P2/` and the committed checks):**
- Parameters unchanged throughout: ✓ for the PILOT parameters (gain 50, radius 1.5, filter 1.0/0.05, fist 1.284, landmark 5 in all three stages). The code changed between tuning block 1 (c0b0cf5) and block 2 (5e76ad3); these were usability screens and logging, not parameters (decision log).
- Latency gate ✓ (`checks/latency_gate.json`, all_pass). Fist check ✓ (P1, `checks/fist_check.json`: 0.0% false, 0.0% missed).
- Latency self-test ✓ in all three stages (compute p99.9 3.93, 1.57, 1.91 ms).
- Tracking lost ≤ 2% in every block ✓ (max 0.81%). Trials excluded (> 10% tracking lost) ≤ 20% per block ✓ (0, 0, 0 and 1 of 24).
- Hand control ✓ on the hand blocks at the final code: block 2 16/16, median 1.24 s; calibration 60/60, median 1.09 s. Tuning block 1: 16/16, but median 2.26 s ✗. This verdict reads the criterion as applying to the hand blocks after tuning, since tuning exists to reach it.
- Speed clip ≤ 2% in every hand block ✓ on driving ticks (block 1 0.70%, block 2 0.28%, calibration 0.38%). On the earlier all-ticks definition, block 1 is 3.16% ✗. The definition changed after block 1 was seen; Confirmed by Willa as her decision, with the timing disclosed (decision log).
- H11a-structure length ≤ 25 min ✓: practice (tuning block 2, 0.96 min) + main stage 20:20:34–20:34:58 (14.4 min) = 15.4 min. C-session estimate ≤ 30 min ✓: 6 × 16 trials × 4.40 s + GRU fit 3.17 s = 7.1 min; with practice, calibration, H11b fits and 5 rests, 16.1 min.
- Arm fatigue ≤ 5/10 at the end ✓ (2/10).
- No accidental clutch noticed in the closed-loop blocks ✓ (Willa: none noticed).
- **Verdict (updated after Willa's answers): P2 meets every "done" criterion, so the pilot is done.** The spec freeze waits for Willa's OK, after the power rerun, `power_decisions.py` and the latency-gate rerun on the pre-freeze code (decision log).

## 2026-11-13 — Session C1 (H11b, day 0; simulated neural activity; I am the only participant)
Frozen code: HEAD b2766c6 (freeze c980ef2), clean tree at start. 16:49:47–17:19:12. Quiet check passed (idle 0.975). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Setup at the reference (0.027 image widths off; hand scale ratio 1.14, range 0.85–1.15). Latency self-test pass (compute p99.9 1.08 ms).

**Blocks** (codes only; 32 trials per decoder block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag / speed clip (% of driving ticks) / encoder guard (velocity-clipped ticks, ceiling-hit ticks) / clutch (% of ticks) / in-block hand scale median (ratio to the setup reference 0.177; pre-block check ratio) / minutes.
- Practice (16): 0 / 0.00% / 0, no / 0.35% / 9, 6 / 2.7% / 0.230 (1.30; 1.11) / 0.9
- Calibration (60): 0 / 0.00% / 0, no / 0.00% / 0, 4 / 0.4% / 0.246 (1.39; 1.11) / 2.9
- Block 1 OJ: 0 / 0.72% / 0, no / 4.2% / 239, 85 / 3.7% / 0.251 (1.42; 1.04) / 2.0
- Block 2 HP: 1 / 1.26% / 0, no / 2.3% / 140, 49 / 3.3% / 0.277 (1.57; 1.08) / 2.1
- Block 3 NE: 3 / 3.58% / 0, no / 16.4% / 1217, 600 / 9.8% / 0.274 (1.55; 1.03) / 2.7
- Block 4 NE: **7 of 32 (21.9%)** / 6.71% / 0, no / 21.1% / 1589, 679 / 10.1% / 0.262 (1.49; 1.07) / 2.8
- Block 5 HP: 0 / 0.00% / 0, no / 2.5% / 181, 22 / 3.4% / 0.220 (1.25; 0.91) / 2.5
- Block 6 OJ: 0 / 0.02% / 0, no / 3.5% / 214, 156 / 4.9% / 0.229 (1.30; 0.93) / 2.2
- Block 4 rerun NE: 4 of 32 (12.5%) / 4.22% / 0, no / 19.7% / 1756, 810 / 14.3% / 0.222 (1.25; 0.95) / 3.5
- Compute p99.9 0.33–0.59 ms in every block; late ≤ 0.02 ms.

**Rerun (design §5.5, spec "Block" rule):** block 4 had 7 of 32 trials excluded (> 20%), so it was rerun once at the end (seeds + 1). The first attempt is kept (`06_block_NE.*`); the rerun replaces it in the analysis, and the blinded summary reports both.

**Length:** 29.4 min wall clock (blocks 21.5, rests 6.7); within the 30-min planning target.

**Observations (information only; no criterion):**
- Speed clip on driving ticks was 16–21% in the three NE attempts, against 2.3–4.2% in the other blocks and 2.8–3.4% in P2's decoder blocks. NE also had the most tracking loss, clutching and encoder-guard events. Tracking loss was above P2's ≤ 2% pilot criterion in blocks 3, 4 and the rerun (that criterion was for the pilot; sessions have only the exclusion/rerun rule).
- The in-block hand scale (0.22–0.28) was above the setup reference, as in P2 (0.23–0.24). Every pre-block check passed (0.91–1.11).

**After the session (Willa):** arm fatigue 5/10, eye strain 0/10, perceived lag 5/10. Anything odd noticed: none.

## 2026-11-14 — Session C2, attempt 0: completed, then aborted under amendment A2 (H11b, day 0; simulated neural activity; I am the only participant)
Records: `sessions/_aborted/C2-a0/` (moved by `sim.runner abort-a2` on 2026-11-15 00:04; abort.json gives the reason). They are kept and reported, and the analysis does not use them. The redo is C2 attempt 1 (seeds + 1).
Frozen code: HEAD 9bc0d6b (freeze c980ef2), clean tree at start. 23:24:08–23:53:24. Quiet check passed (idle 0.907; recorded load averages 11.5 / 10.8 / 6.8, against 3.2 / 2.4 / 2.5 at C1; the check's rule since 2026-11-12 is idle-based, not load < 1). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Setup at the reference (0.033 image widths off; hand scale ratio 0.90, range 0.85–1.15). Latency self-test pass (compute p99.9 1.48 ms).

**Disclosed deviation: session time.** C2 ran late at night (23:24–23:53). C1 ran at about 17:00 (16:49–17:19). This differs from the planned session time.

**Blocks** (codes only; 32 trials per decoder block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag / speed clip (% of driving ticks) / clutch (% of ticks) / in-block hand scale median (ratio to the setup reference 0.177; pre-block check ratio) / minutes. Encoder-guard counts are given per session only (decision log 769194c).
- Practice (16): 3 / 6.07% / 0, no / 2.3% / 0.8% / 0.232 (1.31; 0.90) / 0.9
- Calibration (60): 13 / 15.48% / 0, no / 2.1% / 0.3% / 0.256 (1.45; 0.88) / 3.5
- Block 1 AY: **24 of 32 (75.0%)** / 35.60% / 0, no / 5.9% / 0.5% / 0.238 (1.35; 0.88) / 3.9
- Block 2 GW: 4 / 5.84% / 0, no / 12.4% / 9.4% / 0.256 (1.45; 1.12) / 2.8
- Block 3 UA: 0 / 0.41% / 0, no / 6.4% / 6.3% / 0.236 (1.34; 0.88) / 1.9
- Block 4 UA: 3 / 4.85% / 0, no / 11.1% / 6.1% / 0.238 (1.35; 0.98) / 1.8
- Block 5 GW: 3 / 2.62% / 0, no / 12.2% / 9.6% / 0.260 (1.47; 1.02) / 2.3
- Block 6 AY: 3 / 3.78% / 0, no / 4.8% / 3.5% / 0.239 (1.35; 0.94) / 2.1
- Block 1 rerun AY: 3 of 32 (9.4%) / 2.61% / 0, no / 4.7% / 3.6% / 0.240 (1.36; 1.02) / 2.2
- Compute p99.9 0.31–0.62 ms in every block; late ≤ 0.026 ms.
- **Encoder guard, session totals:** closed-loop blocks (7 attempts, first attempt and rerun included; 51,137 ticks): velocity-clipped 3,906 ticks (7.6%), any channel at the ceiling 2,298 ticks (4.5%), 5,059 channel-ticks at the ceiling (9.9% of ticks). Hand blocks (practice and calibration; 13,391 ticks): 288 (2.2%), 292 (2.2%), 599 (4.5%).

**Aborted under A2 (decision log 1522338, b73d144):** 13 of 60 calibration trials were excluded (21.7% > 10%). A2 was written after Willa saw this session's blinded usability. No outcome of any session was computed or seen. C1 passes A2 (0 of 60).

**Rerun (design §5.5, spec "Block" rule):** block 1 had 24 of 32 trials excluded (> 20%), so it was rerun once at the end (seeds + 1). The first attempt is kept (`03_block_AY.*`). Both are reported; neither enters the analysis, since the whole attempt is aborted under A2.

**Length:** 29.3 min wall clock (blocks 21.5, rests 6.5); within the 30-min planning target.

**Blinding (amendment A1, first session under it):** no block JSON, npz or session.json contains a decoder name or a decoder fingerprint; the identities are in the gitignored sidecar `decoder-identity-sealed.json`, whose sha256 matches session.json's `decoder_identity_sha256` (dcae4adf…). The sidecar was not opened.

**Observations (information only; no criterion):**
- Hand tracking was poor from practice through block 1: 6.1% of practice ticks, 15.5% of calibration ticks (39.6% in its last sixth) and 35.6% of block 1's ticks (21–47% in every sixth), then 0.4–5.8% in every later block, the rerun included. The rest after block 1 separated the two. No frozen rule covered tracking loss in calibration (the exclusion and rerun rule applies to decoder blocks), so during the session the decoders were fit, and offline R² computed, on a calibration block with 15.5% of ticks untracked. This led to A2.
- The in-block hand scale (0.23–0.26) was above the setup reference, as in C1 (0.22–0.28). Every pre-block check passed (0.88–1.12).

**After the session (Willa):** questionnaire answers (arm fatigue, eye strain, perceived lag, anything odd) not yet recorded here; to be added as a dated addition.
- *Addition 2026-11-18 (Willa):* not recorded. No ratings were given at the time, and they will not be reconstructed afterwards. C2-a0 has no questionnaire data.

## 2026-11-18 — Session C2, attempt 1 (H11b, day 0; simulated neural activity; I am the only participant)
Records: `sessions/C2/` (attempt 1, seeds + 1; attempt 0 is `sessions/_aborted/C2-a0/`, aborted under A2). No reruns.
Frozen code: HEAD 47f01d4 (freeze c980ef2), clean tree at start. Recorded 03:14:34–03:37:16 (Willa: about 03:13–03:40 including setup). Quiet check passed (idle 0.978; recorded load averages 5.2 / 2.9 / 2.3). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Setup at the reference (0.024 image widths off; hand scale ratio 1.01, range 0.85–1.15). **A3 camera preflight passed** (10.0 s: 29.97 fps ≥ 25; tracking lost 0.0% of 450 polls < 1%). Latency self-test pass (compute p99.9 1.02 ms).

**Disclosed deviation: session time.** C2 attempt 1 started at about 3 AM (03:14). This differs from the planned session time. C1 ran at about 17:00 (16:49–17:19) and C2 attempt 0 late at night (23:24–23:53).

**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 32 trials per decoder block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag / speed clip (% of driving ticks) / clutch (% of ticks) / in-block hand scale median (ratio to the setup reference 0.177; pre-block check ratio) / minutes. Encoder-guard counts are given per session only (decision log 769194c).
- Practice (16): 0 / 0.00% / 0, no / 0.5% / 2.6% / 0.223 (1.26; 0.97) / 0.8
- Calibration (60): 0 / 0.00% / 0, no / 1.1% / 0.0% / 0.255 (1.44; 1.00) / 2.6
- Block 1 AY: 1 / 0.80% / 0, no / 3.0% / 4.5% / 0.239 (1.35; 1.01) / 2.1
- Block 2 GW: 1 / 2.27% / 0, no / 6.6% / 5.6% / 0.253 (1.43; 1.00) / 2.0
- Block 3 UA: 0 / 0.86% / 0, no / 8.9% / 4.5% / 0.257 (1.46; 1.02) / 2.3
- Block 4 UA: 2 / 4.05% / 0, no / 11.1% / 9.5% / 0.266 (1.50; 1.12) / 2.5
- Block 5 GW: 0 / 1.28% / 0, no / 11.4% / 6.2% / 0.250 (1.42; 1.05) / 1.9
- Block 6 AY: 0 / 0.33% / 0, no / 4.4% / 3.0% / 0.246 (1.39; 0.96) / 2.2
- Compute p99.9 0.32–0.62 ms in every block; late ≤ 0.018 ms.
- No block had more than 20% of its trials excluded (max 2 of 32, 6.2%), so no rerun.
- **Encoder guard, session totals:** closed-loop blocks (6 attempts; 39,277 ticks): velocity-clipped 2,807 ticks (7.1%), any channel at the ceiling 1,322 ticks (3.4%), 2,520 channel-ticks at the ceiling (6.4% of ticks). Hand blocks (practice and calibration; 10,231 ticks): 93 (0.9%), 5 (0.05%), 8 (0.08%).

**Length:** 22.7 min wall clock (blocks 16.5, rests 5.6); within the 30-min planning target.

**Blinding (amendment A1):** no block JSON, npz or session.json contains a decoder name or a decoder fingerprint. The identities are in the gitignored sidecar `decoder-identity-sealed.json`, whose sha256 matches session.json's `decoder_identity_sha256` (1bc40c2c…). The sidecar was not opened.

**Observations (information only; no criterion):**
- Tracking was good throughout, unlike attempt 0: 0.0% in practice and calibration, 0.3–4.1% in the decoder blocks. Blocks 2 and 4 were above P2's ≤ 2% pilot criterion (that criterion was for the pilot; sessions have only the exclusion/rerun rule).
- The in-block hand scale (0.22–0.27) was above the setup reference, as in C1 and C2-a0. Every pre-block check passed (0.96–1.12).
- The usability numbers were computed by a scratch script that reproduces the C2-a0 entry above exactly. It reads only tracking, clutch, hand velocity and scale, timing and guard counts, never acquisition times or decoded output.

**After the session (Willa):** arm fatigue 4/10, eye strain 0/10, perceived lag 3/10. Notes: none.

## 2026-11-18 — Session C3 (H11b, day 0; simulated neural activity; I am the only participant)
Records: `sessions/C3/` (attempt 0). No reruns.
Frozen code: HEAD c3dfc27 (freeze c980ef2), clean tree at start. Recorded 18:48:38–19:11:38. Quiet check passed (idle 0.985; recorded load averages 1.4 / 2.8 / 4.1). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Setup at the reference (0.025 image widths off; hand scale ratio 1.01, range 0.85–1.15). Latency self-test pass (compute p99.9 0.97 ms).

**A3 camera preflight:** the first launch was refused by A3 at 23.1 fps (< 25). Nothing was written; the session directory did not exist yet, so this was not an attempt (decision log 1522338; the refusal is printed, not logged, so the 23.1 fps is Willa's report). Willa fixed the lighting, and the second launch passed: 10.0 s, 30.03 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%.

**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 32 trials per decoder block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag / speed clip (% of driving ticks) / clutch (% of ticks) / in-block hand scale median (ratio to the setup reference 0.177; pre-block check ratio) / minutes. Encoder-guard counts are given per session only (decision log 769194c).
- Practice (16): 0 / 0.00% / 0, no / 0.5% / 0.0% / 0.220 (1.25; 0.99) / 0.7
- Calibration (60): 0 / 0.00% / 0, no / 0.2% / 0.7% / 0.224 (1.27; 1.03) / 2.7
- Block 1 ZF: 0 / 0.34% / 0, no / 4.2% / 6.7% / 0.257 (1.46; 1.06) / 2.3
- Block 2 WC: 0 / 0.17% / 0, no / 3.6% / 1.6% / 0.237 (1.34; 1.04) / 2.2
- Block 3 RE: 0 / 0.06% / 0, no / 5.3% / 4.0% / 0.241 (1.36; 1.03) / 1.8
- Block 4 RE: 1 / 1.31% / 0, no / 4.3% / 2.5% / 0.236 (1.34; 1.03) / 1.6
- Block 5 WC: 0 / 0.00% / 0, no / 2.9% / 0.0% / 0.234 (1.32; 1.08) / 1.7
- Block 6 ZF: 2 / 3.02% / 0, no / 7.5% / 4.7% / 0.239 (1.35; 1.10) / 2.3
- Compute p99.9 0.29–0.56 ms in every block; late ≤ 0.029 ms.
- No block had more than 20% of its trials excluded (max 2 of 32, 6.2%), so no rerun.
- **Encoder guard, session totals:** closed-loop blocks (6 attempts; 35,742 ticks): velocity-clipped 1,619 ticks (4.5%), any channel at the ceiling 677 ticks (1.9%), 1,144 channel-ticks at the ceiling (3.2% of ticks). Hand blocks (practice and calibration; 10,451 ticks): 24 (0.2%), 21 (0.2%), 36 (0.3%).

**Length:** 23.0 min wall clock (blocks 15.4, rests 5.6); within the 30-min planning target.

**Calendar:** second session on 2026-11-18 (C2 attempt 1 at 03:14); 15 h 11 min after C2 ended. Within the frozen rule (≤ 2 per calendar day, ≥ 2 h apart).

**Blinding (amendment A1):** no block JSON, npz or session.json contains a decoder name or a decoder fingerprint. The identities are in the gitignored sidecar `decoder-identity-sealed.json`, whose sha256 matches session.json's `decoder_identity_sha256` (db477c5f…). The sidecar was not opened.

**Observations (information only; no criterion):**
- Tracking was good throughout: 0.0% in practice and calibration, 0.0–3.0% in the decoder blocks. Block 6 was above P2's ≤ 2% pilot criterion (that criterion was for the pilot; sessions have only the exclusion/rerun rule).
- The in-block hand scale (0.22–0.26) was above the setup reference, as in C1 and C2. Every pre-block check passed (0.99–1.10).
- Usability numbers from the same scratch script as C2 (reproduces the C2-a0 entry exactly; reads no acquisition times or decoded output).

**After the session (Willa):** arm fatigue 3/10, eye strain 0/10, perceived lag 3/10. Notes: none.

## 2026-11-19 — Pre-S1 practice (design §11.20; hand control only; simulated neural activity; I am the only participant)
Records: `sessions/_practice/` (committed in 6f7df7a). Frozen code: HEAD ed484c2 (freeze c980ef2). 21:19:03–21:23:12. Quiet check passed; no environment warnings; Claude desktop app not running; setup at the reference. **A3 camera preflight passed** (30.04 fps ≥ 25; tracking lost 0.0% of 450 polls).
- Five 16-trial hand-control blocks, 16/16 successful in each. Median acquisition time per block (the practice's own stopping rule; hand control, not a study outcome): 0.90, 1.00, 0.92, 0.81, 0.80 s.
- **Stopped as converged:** the last two medians differ by 1.2% (< 5%), within the 6-block cap. Not analyzed.
- Run the evening after C3, about 2 minutes before S1, as the spec says ("right before S1").

## 2026-11-19 — Session S1 (H11a, day 0; calibrates the fixed decoder; simulated neural activity; I am the only participant)
Records: `sessions/S1/` (attempt 0) and `sessions/fixed_decoder.pkl`, committed together (decision log, 2026-11-13). No reruns.
Frozen code: HEAD 6f7df7a (freeze c980ef2), clean tree at start. Recorded 21:25:55–21:39:01. Quiet check passed (idle 0.961; recorded load averages 1.9 / 2.3 / 2.6). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Setup at the reference (0.012 image widths off; hand scale ratio 0.91, range 0.85–1.15). Latency self-test pass (compute p99.9 0.99 ms). The practice check passed (S1's preflight requires it).

**A3 camera preflight: pass** (10.0 s, 29.29 fps ≥ 25, tracking lost 0.0% of 449 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 24 trials per H11a block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag / speed clip (% of driving ticks) / clutch (% of ticks) / in-block hand scale median (ratio to the setup reference 0.177; pre-block check ratio) / minutes. Encoder-guard counts are given per session only (decision log 769194c).
- Practice (16): 0 / 0.00% / 0, no / 2.9% / 3.7% / 0.226 (1.28; 0.91) / 0.7
- Calibration (60): 0 / 0.00% / 0, no / 0.9% / 0.7% / 0.214 (1.21; 0.96) / 2.3
- Block 1 QQ: 0 / 0.00% / 0, no / 2.2% / 4.4% / 0.221 (1.25; 0.92) / 1.6
- Block 2 WV: 0 / 0.00% / 0, no / 0.9% / 4.3% / 0.205 (1.16; 0.92) / 1.6
- Block 3 WV: 0 / 0.00% / 0, no / 2.0% / 3.1% / 0.218 (1.23; 0.97) / 1.4
- Block 4 QQ: 0 / 0.00% / 0, no / 1.7% / 3.0% / 0.217 (1.23; 0.98) / 1.4
- Compute p99.9 0.27–0.31 ms in every block; late ≤ 0.019 ms.
- No trial was excluded in any block, so no rerun.
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 18,143 ticks): velocity-clipped 294 ticks (1.6%), any channel at the ceiling 142 ticks (0.8%), 312 channel-ticks at the ceiling (1.7% of ticks). Hand blocks (practice and calibration; 8,948 ticks): 119 (1.3%), 18 (0.2%), 29 (0.3%).

**Length:** 13.1 min wall clock (blocks 9.0, rests 3.7); within the 30-min planning target.

**Calendar:** first session on 2026-11-19; more than 26 h after C3 ended.

**Blinding (amendment A1):** no block JSON or npz contains a decoder name, condition or fingerprint. session.json holds `fixed_fingerprint` and `adaptive_fingerprint` by design (decision log, 2026-11-13; A1 keeps them). Neither appears in any block file, so they map to no code. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`, whose sha256 matches session.json's `decoder_identity_sha256` (2f812b3f…). The sidecar was not opened. `fixed_decoder.pkl` holds the decoder S2–S8 load. It is committed by design and carries no code.

**Observations (information only; no criterion):** tracking was lost on 0.00% of ticks in every block. The in-block hand scale (0.21–0.23) was above the setup reference but closer to it than in C1–C3 (0.22–0.28). Every pre-block check passed (0.91–0.98). Usability numbers come from the same scratch script as C2/C3, which reads no acquisition times or decoded output.

**After the session (Willa):** arm fatigue 3/10, eye strain 0/10, perceived lag 2/10. Notes: none given.

## 2026-12-02 — Session S2 attempt 1 (H11a, day 508; simulated neural activity; I am the only participant)
Records: `sessions/S2/` (attempt 1, seeds + 1). Attempt 0 was aborted at 15:39 (Esc in block 2; decoder behaviour, not discomfort; `sessions/_aborted/S2-a0/`, decision log 753a115).
Frozen code: HEAD 753a115 (freeze c980ef2), clean tree at start. Recorded 15:43:57–16:09:37. Quiet check passed (idle 0.940 ≥ 0.70; no heavy or python/docker process). Latency self-test pass (compute p99.9 1.05 ms). Setup at the reference (0.038 image widths off; hand scale ratio 1.06).

**Disclosed condition:** the Claude desktop app was running (preflight environment warning: "the Claude desktop app is running: quit it and turn on Do Not Disturb/Focus"). The session went ahead with it running. App Nap activity was held and caffeinate was running.

**A3 camera preflight: pass** (10.0 s, 30.03 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 24 trials per H11a block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag.
- Practice (16): 0 / 0.00% / 0, no
- Calibration (60): 0 / 0.00% / 0, no
- Block 1 TT: 1 (4.2%) / 1.95% / 0, no
- Block 2 CQ: 4 (16.7%) / 4.59% / 0, no
- Block 3 CQ: 1 (4.2%) / 2.05% / 0, no
- Block 4 TT: 9 (37.5%) / 8.94% / 0, no. **Rerun** at the end of the session under the block rule (> 20% of trials excluded); the first attempt is kept in the log.
- Block 4 TT rerun: 5 (20.8%) / 7.59% / 0, no. Also above 20%. The rule allows one rerun, so there is no further rerun.
- Compute p99.9 0.32–0.43 ms in every block; late ≤ 0.019 ms; no missed ticks.
- **Not given per block on purpose:** block minutes, speed clip, clutch and hand scale. On the late day they differ by code and can stand in for performance. They are given per session below.
- **Encoder guard, session totals:** closed-loop blocks (5 attempts; 52,589 ticks): velocity-clipped 10,255 ticks (19.5%), any channel at the ceiling 3,515 ticks (6.7%), 4,666 channel-ticks at the ceiling (8.9% of ticks). Hand blocks (practice and calibration; 9,350 ticks): 51 (0.5%), 10 (0.1%), 10 (0.1%). Closed-loop speed clip 22.7% of driving ticks; clutch 8.9% of ticks (hand blocks 0.5% / 0.5%).

**Length:** 25.7 min wall clock (blocks 20.6, rests 4.2); within the 30-min planning target.

**Calendar:** first completed session on 2026-12-02 (attempt 0 did not complete).

**Blinding (amendment A1):** the code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (e3dc390a…). The sidecar was hashed, not opened.

**Observations (information only; no criterion):** in the closed-loop blocks the guard was active far more often than in S1 (velocity clipped on 19.5% of ticks vs 1.6%; ceiling 6.7% vs 0.8%). Clutching was 8.9% vs 3–4% per block in S1, and tracking loss rose over the session (0.0% in the hand blocks, 2–9% in the decoder blocks). The counts stayed bounded (guard ceiling). Usability numbers come from a scratch script that reads trial spans, `tracked`, `clutched` and hand velocity only, with no acquisition times, cursor or decoded output.

**After the session (Willa):** questionnaire not yet recorded (arm fatigue, eye strain and perceived lag still to be given). Notes: not yet given.

## 2026-12-02 — Session S3 (H11a, day 508; simulated neural activity; I am the only participant)
Records: `sessions/S3/` (attempt 0). Three block reruns (blocks 1, 2 and 3).
Frozen code: HEAD 45006b4 (freeze c980ef2), clean tree at start. Recorded 18:43:42–19:25:51. Quiet check passed (idle 0.937 ≥ 0.70; no heavy or python/docker process; recorded load averages 11.8 / 6.4 / 5.0). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Latency self-test pass (compute p99.9 1.00 ms). Setup at the reference (0.034 image widths off; hand scale ratio 1.02).

**A3 camera preflight: pass** (10.0 s, 29.99 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 24 trials per H11a block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag.
- Practice (16): 0 / 0.00% / 0, no
- Calibration (60): 0 / 0.00% / 0, no
- Block 1 VK: 5 (20.8%) / 7.33% / 0, no. **Rerun** (> 20% of trials excluded).
- Block 2 VN: 5 (20.8%) / 7.47% / 0, no. **Rerun** (> 20%).
- Block 3 VN: 5 (20.8%) / 6.47% / 0, no. **Rerun** (> 20%).
- Block 4 VK: 4 (16.7%) / 4.59% / 0, no. Not rerun (≤ 20%).
- Block 1 VK rerun: 5 (20.8%) / 5.43% / 0, no. Also above 20%. The rule allows one rerun, so there is no further rerun.
- Block 2 VN rerun: 0 (0.0%) / 1.49% / 0, no
- Block 3 VN rerun: 0 (0.0%) / 0.28% / 0, no
- Reruns ran at the end of the session in block order; each first attempt is kept in the log (`rerun_of` in each rerun's meta). No missed ticks and no timing flag in any block.
- **Not given per block on purpose:** block minutes, speed clip, clutch and hand scale (they can stand in for performance on the late day). Per session below.
- **Encoder guard, session totals:** closed-loop blocks (7 attempts; 78,770 ticks): velocity-clipped 19,056 ticks (24.2%), any channel at the ceiling 7,085 ticks (9.0%), 9,935 channel-ticks at the ceiling (12.6% of ticks). Hand blocks (practice and calibration; 9,039 ticks): 283 (3.1%), 40 (0.4%), 44 (0.5%). Closed-loop speed clip 28.7% of driving ticks; clutch 10.8% of ticks (hand blocks 3.2% / 2.6%).

**Length:** 42.2 min wall clock (blocks 29.3, rests 7.5); **over the 30-min planning target** (three reruns). The target is for planning only; it is not a criterion.

**Calendar:** second session on 2026-12-02; started 2 h 34 min after S2 attempt 1 ended (16:09:37), so the 2-h gap holds.

**Blinding (amendment A1):** no block JSON contains a decoder name, condition or fingerprint. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (50314194…). The sidecar was hashed, not opened, and is not committed.

**Context (Willa):** not given. The request left the template's options unselected (stepped away during block 2 / hand leaving the camera view / other), so none is recorded here.

**Observations (information only; no criterion):** the first attempts of blocks 1–3 each lost 5 of 24 trials to tracking loss (6.5–7.5% of ticks); the reruns of blocks 2 and 3 lost none (≤ 1.5% of ticks), and block 1's rerun lost 5 again. In the closed-loop blocks the guard was active a little more often than in S2 (velocity clipped 24.2% vs 19.5% of ticks; ceiling 9.0% vs 6.7%; clutch 10.8% vs 8.9%). The counts stayed bounded (guard ceiling). Usability numbers come from the same scratch script as S2, which reads trial spans, `tracked`, `clutched` and hand velocity only, with no acquisition times, cursor or decoded output.

**After the session (Willa):** arm fatigue 3/10, eye strain 0/10, perceived lag 3/10. Notes: none given.

## 2026-12-03 — Session S4 (H11a, day 0; simulated neural activity; I am the only participant)
Records: `sessions/S4/` (attempt 0). Complete, no reruns.
Frozen code: HEAD 342520f (freeze c980ef2), clean tree at start. Recorded 18:17:04–18:30:08. Quiet check passed (idle 0.975 ≥ 0.70; no heavy or python/docker process; recorded load averages 2.8 / 5.8 / 4.8). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Latency self-test pass (compute p99.9 1.02 ms). Setup at the reference (0.044 image widths off; hand scale ratio 1.02).

**A3 camera preflight: pass** (10.0 s, 29.97 fps ≥ 25, tracking lost 0.0% of 449 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 24 trials per H11a block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag.
- Practice (16): 0 / 0.00% / 0, no
- Calibration (60): 0 / 0.00% / 0, no
- Block 1 IC: 0 (0.0%) / 0.06% / 0, no
- Block 2 RS: 0 (0.0%) / 0.00% / 0, no
- Block 3 RS: 0 (0.0%) / 0.00% / 0, no
- Block 4 IC: 0 (0.0%) / 0.00% / 0, no
- No reruns (no block above 20% excluded). Compute p99.9 0.30–0.34 ms in every block; late ≤ 0.014 ms; no missed ticks and no timing flag.
- **Not given per block on purpose:** block minutes, speed clip, clutch and hand scale. Per session below.
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 18,787 ticks): velocity-clipped 292 ticks (1.6%), any channel at the ceiling 98 ticks (0.5%), 148 channel-ticks at the ceiling (0.8% of ticks). Hand blocks (practice and calibration; 8,665 ticks): 99 (1.1%), 6 (0.1%), 10 (0.1%). Closed-loop speed clip 1.6% of driving ticks; clutch 3.3% of ticks (hand blocks 1.2% / 1.1%).

**Length:** 13.1 min wall clock (blocks 9.2, rests 3.4); within the 30-min planning target.

**Calendar:** first session on 2026-12-03; started 22 h 51 min after S3 ended (2026-12-02 19:25:51), so the 2-h gap holds.

**Blinding (amendment A1):** the code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (4607edb9…). The sidecar was hashed, not opened, and is not committed.

**Observations (information only; no criterion):** no trial was excluded in any block, and tracking loss was ≤ 0.06% of ticks throughout. Usability numbers come from the same scratch script as S2 and S3, which reads trial spans, `tracked`, `clutched` and hand velocity only, with no acquisition times, cursor or decoded output.

**After the session (Willa):** questionnaire not yet recorded: the request left the arm fatigue, eye strain and perceived lag fields as unfilled template placeholders ([0–10]), so no values are entered here. Notes: none given.

## 2026-12-03 — Session S5 (H11a, day 0; simulated neural activity; I am the only participant)
Records: `sessions/S5/` (attempt 0). Complete, no reruns.
Frozen code: HEAD e55d618 (freeze c980ef2), clean tree at start. Recorded 21:09:48–21:22:22. Quiet check passed (idle 0.978 ≥ 0.70; no heavy or python/docker process; recorded load averages 2.5 / 4.1 / 4.2). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Latency self-test pass (compute p99.9 1.00 ms). Setup at the reference (0.019 image widths off; hand scale ratio 1.04).

**A3 camera preflight: pass** (10.0 s, 29.97 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blocks** (codes only; 24 trials per H11a block; blinded usability, no outcomes). Columns: trials excluded (tracking lost on > 10% of a trial's ticks) / tracking lost (% of ticks) / missed ticks, timing flag.
- Practice (16): 0 / 0.00% / 0, no
- Calibration (60): 0 / 0.00% / 0, no
- Block 1 YR: 0 (0.0%) / 0.00% / 0, no
- Block 2 PL: 0 (0.0%) / 0.00% / 0, no
- Block 3 PL: 0 (0.0%) / 0.00% / 0, no
- Block 4 YR: 0 (0.0%) / 0.33% / 0, no
- No reruns (no block above 20% excluded). Compute p99.9 0.30–0.37 ms in every block; late ≤ 0.022 ms; no missed ticks and no timing flag.
- **Not given per block on purpose:** block minutes, speed clip, clutch and hand scale. Per session below.
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 17,704 ticks): velocity-clipped 410 ticks (2.3%), any channel at the ceiling 87 ticks (0.5%), 149 channel-ticks at the ceiling (0.8% of ticks). Hand blocks (practice and calibration; 9,060 ticks): 43 (0.5%), 9 (0.1%), 15 (0.2%). Closed-loop speed clip 2.4% of driving ticks; clutch 2.6% of ticks (hand blocks 0.5% / 1.3%).

**Length:** 12.6 min wall clock (blocks 8.9, rests 3.1); within the 30-min planning target.

**Calendar:** second session on 2026-12-03; started 2 h 39 min after S4 ended (18:30:08), so the 2-h gap holds.

**Blinding (amendment A1):** no block JSON has a `decoder` or `decoder_fingerprint` key. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (3b638806…). The sidecar was hashed, not opened, and is not committed.

**Blinding incident (analyst side, Claude, after S5):** while finding S6 in the schedule, Claude ran `grep` over `schedule/*.json`. That glob included the gitignored `schedule/key-sealed.json`, and the matching line (the whole sealed code→condition key, every session) was printed into Claude's tool output. Claude has seen the key. Claude has not repeated it in any write-up, commit or message. Willa did not run the command, and the output went to Claude's tool results, not to the chat. Records and outcomes are unaffected (no outcome had been computed). Whether this needs a decision-log entry, or changes who computes the unblinded analysis, is Willa's call.

**Observations (information only; no criterion):** no trial was excluded in any block, and tracking loss was ≤ 0.33% of ticks throughout. Usability numbers come from a scratch script that reads trial spans, `tracked`, `clutched` and hand velocity, plus timing and guard counters from the logs, with no acquisition times, cursor or decoded output. Run on S4, it reproduces S4's entry exactly.

**After the session (Willa):** questionnaire not yet recorded: the request left the arm fatigue, eye strain and perceived lag fields as unfilled template placeholders ([0–10]), so no values are entered here. Notes: none given (the notes field was an empty placeholder).

## 2026-12-04 — Session S6 (H11a, day 508; simulated neural activity; I am the only participant)
Records: `sessions/S6/` (attempt 0). Complete, no reruns.
Frozen code: HEAD 18a777a (freeze c980ef2), clean tree at start. Recorded 22:46:26–23:08:19. Quiet check passed (idle 0.961 ≥ 0.70; no heavy or python/docker process; recorded load averages 1.9 / 2.8 / 3.0). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Latency self-test pass (compute p99.9 0.96 ms). Setup at the reference (0.034 image widths off; hand scale ratio 1.13, within 0.85–1.15).

**A3 camera preflight: pass** (10.0 s, 30.07 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%). Before this, the camera check failed twice at 23 fps (Willa's note below). Under A3 a failed check is a refusal before anything is written to the session directory, not an attempt, so those two checks are not in `sessions/S6/`. Willa fixed it with more light.
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blinded usability, session level only** (Willa's request for S6: no per-block or per-code figures, so that none can stand in for a decoder; they are in the committed records but not summarised here). Trials are excluded when tracking is lost on > 10% of a trial's ticks.
- Hand blocks (practice 16 + calibration 60 trials; 9,822 ticks): 0 excluded; tracking lost 0.00% of ticks.
- Closed-loop blocks (4 blocks × 24 = 96 trials; 42,961 ticks): 8 of 96 excluded (8.3%); tracking lost 3.34% of ticks. No block was above the 20% block rule, so no reruns.
- Timing: 0 missed ticks and no timing flag in any block; compute p99.9 ≤ 0.37 ms; late ≤ 0.023 ms.
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 42,961 ticks): velocity-clipped 6,495 ticks (15.1%), any channel at the ceiling 2,072 ticks (4.8%), 2,732 channel-ticks at the ceiling (6.4% of ticks). Hand blocks (9,822 ticks): 13 (0.1%), 4 (0.0%), 4 (0.0%). Closed-loop speed clip 16.7% of driving ticks; clutch 9.7% of ticks (hand blocks 0.1% / 0.0%).

**Length:** 21.9 min wall clock (blocks 17.6, rests 3.2); within the 30-min planning target.

**Calendar:** first session on 2026-12-04; started 25 h 24 min after S5 ended (2026-12-03 21:22:22), so the 2-h gap holds.

**Blinding (amendment A1):** no block JSON has a `decoder` or `decoder_fingerprint` key. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (275a7913…). The sidecar was hashed, not opened, and is not committed. The schedule was read by exact path (`schedule/schedule.json`) only.

**Observations (information only; no criterion):** usability numbers come from the same scratch script as S5 (trial spans, `tracked`, `clutched` and hand velocity, plus timing and guard counters; no acquisition times, cursor or decoded output). Run on S5 again, it reproduces S5's entry exactly.

**After the session (Willa):** questionnaire not yet recorded: the request left the arm fatigue, eye strain and perceived lag fields as unfilled template placeholders ([0–10]), so no values are entered here. Notes: two camera-check failures at 23 fps before the run started; fixed with more light.

## 2026-12-06 — Session S7 (H11a, day 0; simulated neural activity; I am the only participant)
Records: `sessions/S7/` (attempt 0). Complete, no reruns.
Frozen code: HEAD 7ab6cb5 (freeze c980ef2), clean tree at start. Recorded 23:29:06–23:41:34. Quiet check passed (idle 0.971 ≥ 0.70; no heavy or python/docker process; recorded load averages 2.7 / 4.0 / 4.2). Environment: App Nap activity held, caffeinate running, Claude desktop app not running, no warnings. Latency self-test pass (compute p99.9 0.92 ms). Setup at the reference (0.036 image widths off; hand scale ratio 1.06, within 0.85–1.15).

**Before this run (Willa's note below):** one launch was stopped with Esc at the hand-position screen, before the camera check and calibration. The runner raises "stopped at the hand-position screen" in setup, before `run_session` creates the session directory, so nothing was written: no `sessions/S7/` files from it and no `sessions/_aborted/S7-a*` record. Under decision log line 94 (preflight stops before a session directory exists are not attempts) it is not an attempt, and this run is attempt 0. One camera check also failed at 23 fps (Willa's report; A3 refusals are printed, not logged). Under A3 that is a refusal, not an attempt.
**A3 camera preflight: pass** (10.0 s, 29.99 fps ≥ 25, tracking lost 0.0% of 450 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blinded usability, session level only** (as for S6: no per-block or per-code figures; they are in the committed records but not summarised here). Trials are excluded when tracking is lost on > 10% of a trial's ticks.
- Hand blocks (practice 16 + calibration 60 trials; 9,373 ticks): 0 excluded; tracking lost 0.00% of ticks.
- Closed-loop blocks (4 blocks × 24 = 96 trials; 16,922 ticks): 0 of 96 excluded (0.0%); tracking lost 0.11% of ticks. No block was above the 20% block rule, so no reruns.
- Timing: 0 missed ticks and no timing flag in any block; compute p99.9 ≤ 0.50 ms; late ≤ 0.016 ms.
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 16,922 ticks): velocity-clipped 424 ticks (2.5%), any channel at the ceiling 84 ticks (0.5%), 125 channel-ticks at the ceiling (0.7% of ticks). Hand blocks (9,373 ticks): 2 (0.0%), 12 (0.1%), 21 (0.2%). Closed-loop speed clip 2.5% of driving ticks; clutch 0.7% of ticks (hand blocks 0.0% / 0.9%).

**Length:** 12.5 min wall clock (blocks 8.8, rests 3.3); within the 30-min planning target.

**Calendar:** first session on 2026-12-06; started 48 h 21 min after S6 ended (2026-12-04 23:08:19), so the 2-h gap holds.

**Blinding (amendment A1):** no block JSON has a `decoder` or `decoder_fingerprint` key. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (cf72a8fa…). The sidecar was hashed, not opened, and is not committed. The schedule was read by exact path (`schedule/schedule.json`) only.

**Observations (information only; no criterion):** usability numbers come from the S5/S6 scratch script, changed to print session totals only (same inputs: trial spans, `tracked`, `clutched`, hand velocity, timing and guard counters; no acquisition times, cursor or decoded output). Run on S6, it reproduces S6's entry exactly.

**After the session (Willa):** questionnaire not yet recorded: the request left the arm fatigue, eye strain and perceived lag fields as unfilled template placeholders ([0–10]), so no values are entered here. Notes: accidental Esc at the hand-position screen before the start; one camera-check failure at 23 fps.

**Next:** S8, the last scheduled session (11 of 11).

## 2026-12-07 — Session S8 (H11a, day 0; simulated neural activity; I am the only participant)
Records: `sessions/S8/` (attempt 0). Complete, no reruns. This is the last scheduled session (11 of 11).
Frozen code: HEAD ca50da1 (freeze c980ef2), clean tree at start. Recorded 01:42:35–01:55:04. Quiet check passed (idle 0.958 ≥ 0.70; no heavy or python/docker process; recorded load averages 2.8 / 3.0 / 2.9). Latency self-test pass (compute p99.9 0.94 ms). Setup at the reference (0.022 image widths off; hand scale ratio 1.07, within 0.85–1.15).
**Environment deviation:** the runner recorded one warning: the Claude desktop app was running (pid 44512) during the session. The pre-session steps say to quit it and turn on Focus. App Nap activity was held and caffeinate was running. Timing was unaffected (see below), but the step was skipped and is reported here.
**A3 camera preflight: pass** (10.0 s, 29.97 fps ≥ 25, tracking lost 0.0% of 449 polls < 1%).
**A2 calibration quality: pass.** 0 of 60 calibration trials excluded (0.0% ≤ 10%).

**Blinded usability, session level only** (as for S6 and S7: no per-block or per-code figures). Trials are excluded when tracking is lost on > 10% of a trial's ticks.
- Hand blocks (practice 16 + calibration 60 trials; 9,564 ticks): 0 excluded; tracking lost 0.00% of ticks.
- Closed-loop blocks (4 blocks × 24 = 96 trials; 17,343 ticks): 3 of 96 excluded (3.1%); tracking lost 1.49% of ticks. No block was above the 20% block rule, so no reruns.
- Timing: 0 missed ticks and no timing flag in any block; compute p99.9 ≤ 0.38 ms. Late ≤ 0.021 ms in every block except calibration, whose largest late tick was 19.0 ms (below the flag threshold: not flagged, 0 missed).
- **Encoder guard, session totals:** closed-loop blocks (4 attempts; 17,343 ticks): velocity-clipped 261 ticks (1.5%), any channel at the ceiling 65 ticks (0.4%), 125 channel-ticks at the ceiling (0.7% of ticks). Hand blocks (9,564 ticks): 25 (0.3%), 7 (0.1%), 11 (0.1%). Closed-loop speed clip 1.5% of driving ticks; clutch 1.1% of ticks (hand blocks 0.3% / 1.5%).

**Length:** 12.5 min wall clock (blocks 9.0, rests 3.1); within the 30-min planning target.

**Calendar:** started 2 h 1 min after S7 ended (2026-12-06 23:41:34), so the 2-h gap holds (by 1 min).

**Blinding (amendment A1):** no block JSON has a `decoder` or `decoder_fingerprint` key. The code→condition identities are in the gitignored sidecar `decoder-identity-sealed.json`. Its sha256 matches session.json's `decoder_identity_sha256` (612bcf7d…). The sidecar was hashed, not opened, and is not committed. The schedule was not read for this entry.

**Observations (information only; no criterion):** usability numbers come from the S7 session-totals script (same inputs: trial spans, `tracked`, `clutched`, hand velocity, timing and guard counters; no acquisition times, cursor or decoded output). Run on S7, it reproduces S7's entry exactly.

**After the session (Willa):** questionnaire not yet recorded (arm fatigue, eye strain, perceived lag not given). No notes given.

**Next:** all 11 scheduled sessions are recorded. Unblinding and analysis wait for Willa's OK.
