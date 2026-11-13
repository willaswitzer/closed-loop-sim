# Experiment J in one page (DRAFT for Willa's review, 2026-11-12)

**The neural activity in this experiment is simulated, and I am the only participant.** Testing anyone else would need ethics approval. No session has run yet, so this page reports no outcomes.

## What the simulator is
A closed-loop brain–computer-interface simulator on a laptop. A webcam tracks my hand (MediaPipe, about 30 frames per second). Every 20 ms, a model of real motor-cortex recordings turns my hand's velocity into simulated spike counts on monkey M's 75 recording channels (fewer are active on later days). A decoder reads only those counts and moves a cursor. I steer it to targets in a centre-out task and correct its errors, as a BCI user would. Making a fist is a clutch: I can re-centre my hand without moving the cursor.

**Online normalization, in every condition:** each channel's input to every decoder is re-centred causally by a running mean with a 60 s time constant (anchored at its calibration mean). Standard BCIs do this to absorb slow rate drift.

Task and fitting rules:
- **Clutched bins** are excluded from every decoder fit.
- **Hand position** is re-anchored at the start of every trial: the hand's current position maps to the centre.
- **Decoder blocks:** a trial times out after 10 s. After every trial, successful or not, the cursor resets to the centre and a fixed 0.5 s delay follows.
- **Calibration** (hand control): the cursor returns to the centre and holds there for 0.3 s before the next target. These return trials are logged but not analysed.

## How the simulated neurons are built and checked
For each recording day, a Poisson GLM per channel is fit to monkey M's recordings (DANDI 000688). It uses recent velocity, speed and position, plus a slowly varying shared noise term. "Drift" is the real change in those neurons across 508 days. Five gates against held-out real data were defined before the first check:
- **G1, condition-averaged firing patterns: fails** (median r 0.31; threshold 0.38).
- **G2, per-channel fit quality:** passes.
- **G3, mean firing rates:** passes, but only under a tolerance revised after the first run (0.10 plus the recording's own within-session drift). The revision is disclosed.
- **G4, shared noise structure: fails.** One noise factor is 2.5× too strong (limit 2×), which matters for comparing decoders.
- **G5, decodability:** a Wiener decoder with Experiment E's setting (40 lags, ridge α 1e5) is trained on that day's real training block. It is then scored (velocity R², mean of x and y) on the held-out test block, once fed real counts and once fed simulated counts. The gate requires simulated R² ≥ 0.8 × real R².
  - Day 0 passes: 0.479 vs 0.540 (0.89).
  - **Day 508 misses:** 0.325 vs 0.415 (0.78). Its simulated neurons carry slightly less decodable signal than the real ones.

G1 and G4 are known limits. The model is driven only by movement, so it lacks the planning activity of real cortex, which favours velocity-based decoders.

## Timing
The loop runs at 50 Hz. The latency gate runs real-time blocks with each decoder and checks that no tick runs more than 20 ms late:
- **Run 1 failed**, with rare 50–70 ms stalls while the Mac was in use; the cause is unproven.
- **Run 2 passed** with 0 missed ticks on an idle Mac.

It is rerun on the final code before the freeze, and every session logs per-tick timing.

## Bugs caught before any real session, and their fixes
- **Smoke test:**
  - The camera setup gave no visual feedback. Fix: a live preview on the setup screens only.
  - The window froze during the timing self-test. Fix: the self-test keeps the window responsive.
  - Fist clips were written at the wrong frame rate. Fix: clips are saved at the measured rate.
- **Pilot 1:**
  - The hand velocity was saw-toothed, because the hand position was projected forward between camera frames; it hit the encoder's speed limit on 6.6% of ticks. Fix: velocity from consecutive camera frames.
  - A fast movement sent the encoder into runaway feedback: counts exploded and pinned the cursor. Fix: a closed-loop guard that clips input speed and caps each channel at 1.5 × the monkey's maximum count per 20 ms bin. It is tested, and its counts are logged every block.
- **Pilot 2:** my hand sat elsewhere in the camera image than in Pilot 1, and I clutched about twice as often; over the session, my hand also came closer to the camera. Fix: a reference marker and a position-and-distance check before every block.
- **End-to-end dry run** (simulated user): an H11b session and the first H11a session ran through the session code and the blinded analysis. No errors.

Pilot 2 met every pre-registered "pilot done" criterion.

## Pre-registration
Everything below was decided before any real session and is logged in an append-only decision log.
- **H11a (drift): does refitting help beyond standard online normalization?** It compares a decoder fixed after session S1 with one refit every session, both normalized online, on acquisition time across recording days. **Estimation only** (effects and intervals, no verdict), because no late-day model passed every gate (day 508 missed G5; day 463 missed G2 and G3). It uses day 508, with 24 trials per block.
- **H11b (offline vs closed loop):** does the offline R² ranking of the Wiener, Kalman and GRU decoders differ from their closed-loop ranking? **Estimation only**, because at the pilot's variability no feasible trial count reached 80% power (the best was 0.48). It uses 32 trials per block, to narrow the intervals.
- **Intervals:** a block bootstrap (runs of 4 trials, sessions resampled). Small-sample t intervals on the session-level estimates are reported beside it: H11a df 5, H11b df 1. H11b's bootstrap intervals are explicitly **conditional on its two sessions** (within-session uncertainty only).
- **Also fixed in advance:**
  - Analysis code: tested on synthetic sessions before the freeze.
  - Blinding: conditions behind random codes, with a sealed key checked by its hash.
  - Sessions: always complete all scheduled trials; 30 minutes is a planning target, not a stop rule.

## Session plan
Ten sessions, at most two a day and at least 2 h apart:
- **C1 and C2 (H11b):** day 0; the three decoders in counterbalanced order.
- **One-time practice:** hand control only, right before S1.
- **S1–S8 (H11a):** S1 calibrates the fixed decoder on day 0. S2–S7 are three day-0 and three day-508 sessions in random order. S8 returns to day 0 as a learning check.
- **Session length:** each session has a practice block and a 60-trial calibration, then the coded decoder blocks with 60 s rests. Expected length is 15–25 minutes.
