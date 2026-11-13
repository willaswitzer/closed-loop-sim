# Experiment J in one page (DRAFT for Willa's review, 2026-11-12)

**The neural activity in this experiment is simulated, and I am the only participant.** Testing anyone else would need ethics approval. No session has run yet, so this page reports no outcomes.

## What the simulator is
A closed-loop brain–computer-interface simulator on a laptop. A webcam tracks my hand (MediaPipe, about 30 frames per second). Every 20 ms, a model of real motor-cortex recordings turns my hand's velocity into simulated spike counts on monkey M's 75 recording channels (fewer are active on later days). A decoder reads only those counts and moves a cursor, which I steer to targets in a centre-out task, correcting its errors. A fist is a clutch, so I can re-centre my hand without moving the cursor.

**Online normalization, in every condition:** each channel's decoder input is re-centred by a causal 60 s running mean (anchored at its calibration mean), as standard BCIs do to absorb slow rate drift.

Task and fitting rules:
- **Clutched bins** are excluded from every decoder fit.
- **Hand position** is re-anchored at the start of every trial: the hand's current position maps to the centre.
- **Decoder blocks:** trials time out after 10 s; after every trial the cursor resets to the centre, then a fixed 0.5 s delay.
- **Calibration** (hand control): the cursor returns to the centre and holds 0.3 s before each target (return trials not analysed).

## How the simulated neurons are built and checked
For each recording day, a Poisson GLM per channel is fit to monkey M's recordings (DANDI 000688). It uses recent velocity, speed and position, plus a slowly varying shared noise term. "Drift" is the real change in those neurons across 508 days. Five gates against held-out real data were defined before the first check:
- **G1, condition-averaged firing patterns: fails** (median r 0.31; threshold 0.38).
- **G2, per-channel fit quality:** passes.
- **G3, mean firing rates:** passes, but only under a tolerance revised after the first run (0.10 plus the recording's own within-session drift). The revision is disclosed.
- **G4, shared noise structure: fails.** One noise factor is 2.5× too strong (limit 2×), which matters for comparing decoders.
- **G5, decodability:** a Wiener decoder (Experiment E's setting: 40 lags, ridge α 1e5) is trained on that day's real training block, then scored (velocity R², mean of x and y) on the held-out test block fed real and, separately, simulated counts. Gate: simulated R² ≥ 0.8 × real R².
  - Day 0 passes: 0.479 vs 0.540 (0.89).
  - **Day 508 misses:** 0.325 vs 0.415 (0.78): its simulated neurons carry slightly less decodable signal.

G1 and G4 are known limits. The model is driven only by movement, so it lacks the planning activity of real cortex, which favours velocity-based decoders.

## Timing
The latency gate runs real-time 50 Hz blocks with each decoder; no tick may run more than 20 ms late. **Run 1 failed** (rare 50–70 ms stalls while the Mac was in use; cause unproven). **Run 2 passed** on an idle Mac (0 missed ticks). It is rerun on the final code before the freeze; sessions log per-tick timing.

## Bugs caught before any real session, and their fixes
- **Smoke test:**
  - The camera setup gave no visual feedback. Fix: a live preview on the setup screens only.
  - The window froze during the timing self-test. Fix: the self-test keeps the window responsive.
  - Fist clips were written at the wrong frame rate. Fix: clips are saved at the measured rate.
- **Pilot 1:**
  - Saw-toothed hand velocity (position projected forward between camera frames) hit the encoder's speed limit on 6.6% of ticks. Fix: velocity from consecutive frames.
  - A fast movement sent the encoder into runaway feedback that pinned the cursor. Fix: a tested closed-loop guard that clips input speed and caps each channel at 1.5 × the monkey's maximum count per 20 ms bin, logged every block.
- **Pilot 2:** my hand sat elsewhere in the image than in Pilot 1 (twice the clutching) and drifted closer to the camera. Fix: a position-and-distance check against a reference before every block.
- **End-to-end dry run** (simulated user): an H11b and an H11a session through the session code and blinded analysis; no errors.

Pilot 2 met every pre-registered "pilot done" criterion.

## Pre-registration
Decided before any real session; logged in an append-only decision log.
- **H11a (drift): does refitting help beyond standard online normalization?** A decoder fixed after S1 versus one refit every session, both normalized online, on acquisition time across recording days. **Estimation only** (effects and intervals, no verdict): no late-day model passed every gate (508 missed G5; 463 missed G2 and G3). Day 508, 24 trials per block.
- **H11b (offline vs closed loop):** does the offline R² ranking of the Wiener, Kalman and GRU decoders differ from their closed-loop ranking? **Estimation only:** at the pilot's variability no feasible trial count reached 80% power (best 0.48). 32 trials per block, to narrow the intervals.
- **Intervals:** a block bootstrap (runs of 4 trials, sessions resampled). Small-sample t intervals on the session-level estimates are reported beside it: H11a df 5, H11b df 2. H11b's bootstrap intervals are explicitly **conditional on its three sessions** (within-session uncertainty only).
- **Also fixed in advance:**
  - Analysis code: tested on synthetic sessions before the freeze.
  - Blinding: conditions behind random codes, with a sealed key checked by its hash.
  - Sessions: always complete all scheduled trials; 30 minutes is a planning target, not a stop rule.

## Session plan
Eleven sessions, at most two a day and at least 2 h apart:
- **C1–C3 (H11b):** day 0; the three decoders in counterbalanced order, each first in one session (C3 was added before the freeze so the t interval has df 2).
- **One-time practice:** hand control only, right before S1.
- **S1–S8 (H11a):** S1 calibrates the fixed decoder on day 0. S2–S7 are three day-0 and three day-508 sessions in random order. S8 returns to day 0 as a learning check.
- **Each session:** a practice block, a 60-trial calibration, then the coded decoder blocks with 60 s rests; about 15–25 minutes.
