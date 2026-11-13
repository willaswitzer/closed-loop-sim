# Experiment J in one page (DRAFT for Willa's review, 2026-11-12)

**The neural activity in this experiment is simulated, and I am the only participant.** Testing anyone else would need ethics approval. No session has run yet, so this page reports no outcomes.

## What the simulator is
A closed-loop brain–computer-interface simulator that runs on a laptop. A webcam tracks my hand (MediaPipe, about 30 frames per second). Every 20 ms, a model of real motor-cortex recordings turns my hand's velocity into simulated spike counts on 75 channels. A decoder reads only those counts and moves a cursor, and I steer it to targets in a centre-out task, correcting its errors as I go, as a BCI user would. Making a fist acts as a clutch, so I can re-centre my hand without moving the cursor.

## How the simulated neurons are built and checked
The encoding model is a Poisson GLM per channel, fit to monkey M's recordings from the public DANDI dataset 000688. It uses recent velocity, speed and position, plus a slowly varying shared noise term. A separate model is fit for each recording day, so "drift" means the real changes in those neurons across 508 days. The models were checked against held-out real data with five gates, defined before the first check:
- **G1, condition-averaged firing patterns:** fails (median r 0.31 against a threshold of 0.38).
- **G2, per-channel fit quality:** passes.
- **G3, mean firing rates:** passes, but only under a tolerance revised after the first run (0.10 plus the recording's own within-session drift). The revision is disclosed.
- **G4, shared noise structure:** fails. One noise factor is 2.5× too strong (limit 2×), which matters for comparing decoders.
- **G5, whether a decoder trained on real data reads the simulated data as well as the real data:** passes for day 0. **Day 508 misses it**: ratio 0.78 against a limit of 0.80, so its simulated neurons carry slightly less decodable signal than the real ones.

G1 and G4 are reported as known limits of the simulator. The model is also driven only by movement, so it lacks the planning activity of real cortex, which favours velocity-based decoders.

## Bugs caught before any real session, and their fixes
- **Smoke test:**
  - The camera setup gave no visual feedback. Fix: a live camera preview on the setup screens only.
  - The window froze during the timing self-test. Fix: the self-test keeps the window responsive.
  - Fist clips were written at the wrong frame rate. Fix: clips are saved at the measured frame rate.
- **Pilot 1:**
  - The hand velocity was saw-toothed, because the hand position was projected forward between camera frames, and it hit the encoder's speed limit on 6.6% of ticks. Fix: velocity computed from consecutive camera frames.
  - A fast movement sent the encoder into runaway feedback: counts exploded and pinned the cursor. Fix: a closed-loop guard that clips the input speed and caps each channel at 1.5 × the monkey's maximum observed count per 20 ms bin. It is tested, and its counts are logged every block.
- **Pilot 2:** my hand sat in a different place in the camera image than in Pilot 1, and I clutched about twice as often. Over the session my hand also came closer to the camera. Fix: a reference marker and a position-and-distance check before every block.
- **End-to-end dry run** (simulated user, after the fixes): a full H11b session and the first H11a session ran through the session code and the blinded analysis. It found no errors.

Pilot 2 met every pre-registered "pilot done" criterion, including timing, tracking, hand control, session length and fatigue.

## Pre-registration
Everything below was decided before any real session and is logged in an append-only decision log.
- **H11a (drift):** a fixed decoder's acquisition time rises across recording days while an adaptive, recalibrated decoder's does not. **Estimation only** (effects and confidence intervals, no verdict), because no late-day model passed every gate. Day 508 missed G5 and day 463 missed G2 and G3. It uses day 508, and 24 trials per block.
- **H11b (offline vs closed loop):** the offline R² ranking of the Wiener, Kalman and GRU decoders differs from their closed-loop ranking. **Estimation only**, because with the pilot's variability no feasible trial count reached 80% power (the best was 0.48). It uses 32 trials per block, to narrow the intervals.
- **Fixed in advance:**
  - Analysis code: written and tested on synthetic sessions before the freeze.
  - Blinding: conditions hidden behind random codes, with a sealed key checked by its hash.
  - Intervals: block bootstrap.
  - Sessions: always complete all scheduled trials; 30 minutes is a planning target, not a stop rule.

## Session plan
Ten sessions, at most two a day and at least 2 h apart:
- **C1 and C2 (H11b):** day 0; the three decoders in counterbalanced order.
- **One-time practice:** hand control only, right before S1.
- **S1–S8 (H11a):** S1 calibrates the fixed decoder on day 0. S2–S7 are three day-0 and three day-508 sessions in random order. S8 returns to day 0 as a learning check.
- **Session length:** each session includes a hand-control practice block and a 60-trial calibration, then the coded decoder blocks with 60 s rests. Expected length is about 15–25 minutes.

Before the first session: a latency-gate rerun on the final code, then the spec freeze.
