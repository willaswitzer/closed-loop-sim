# Closed-loop BCI simulator, run on myself (Experiment J)

**The neural activity in this project is simulated.** A webcam tracks my hand (MediaPipe). An encoding model fit to monkey M's recordings (DANDI 000688, version `0.250122.1735`; electrode-pooled channels as in motor-decoding's Experiment E) turns my hand velocity into synthetic neural activity every 20 ms. A decoder reads that activity and moves a cursor to targets, so I steer through the decoder and correct its errors as a BCI user does.

I am the only participant. Testing anyone else needs ethics approval through a lab or course.

This repo only reads `~/motor-decoding` (its NWB files and frozen specs). It never writes there.

## Pre-registered hypothesis

**H11** (from motor-decoding `docs/plan.md`, quoted exactly): "In a closed-loop simulator run on myself, an adaptive decoder keeps target-acquisition time stable across days while a fixed decoder's time rises, and offline R² ranks the decoders differently from closed-loop performance."

*Amendment 2026-11-11 (definition and split, set before any session, pilot or encoding fit):*
- **"Days"** means simulated recording days: the days elapsed since 2014-02-03 of the monkey M session each encoding model is fit to (here 0, 14, 32, 144, 303, 463, 508). It does not mean the calendar days on which I run sessions.
- **H11 is reported as two verdicts, with no combined verdict:**
  - **H11a (drift):** the fixed decoder's target-acquisition time rises across recording days, and the adaptive decoder's stays stable.
  - **H11b (offline vs closed-loop):** the ranking of Wiener, Kalman and GRU by offline R² differs from their ranking by closed-loop acquisition time.
- Decision rules: `docs/specs/experiment-j-v1.md` once frozen; until then the draft is `docs/design-v0.md`.

## Status

- 2026-11-11: design v0 drafted and choices made (`docs/design-v0.md`). Build and dry-run tests in progress. No pilot or session has been run.
