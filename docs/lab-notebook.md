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
