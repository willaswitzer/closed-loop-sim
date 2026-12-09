# Closed-loop BCI simulator, run on myself (Experiment J)

> **The neural activity in this project is simulated, and I am the only participant.** No real neural signals were recorded or decoded. The simulator turns my tracked hand movements into synthetic spikes from an encoding model fit to a monkey's recordings.

## Results and deviations

- **Results:** stated only in motor-decoding's frozen claims wording, **v22**: `docs/specs/phase1-claims-wording-v22.md` in [motor-decoding](https://github.com/willaswitzer/motor-decoding), frozen at commit `b0d2bd7`, sha256 `cbf4128e62965ac793d68abebc2db0e2e9b05f9b42583e8316ffe9fc8bd71b00`. v22 is v21 (b3943e5) unchanged, plus Experiment J limitation (8): "Model structure is confounded with recording day in H11a (not a deviation): the day-508 encoding model differs from day 0's in structure as well as in the recording it was fit to." The decision-log note on day 508's terms is in 23b80ea. H11a and H11b are estimation only, with no verdicts. The unblinded output is `results/analysis.json` and `results/report.md` (f85f489), and the figures are in `results/figures/` (a0bc4ce).
- **Deviations from the frozen spec (c980ef2):** all 15 are listed in [`docs/deviations-j.md`](docs/deviations-j.md), each citing its decision-log entry or commit.
- **Blinding files, published after unblinding** (2026-12-07 02:03:27 −0500): `schedule/key-sealed.json` and the 12 `decoder-identity-sealed.json` sidecars. The checks are in the decision log (2026-12-07 12:45 entry).

**The neural activity in this project is simulated.** A webcam tracks my hand (MediaPipe). An encoding model fit to monkey M's recordings (DANDI 000688, version `0.250122.1735`; electrode-pooled channels as in motor-decoding's Experiment E) turns my hand velocity into synthetic neural activity every 20 ms. A decoder reads that activity and moves a cursor to targets, so I steer through the decoder and correct its errors as a BCI user does.

I am the only participant. Testing anyone else needs ethics approval through a lab or course.

This repo only reads motor-decoding (its NWB files and frozen specs) and never writes there. It looks for the checkout in `$MOTOR_DECODING_ROOT`, or by default in `../motor-decoding` next to this repo.

## Pre-registered hypothesis

**H11** (from motor-decoding `docs/plan.md`, quoted exactly): "In a closed-loop simulator run on myself, an adaptive decoder keeps target-acquisition time stable across days while a fixed decoder's time rises, and offline R² ranks the decoders differently from closed-loop performance."

*Amendment 2026-11-11 (definition and split, set before any session, pilot or encoding fit):*
- **"Days"** means simulated recording days: the days elapsed since 2014-02-03 of the monkey M session each encoding model is fit to (here 0, 14, 32, 144, 303, 463, 508). It does not mean the calendar days on which I run sessions.
- **H11 is reported as two verdicts, with no combined verdict:**
  - **H11a (drift):** the fixed decoder's target-acquisition time rises across recording days, and the adaptive decoder's stays stable.
  - **H11b (offline vs closed-loop):** the ranking of Wiener, Kalman and GRU by offline R² differs from their ranking by closed-loop acquisition time.
- Decision rules: `docs/specs/experiment-j-v1.md` once frozen; until then the draft is `docs/design-v0.md`.

*Amendment 2026-11-11 (2), before any pilot or session (Willa; decision log):*
- **"Days" for H11a now means two recording days:** day 0 and a late day L (508, or the latest recording day whose encoding model passes all gates if day 508's fails; the report names the day used and why). The endpoint design is S1 on day 0, then three sessions on day 0 and three on day L in random order, and S8 on day 0. The rest of the definition is unchanged: simulated recording days, not calendar days.
- **H11a's verdict:** the fixed decoder's time rises and the fixed-minus-adaptive slope difference (the interaction) is resolved. The adaptive decoder's stability (non-inferiority within +δ) is reported descriptively, outside the verdict.
- **Estimation only:** H11a and H11b are each confirmatory only if the pre-freeze power decision gives ≥ 80% power. For H11a that power is computed at half the simulated effect. Otherwise the hypothesis is reported as estimates with CIs and no verdict.

*Amendment 2026-11-12 (Willa; decision log), before any pilot or session:*
- **H11a is estimation only** (effect with CI, no verdict): no late-day encoding model qualified under the pre-registered rule. The late day is 508, whose model fails one gate (G5).
- **Online normalization:** every decoder, fixed and adaptive, gets causal per-channel running-mean subtraction (60 s EMA, initialized from its calibration block). So H11a asks **whether refitting the decoder helps beyond standard online normalization**, not whether it helps against un-normalized drift.
- After an outward timeout, the cursor resets to the center (untimed).

## Status

- **Complete. The neural activity is simulated; I am the only participant.**
- **Spec frozen 2026-11-13** at `c980ef2` (`docs/specs/experiment-j-v1.md`).
- **All 11 sessions run** (C1–C3, S1–S8) between 2026-11-13 and 2026-12-07, plus two aborted attempts, C2-a0 (aborted under A2) and S2-a0 (aborted by Esc). Their records are in `sessions/_aborted/`.
- **Unblinded 2026-12-07 02:03:27 −0500.** Results: `results/` (f85f489, figures a0bc4ce).
- **Results and limits:** motor-decoding claims wording v22 (see "Results and deviations" above).
- **15 deviations** from the frozen spec: `docs/deviations-j.md`.
- **2026-12-09: Experiment J-S spec frozen** (`docs/specs/experiment-js-v1.md`, sha256 b7b9a8934158; decision log 2026-12-09).
- **2026-12-09: Experiment J-S spec v2 frozen** (`docs/specs/experiment-js-v2.md`, sha256 56cb8d3bd028; decision log 2026-12-09): K1 became a tolerance check (relative 1e-10, set after the K1 diagnosis showed bit-level noise only), the existing cells use J's stored models, and each new cell is fit twice and must be bit-identical. No J-S outcome had been computed at the freeze. It is an offline 2 × 2 decomposition (recording day 0/508 × encoding structure S0/S508) of the confound in J limitation (8), estimation only, with no verdict; it does not re-decide or re-estimate H11a. No J-S outcome had been computed at the freeze.

### History (superseded; status lines as written before the sessions)

> - **2026-11-13: spec frozen** at `c980ef2862` (`docs/specs/experiment-j-v1.md`), after latency gate run 4 passed on the final code. Schedule generated once and committed (`schedule/schedule.json`; the sealed key is gitignored). 11 sessions: C1–C3, the practice, S1–S8. The neural activity is simulated; I am the only participant.
> - 2026-11-11: design v0 drafted and choices made (`docs/design-v0.md`; amendments in its §11; decisions in `docs/decision-log.md`). No pilot or session has been run.
> - Step 2 (build and dry-run tests) in progress. Open before the pilot:
>   - J-19 option (c), one round: rebuild with position/acceleration terms and re-check all gates once (after motor-decoding's E run); then J-5 selection and the J-16 power check on the final model;
>   - the latency gate, right before the pilot on a quiet machine;
> - Pilot protocol (step 3): `docs/pilot-protocol.md`; the pilot command implements it (`sim/pilot.py`). Aborted-session redos: `sim/attempts.py`.
> - Analysis of the 11 sessions (C1–C3, S1–S8) written and tested on synthetic sessions only (`analysis/final.py`, `tests/test_final_analysis.py`); frozen with the spec.
> - Later recording days stay blind until E's monkey-M verdicts are committed (J-0).

## Layout

```
sim/          simulator: data (read-only loader), encoding, decoders, task, loop, hands, tracking,
              display, schedule, protocol, dryrun, runner, build_encoding, guards, config
analysis/     outcomes, decision rules, report; final.py = the analysis of the 11 sessions
checks/       known-answer checks and pre-freeze runs, each writing a committed JSON
models/       encoding/day<d>.npz + manifest (committed); mediapipe/ (downloaded, hash-checked)
vendor/       motor-decoding code, byte-identical to a pinned commit (PROVENANCE.md)
tests/        pytest suite (dry-run mode, no webcam)
docs/         design, pilot protocol, decision log, lab notebook
```

## Reproduce (dry run, no webcam)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
curl -L -o models/mediapipe/hand_landmarker.task <URL in sim/tracking.py>   # sha256 checked
.venv/bin/python -m pytest -q
.venv/bin/python -m sim.dryrun --driver simulated-user
```

## Reproduce the unblinded analysis

The analysis reads only this repo's `sessions/` and `schedule/` (the sealed key included). It needs no webcam and no motor-decoding data.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python -m analysis.final --unblind --out /tmp/j-repro    # analysis.json, report.md
.venv/bin/python -m analysis.figures --in /tmp/j-repro             # figures in /tmp/j-repro/figures
```

Compare the output with `results/`. On 2026-12-07 (commit 7a487b1), `analysis.json` matched the committed file in every field except `provenance.git_head` and `provenance.run_at`. `report.md` differed only in commit hashes. Writing into `results/` itself requires a clean tree. `analysis/final.py` is byte-identical to the freeze commit (c980ef2), and the output records the sha256 of every analysis file.

Tests that read monkey M's data need motor-decoding with DANDI 000688 downloaded (see its README), at `$MOTOR_DECODING_ROOT` or `../motor-decoding`. 
