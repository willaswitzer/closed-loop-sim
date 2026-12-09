# Experiment J-S — spec v2 (2026-12-09)

**Status: frozen with Willa's OK (decision log, 2026-12-09).** v2 is frozen v1 (sha256 b7b9a8934158…, commit 8bde189) with only the four changes Willa set after the K1 diagnosis ("Changes in v2" below). Under v1, K2 passed (1bcf080) and K1 failed (abd1ed7); the diagnosis (`checks/js_k1_diagnose.json`, 0a54a1d) classified the failure as bit-level noise. No new encoding model has been fit and no J-S outcome has been computed.

**The neural activity in this experiment is simulated**, from encoding models of monkey M's recordings (DANDI 000688) driven by my logged hand movements. **I (Willa) am the only participant.** Everything here is **offline**: logged hand kinematics are replayed through encoding models and decoders, with no closed loop.

**Purpose.** This is an offline decomposition of the confound recorded as limitation (8) of Experiment J (motor-decoding claims v22/v23, J limitations): day 508's encoding model differs from day 0's in **recording day** and also in **structure** (terms, lead τ, latent dimension k), so H11a cannot separate the two. J-S crosses the two factors offline. **It is estimation only, with no verdict, and it does not re-decide or re-estimate H11a.** H11a's estimates, intervals and limitations stand exactly as in the claims. J-S says nothing about acquisition time.

## Design: 2 × 2

| | Structure S0 (day 0's selected structure) | Structure S508 (day 508's selected structure) |
|---|---|---|
| **Recording day 0** | **exists:** `models/encoding/day0.npz`, fingerprint `e0207512cab1c107` (commit 53130e1) | **new fit** |
| **Recording day 508** | **new fit** | **exists:** `models/encoding/day508.npz`, fingerprint `4afd22c5f9e9a87d` (commit 3e2a0a5) |

- **S0:** terms `pos` (position), τ = 6 bins, L = 20 lags, k = 10 latent factors (read from `day0.npz`).
- **S508:** terms `acc` + `pos` (acceleration and position), τ = 4 bins, L = 20, k = 4 (read from `day508.npz`).
- **"Structure"** means exactly (terms, τ, L, k). Both existing models have L = 20, so L does not vary. Everything else is **fit to the cell's recording day**: the GLM weights b and W, the latent loadings A, the AR coefficient ρ, and the shared-noise scale. So a "recording effect" at a fixed structure includes the day's refitted parameters, which is what changes when the same structure is fit to a different day.
- **The existing cells use J's stored models, not refits** (v2): (day 0, S0) is `models/encoding/day0.npz` (53130e1) and (day 508, S508) is `models/encoding/day508.npz` (3e2a0a5), loaded through `build_encoding.load_for_day` with their fingerprints checked. K1's refits of these cells are checks of the fitting method only and are never used as cells.
- The speed, position and acceleration clips come from day 0 for every model, as in J (`sim/build_encoding.py`). The rate ceiling is the recording day's (`models/encoding/rate_ceiling.json`, via `rate_ceiling.ceiling_for`).

## Fitting the two new cells

- **Code:** the existing fitting code, unchanged: `sim/encoding.EncodingModel.fit`, called exactly as `sim/build_encoding.build(day)` calls it (same data, splits, clips, `seed=0`, `refine=8`), except that the structure is **fixed instead of selected** by passing one-element grids: `term_sets=(terms,)`, `lead_grid=(τ,)`, `lag_grid=(20,)`, `k_grid=(k,)`. With one-element grids the grid-edge extensions in `fit` never fire, so validation selects nothing. No file under `sim/` is edited.
- **Storage:** `models/encoding_js/day{d}_{S}.npz` with `meta["source"] = "fit"` and `meta["js_structure"]`. They are **not** added to `models/encoding/manifest.json`, so no session can ever load them (`build_encoding.load_for_day` refuses unlisted models).
- **Known-answer check before any new fit (K1, reproduction; v2):** the same fixed-structure call is run twice at each of the two existing cells, each refit in its own process. K1 passes only if all of the following hold, and **if any fails, stop and report to Willa; fit nothing new**:
  1. each refit matches the stored model within relative 1e-10 per parameter, for each of b, W, A and ρ: max |Δ| / max |stored| ≤ 1e-10, with the same structure (terms, τ, L, k) and the same silent channels;
  2. every G1–G5 number of each refit (the gates' numeric outputs) equals the stored model's, computed in the same run, when both are rounded to 3 decimals;
  3. each refit's G1–G5 pass/fail equals the stored model's;
  4. the two refits of a cell are bit-identical to each other (same fingerprint, and b, W, A, ρ equal bit for bit).

  This checks that the fixed-structure path is the fitting method that built J's models; it checks the method, not outcomes. The tolerance was set after the K1 diagnosis ("Changes in v2").
- **Convergence (defined here because `fit_poisson` stops silently after 50 Newton iterations):** a new fit has converged if all of the following hold:
  1. `EncodingModel.fit` returns without an exception (the shared-noise scale must be bracketed, or `fit` raises `RuntimeError`);
  2. every parameter is finite and 0 < ρ < 1;
  3. a Newton step recomputed at the returned GLM coefficients (the formula in `fit_poisson`, in a separate check script) has max |step| < 1e-6 on every live channel.

  The same three criteria are computed for the two existing models and reported as a reference.
- **Each new cell is fit twice** (v2), each fit in its own process. The two fits must be bit-identical (same fingerprint, and b, W, A, ρ equal bit for bit), **or stop and report; nothing further runs.** The first fit is the one saved and used.
- **If a new fit fails to converge:** the cell is reported as "not fit", with the failing criterion. There is **no** retry with other settings, more iterations, damping or another seed, and no change to the fitting code. Estimands that need the missing cell are reported as "not estimable (cell not fit)". Those that do not need it are still reported: the recording effect at the other structure, and the structure effect at the other day. Any second attempt needs a v2 of this spec with Willa's OK **before any J-S outcome is read**.
- **Fit checks, descriptive only:** gates G1–G5 (`checks/encoding_known_answer.py`, revision-2 definitions, unchanged) are rerun for each new model on its recording day's Experiment A test block, through a thin wrapper that passes the model in place of `load_for_day`. That test block has already been used by J's gates. **No gate decides anything:** a cell is never dropped, refit or reweighted for failing a gate, and the gate table is reported next to the estimands. For reference, J's results for the existing cells are: day 0 fails G1 and G4 (G3 only under the revised tolerance); day 508 fails G5 (0.78 < 0.80).

## Inputs (rule fixed now)

- **Source:** the hand-mode calibration blocks (`sessions/S{1..8}/01_calibration.npz` and `.json`) of the completed attempts of S1–S8. That is 8 blocks of 60 outward trials, recorded 2026-11-13 to 2026-12-07.
  - Excluded: C1–C3 (H11b sessions), practice blocks, closed-loop decoder blocks, and the aborted attempts in `sessions/_aborted/`.
  - **Why:** in hand mode the cursor follows the hand, so the logged kinematics do not depend on the session's encoding model or decoder. Every cell can therefore be driven by the same trajectories. Decoder blocks are closed loop, so the hand there reacts to the decoder in use. These are H11a's sessions, under one task rule (center hold, return trials).
- **Encoder input per tick, rebuilt from the logs exactly as `sim/loop.py` built it:** velocity `hand_vel` if `tracked` and not `clutched`, else 0; position `intended_pos`. Each cell's `Simulator` runs with `guard=True` and the recording day's ceiling, as in the loop.
- **Known-answer check before any new fit (K2, replay identity):** re-driving each of the 8 blocks through its own session's model (day 0 or 508, existing) with the logged `enc_seed` must reproduce the logged `counts` and `smoothed` arrays bit for bit, in 8 of 8 blocks. **If any block differs, stop and report; run nothing further.**
- **Labels:** `hand_vel` (cm/s), as in J's fits. **Trial labels:** J's `_calibration_trial_labels` rule (the outward trial in progress or last started).
- **Split, J's offline convention (H11b, `sim/protocol.py`):** the first 75% of each block's bins are the fit segment, and the last 25% are held out. All scores are on held-out bins of blocks **S2–S8 (7 blocks)**. S1 is not scored, because J's fixed decoder was calibrated on S1's whole calibration block.

## Spike generation

- **Seed:** `JS_SEED = 20261209`. For block j (1–8) and repeat r (0..R−1) the `Simulator` seed is `SeedSequence([JS_SEED, j, r])`. **The same seed is used in all four cells** (common random numbers), which reduces Monte-Carlo noise in the contrasts. The latent stream's dimension differs between structures, so its draws are not common across them.
- **Repeats:** R = 20 per block per cell.
- **Monte-Carlo check (stated now):** for every estimand, the MC standard error is SD over repeats of the per-repeat estimand ÷ √R. MC noise counts as negligible if MC SE ≤ 0.1 × the half-width of that estimand's bootstrap 95% CI. If any estimand fails at R = 20, R doubles to 40, then once more to 80; the R used and every MC SE are reported. If it still fails at 80, the failing estimands are reported with their MC SE and flagged "MC noise not negligible". R is never raised after that.

## Decoders (J's frozen decoder code, `sim/decoders.py`, unchanged)

- **Fixed:** H11a's fixed velocity Kalman, loaded unchanged from `sessions/fixed_decoder.pkl`. It was calibrated in J on S1's calibration block under day 0 / S0. Its fingerprint must equal S1's recorded `fixed_fingerprint`, or the run stops. One decoder is used for all cells.
  - Alternative, not taken: refitting it on regenerated S1 spikes. That would no longer be H11a's decoder.
- **Adaptive:** for each cell, block and repeat, `decoders.fit("Kalman", X, y, pos, fit_mask = first 75%, clutched = logged)`, with J's frozen hyperparameters (`HYPER["Kalman"]`: velocity state, lag 0, q_scale 0.3, r_shrink 0). It is fit on that cell's own calibration data: the block's fit segment, simulated under that cell.
  - Unlike J's adaptive decoder, which was refit on the whole block, it sees 75% (limits).
- **Prediction:** `decoders.batch_predict(decoder, X)` over the whole block, which includes J's causal online normalization (60 s EMA from the decoder's calibration mean, started at block start). Held-out bins are then scored.

## Metrics, per cell, decoder and repeat (on held-out bins of S2–S8)

**Offline R² is primary; offline log-error is secondary** (Willa). Both are reported for every estimand, R² first.

- **Offline R² (primary):** J's offline statistic. Sufficient statistics per run of held-out trials (`analysis/rules.offline_runs`) are pooled over the 7 blocks, and R² is taken as the mean over the two axes of 1 − SSE/SST (`rules._r2_from`, as in J's H11b). The cell value is the mean over repeats.
- **Offline log-error (secondary;** defined here, as J has no such metric): for each held-out outward trial, the natural log of the root-mean-square velocity error (cm/s) over that trial's held-out bins, `log sqrt(mean_t |v̂(t) − v(t)|²)`. The cell value is the mean over held-out trials, then over repeats. Lower is better.

## Estimands (estimation only; no verdict)

For each decoder (fixed, adaptive) and each metric M (R², log-error), with M(d, S) the cell value:

1. **Cell values:** M(0, S0), M(0, S508), M(508, S0), M(508, S508).
2. **Recording effect at each fixed structure:** M(508, S) − M(0, S), for S = S0 and S = S508.
3. **Structure effect at each fixed day:** M(d, S508) − M(d, S0), for d = 0 and d = 508.
4. **Interaction:** [M(508, S508) − M(0, S508)] − [M(508, S0) − M(0, S0)].
5. **Total change:** Δ = M(508, S508) − M(0, S0), the offline counterpart of the contrast J's H11a could make.
6. **Share of the total change attributable to structure:**
   - Primary: the average of the two orderings, [ (M(0, S508) − M(0, S0)) + (M(508, S508) − M(508, S0)) ] / (2Δ).
   - Both orderings are reported on their own: structure first, (M(0, S508) − M(0, S0)) / Δ; day first, (M(508, S508) − M(508, S0)) / Δ.
   - The share is **reported only if the 95% CI of Δ excludes 0**. Otherwise it is "not estimable (total change not resolved from 0)", with no point value. The share is not bounded to [0, 1]; a value outside that range is reported as it is.

**Intervals.** Bootstrap with 10,000 resamples and 95% percentile intervals.
- **What is resampled:** runs of 4 consecutive held-out outward trials (J's `RUN_LEN`), with replacement, within each of the 7 blocks.
- **Paired:** the same run indices are used for all four cells, both decoders and every repeat, because the kinematics are identical across cells.
- **Not resampled:** blocks (they are fixed), the encoding-model fits (one per cell), the fixed decoder, and repeats (they are averaged within each resample; MC noise is handled by the Monte-Carlo check above).
- So the intervals cover trial-to-trial variation in my kinematics within these 7 blocks, plus spike noise averaged over R repeats. They do not cover variation across sessions, recording pairs or refits of the encoding models.
- Run lengths 2 and 8 are reported as a descriptive sensitivity check, as in J.

**Wording, fixed now.** Every sentence starts from or carries "offline, with simulated activity". "Resolved" means the 95% CI excludes 0; otherwise the phrase is "not resolved from 0".
- Cell: "Offline, with simulated activity, the {fixed/adaptive} Kalman's R² on held-out hand-mode trials is X [CI] at recording day d under structure S."
- Recording effect: "Holding the encoding structure at S, moving the recording day from 0 to 508 changes the {decoder}'s offline R² by X [CI]."
- Structure effect: "Holding the recording day at d, moving from day 0's to day 508's encoding structure changes the {decoder}'s offline R² by X [CI]."
- Interaction: "The recording effect differs between the two structures by X [CI]."
- Share: "Of the offline change from (day 0, S0) to (day 508, S508), a share X [CI] is attributable to the change in encoding structure (average of the two orderings; structure first X₁, day first X₂)."
- The same sentences are used for log-error, with "log-error" in place of "R²".

**Never:**
- that J-S re-decides, re-estimates, corrects or explains H11a;
- that any part of H11a's acquisition-time slowdown "is due to" structure or recording;
- any statement in acquisition time, closed-loop performance or bits/s;
- "real", "neural drift" or "the monkey's" without "simulated";
- any generalization beyond this recording pair, these models and this participant;
- a verdict word ("supported", "confirmed").

## Run order (after the freeze only)

Each step is committed code run on a clean tree, and its outputs are committed before the next step.
1. **K2 (replay identity):** 8 of 8 blocks bit-identical, or stop.
2. **K1 (fixed-structure reproduction, v2):** 2 of 2 cells pass criteria 1–4 (4 refits), or stop.
3. **Fit the two new cells, twice each;** the 2 pairs bit-identical, or stop; convergence check (3 criteria × 4 models reported).
4. **G1–G5** for the two new models (descriptive).
5. **Generate spikes, fit the adaptive decoders, score;** Monte-Carlo check; estimands and intervals.
6. **Report:** limits first, then the estimands in the wording above, with the gate table and every MC SE.

Every verification step states and asserts its expected count (8 blocks; 2 cells and 4 refits in K1; 2 new cells and 4 new fits; 4 cells; 7 scored blocks; 2 decoders × 2 metrics).

## Limits (stated in advance)

- **Offline, no feedback:** decoded velocity is scored against my hand, with no closed loop, no correction by me and no learning. Closed-loop slowdown and offline error need not move together (J's H11b).
- **Not acquisition time:** no estimand is in H11a's units or answers H11a's question.
- **One recording pair** (days 0 and 508) and **one fit per cell**: the intervals exclude the encoding-model fit uncertainty, and nothing generalizes to other days or pairs.
- **Simulator fidelity still unverified:** day 0 fails G1 and G4, and day 508 fails G5. The new models' gates are descriptive and cannot qualify the simulator.
- **"Structure" is J's selection output on monkey M's recordings.** A structure effect compares two selected structures, not a designed manipulation of one term.
- **Inputs:** one participant (the author), 7 scored hand-mode blocks under the calibration task rule. J found reach bins about 0.065 R² harder to decode under the decoder blocks' fixed-delay rule (day 0), so hand-mode offline numbers need not match decoder-block conditions.
- **Decoders:** the adaptive decoder is fit on 75% of a block, where J's was fit on 100%. The fixed decoder was trained on S1's live spikes, not on J-S's regenerated ones.
- **No without-duplicates line** (Willa): J-S has no rule-13 line, and J's claims have none either. None of the three J bullets in claims v23 mentions duplicates, and the offline rule-13 check planned in J's spec (§8.4) appears in no J claim or decision-log entry.
- **The frozen J spec's §11.7 "τ = 80 ms" predates the refit:** it describes the day-0 model before J-19 option (c). The day-0 model J used (53130e1, fingerprint e0207512cab1c107) has τ = 6 bins (120 ms), which is S0's τ here.

## Decisions at the freeze (Willa, 2026-12-09)
1. **Offline log-error:** as drafted (trial-mean log RMS velocity error), **secondary**; offline R² is primary.
2. **Rule 13:** no without-duplicates line; the limits say that J's claims have none either.
3. **Fixed decoder:** J's stored decoder (`sessions/fixed_decoder.pkl`), as drafted.
4. **Adaptive fit fraction:** 75% of each block, as drafted.
5. **Added limit:** the frozen J spec's §11.7 "τ = 80 ms" predates the refit; day 0 uses τ 6.

## Changes in v2 (Willa, 2026-12-09)
1. **K1** is the tolerance check above (relative 1e-10 per parameter; G1–G5 numbers unchanged at 3 decimals; pass/fail unchanged; repeated refits bit-identical), replacing v1's exact fingerprint match.
2. **The existing cells** (day 0 / S0, day 508 / S508) use J's stored models (53130e1, 3e2a0a5), not refits.
3. **Each new cell is fit twice;** the two fits must be bit-identical, or stop.
4. **When the tolerance was set:** after the K1 diagnosis (`checks/js_k1_diagnose.json`, commit 0a54a1d: classification (b), bit-level noise only; largest relative difference 3.2e-14; no G1–G5 number changed at 3 decimals; repeated refits bit-identical, single-threaded and default alike), and before any new cell was fit or any J-S outcome computed. K1 checks the method, not outcomes.
