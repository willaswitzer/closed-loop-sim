# Decision log — Experiment J (append only)

Each entry: date, decision, who decided, why. Corrections are new entries, never edits.

## 2026-11-11 — Design v0 choices (Willa)
- Defaults (★) for J-0 to J-19, with three changes: (1) "days" in H11 are simulated recording days, written into the README with the H11a/H11b split before any session (done, cddff7f); (2) at most two sessions per calendar day, ≥ 2 h apart, all 10 by 2026-11-21; (3) J-3 limit: velocity/speed-driven activity lacks hold and planning structure, which favours velocity decoders.
- J-0: no recording day after day 0 is read until E's monkey-M verdicts are committed. Enforced by `sim/guards.py` (`E_REPORTED_COMMIT`).

## 2026-11-11 — Vendored code (Willa: agreed)
- motor-decoding's `data.py`, `decoders/{__init__,linear,rnn}.py` copied byte-identical from commit ad94d4ed50e4, plus three verbatim functions; hashes in `vendor/motor_decoding/PROVENANCE.md`, re-checked by `tests/test_vendor.py`. `get_session` is disabled (it writes motor-decoding's cache).

## 2026-11-11 — Build decisions (Claude; for Willa's review before the freeze)
- Tracker runs in its own process: OpenCV and pygame both bundle SDL and must not load together; it also keeps landmark inference off the 50 Hz loop.
- Hand velocity per tick = per-tick difference of the position estimate, linearly extrapolated from the last two frames by at most one frame interval (design §2.1 said zero-order hold, which would make velocity alternate between 0 and 1.5× at 30 fps frames and 50 Hz ticks). Integrating the velocity reproduces the position exactly.
- Return trial: if the center is not re-acquired within the 10 s timeout, the cursor is reset to the center (logged).
- H11a: the adaptive Kalman is refit on the whole calibration block; H11b decoders on its first 75% (GRU: first 60%, early stop on 60–75%), offline R² on the last 25%.
- Encoding-model grids: history L and latent k landed on the grid's top edge, so each was extended once (rule 10 analogue): L ∈ {1,3,5,10} + {15,20}; k ∈ {0..5} + {6,7,8,10}. Day 0 selects L = 20, τ = 4 bins (80 ms), k = 10.
- Shared-noise amplitude: a log-scale bisection matching the off-diagonal residual covariance projected on the real FA subspace (the first two schemes oscillated; separate RNG streams for latent and spikes).
- Simulated user: the hand is bounded to ±20 cm per axis. Without it the dry-run hand ran away (to 20 m) when the decoder lagged.
- H11a rule: "not supported" is checked first (fixed slope's 95% CI below δ, or adaptive's 95% CI above δ), so a fixed slope resolved below the margin is not called a rise.

## 2026-11-11 — J-20 clutch (Willa: approved)
- While I make a fist, intended velocity is zero (the decoder keeps running on rest activity) and the hand can be re-centred. Acquisition time includes clutch time. Clutch count and time per trial and per condition are secondary outcomes. A fist-detection known-answer check on labelled clips reports false- and missed-clutch rates; the acceptance threshold is set before the freeze (proposed: ≤ 1% and ≤ 5%).
- Why: in the dry run the cursor–hand offset random-walked until the hand hit its range, and blocks "went bad" (success 25–96% across blocks with the same decoder). With the clutch: 96–100%.

## 2026-11-11 — Intervals (Willa: fixed now)
- Block bootstrap: runs of 4 consecutive outward trials within a block, resampled within each session × condition cell; comparisons across sessions also resample sessions. Run lengths 2 and 8 reported as a descriptive sensitivity check.

## 2026-11-11 — Corrections and failures (Claude)
- **`_fit_rho` bug:** the latent's AR coefficient was estimated from the SUM of off-diagonal lagged covariances, which cancels for loadings of mixed sign (a test returned 0 for a true 0.85). Fixed to Σ C₀·C_l. Day 0's ρ changed 0.863 → 0.918; the model was rebuilt from e6d8a8a on a clean tree (0441f6d).
- **GLM recovery test, criterion failed as worded:** "parameters within 5% at 20 min" gave 0.079 (collinear velocity lags make single weights noisy). The estimator is consistent (0.043 at 80 min, ≈ 1/√4). The test now checks rate recovery < 5% at 20 min (0.017), 1/√T shrinkage and parameters < 5% at 80 min. **Pending Willa's OK** (a criterion changed after it failed).
- **J-19 encoding gates: 4 of 5 FAIL** (`checks/encoding_known_answer.json`, e305c43; definitions committed before the run, 3d16a58). G1 PSTH median r 0.26 (< 0.7); G2 pass (94.7%); G3 mean-rate deviation 0.133 (> 0.10); G4 eigenvalue ratios 2.39, 2.52 (> 2); G5 synthetic/real Wiener R² 0.75 (< 0.8; real 0.540 = E prep). Model unchanged. **Open decision for Willa.** Post hoc diagnostics (descriptive, `scratch/diag_j19.py`): test block has 1–5 trials per target; on training trials the real data's own split-half PSTH reliability is 0.42 (ceiling 0.59) against the model's 0.52; real rates shift 13% from training to test block (sim vs real on training: 2.2%); G4 in-sample ratios 0.75–1.49.

## 2026-11-11 — J-5/J-7 conflict (Willa)
- J-7 makes H11a's decoder the velocity Kalman, but J-5 run 1 searched the PVA state too and selected it (0.596). The in-loop Kalman's selection is restricted to the velocity state (lag, q and r shrink as before); the selected settings are recorded in `checks/select_hyper.json` (run 3). Run 2 (both states, repeated edge rule) was stopped before writing output.
- H11b uses the same velocity Kalman. The PVA Kalman was allowed in H11b as a labelled extra decoder; Claude did not add it (a fourth decoder lengthens the C sessions and changes the ABCCBA schedule). It can be added before the freeze if Willa wants it.

## 2026-11-11 — J-5 settings (run 3, d901853; provisional until the J-19 decision)
- Wiener 5 lags, α 1e3 (offline R² 0.575); velocity Kalman lag 0, q 0.3, r shrink 0 (0.528); GRU hidden 512 (0.676; 1024 gave 0.648 and was not kept). Written into `sim/decoders.py` HYPER.
- Observation: the velocity Kalman scores below the PVA state (0.596 in run 1). It is the in-loop Kalman by J-7.

## 2026-11-11 — J-19 option (c), one round (Willa)
- **Disclosure:** gates G1 and G3 were revised AFTER the first run failed 4 of 5 gates, before the freeze; the day-0 test block is used a SECOND time for the re-check. One round only: a gate that still fails is reported as a known limit of the simulator, with no further iteration.
- **G1:** median model-vs-real PSTH r ≥ 0.7 × the noise ceiling, ceiling = √(Spearman–Brown split-half reliability) of the test block's real PSTHs (targets split by trial parity). *Correction (Claude):* the earlier report called 0.59 "the ceiling" on the training block; that is the Spearman–Brown reliability; the correlation ceiling is its square root (0.77). The gate uses the square root.
- **G3:** drift-adjusted tolerance on the test block: median |sim/real − 1| ≤ 0.10 + d, with d the recording's own median |test/train − 1| (0.130 on day 0), measured in the check.
- **Model:** optional hand acceleration and position terms (each clipped at monkey M's day-0 99th percentile), selected on validation Poisson likelihood jointly with τ and L. Intended position holds while clutched.
- G2, G4, G5 unchanged. The rebuild and re-check run after motor-decoding's E run ends (shared CPU).

## 2026-11-11 — GLM-recovery criterion (Willa: OK with tolerances fixed before rerunning)
- Recovered vs known parameters, tolerances from asymptotic theory (fixed and committed before the rerun): at 20 min the relative error ≤ 1.5 × its asymptotic expectation √tr(I⁻¹)/‖θ‖ and ≤ 1% of parameters with |z| > 3; at 80 min < 5%. Result: 0.079 vs expected 0.085 (ratio 0.93), 0% with |z| > 3; 80 min 0.043. Passes.

## 2026-11-11 — Fist check acceptance (Willa)
- False-clutch ≤ 1% of open-hand frames, missed-clutch ≤ 5% of fist frames (`checks/fist_check.py`; clips at the pilot).

## 2026-11-11 — Latency gate deferred; quiet-machine rule (Willa)
- The latency gate runs right before the pilot, not after E: motor-decoding's item 28 training starts after E, and CPU contention would make the measurement meaningless.
- Quiet-machine rule for the latency gate and real sessions (`sim/quiet.py`): 1-minute load average < 1 and no other heavy Python process (> 20% CPU or a training command). Checked before (and, for the gate, after) the run and recorded in the output; the latency gate refuses to run otherwise, and so does a real session's preflight.
- The power check runs with 3 workers so it slows item 28 less.

## 2026-11-11 — Standing rule: stopping processes by PID only (Willa)
- Never stop processes with `pkill`/`pgrep` name patterns. Every background job writes its PID to `scratch/pids/<name>.pid` at start (`tools/bg.sh start`); stopping means `kill` on that PID after checking `ps -p PID -o command=` matches the expected command (`tools/bg.sh stop`, which refuses otherwise). Added to `CLAUDE.md`.
- Why: earlier today Claude stopped its own watcher with `pkill -f` on a fragment of the watcher's command line; it matched only the watcher (E's training process, PID 80711, was checked afterwards and was still running), but a looser pattern could have killed E's run.
- The E watcher running at the time (started before the rule) was recorded by a verified lookup: PID 85097, `scratch/pids/e-watcher.pid`.

## 2026-11-11 — Quiet check excludes the simulator's own process tree (Claude)
- `sim/quiet.py` now excludes this process, its parent and ALL descendants (it excluded only direct children before), so the session preflight and the latency gate never refuse because of the simulator's own tracker, pool workers or their helpers. Test: `tests/test_checks.py::test_quiet_check_excludes_own_process_tree`.

## 2026-11-11 — Analysis of the 10 sessions written before any session (Claude; frozen with the spec)
- `analysis/final.py`: inventory (complete / missing / aborted / unknown session directories; pilot/ refused) → integrity checks (clean-tree runs, block codes in schedule order, blocks completed, S1 fixed = adaptive, S2–S8 load S1's fixed decoder, recording days, sealed-key hash) → blinded per-code summary (every attempt, including first attempts replaced by a rerun) → unblinded verdicts by the existing rules (`analysis/rules.py` via `analysis/report.py`; unchanged) plus secondary outcomes per session × condition and averaged (success, path efficiency, bits/s, clutches and clutch time per trial), the T ratio day 0 → 508, and H11b's per-decoder bits/s and path efficiency.
- Unblinding is refused unless all 10 scheduled sessions are complete and the sealed key matches its hash. Integrity problems are reported, not fixed or used to drop data. Writing `results/` needs a clean tree; the output records the sha256 of each analysis file and whether the analysis changed since the freeze commit.
- Tested on synthetic session directories only (`tests/synthetic_sessions.py`, known effects; 14 tests). No real session exists.
- Observation (synthetic, descriptive): with a within-cell trial SD of 0.3 log units, true adaptive slope 0 gave a 90% CI of [−0.107, 0.027], wider than ±δ = ±0.052, so "adaptive stable" was not resolved (inconclusive). The J-16 power check on the final model is what sizes this; flagged for it.

## 2026-11-11 — Pilot protocol drafted (Claude; for Willa's review)
- `docs/pilot-protocol.md`: preconditions (final model, latency gate on a quiet machine, Willa's OK), the parameters the pilot sets (gain, target radius, one-euro, fist ratio; nothing else), session steps, what is recorded, stop and completion criteria, a 3-session cap. The pilot shows no closed-loop outcome and does not run the H11b decoders in closed loop.
- The fist threshold is set from a tuning clip set and accepted on a separate clip set (so the acceptance rates are not measured on the clips that set it).
- Runner changes the protocol needs are listed in its §6 (not made yet), including the §5.5 aborted-session redo, which the runner cannot do today.

## 2026-11-11 — PRE-REGISTERED: power for H11a's "adaptive stable" arm and its remedy (Willa; before any pilot)
- **Variance estimate:** the pilot's blinded pooled within-block SD of log acquisition time over its four coded closed-loop blocks (block means removed, so no condition difference enters; failures at the timeout; trials with > 10% tracking loss left out; no per-condition outcome printed or saved). From the pilot session that meets the completion criteria (several sessions at the final parameters: pooled by degrees of freedom).
- **Power check** (`checks/power.py --stability`), rerun with that SD before the spec freeze: S1–S7 at recording days 0, 14, 32, 144, 303, 463, 508; two blocks per condition per session; log T i.i.d. normal with that SD and a true adaptive slope of 0; analysed by `analysis/rules.h11a` (runs of 4, sessions resampled, n_boot 2000); 500 replicates. Power = P(the adaptive 90% CI lies within ±δ).
- **Remedy if power < 80% at 24 trials per block (48 per condition):** raise trials per block to the smallest multiple of 8 (target order is balanced in groups of 8) that gives ≥ 80%, keeping the block structure (4 blocks, ABBA/BAAB), capped at the largest count whose estimated H11a session fits in 30 min. Session length runs from practice through the last block, estimated from the pilot: one practice block, the calibration block, the Kalman fit, three rests at their measured lengths, plus 4 × trials × seconds per trial. If even the cap gives < 80%, **H11a's stability arm becomes descriptive**: it is reported with its interval but does not enter the verdict, and trials stay at the cap. H11b's sessions are unchanged.
- **δ = log(1.15) / log10(509) ≈ 0.0516 is fixed and cannot change.**
- Claude's operationalizations, for Willa to confirm before the pilot: the 30-min cap (the figure `checks/power.py` already used for "fits a session"), multiples of 8, and trials at the cap in the descriptive case.
- Disclosed limit: the within-block SD has no day-to-day variation in me, and the analysis resamples sessions, so this power is optimistic. The check also reports, descriptively, the power at between-session SDs of 0.05 and 0.10. It does not enter the remedy.

## 2026-11-11 — Aborted sessions and redos (Willa)
- An attempt that does not finish is aborted. The runner catches a quit key (now `SessionAborted`, where before the session went on to the next block), a crash or Ctrl-C; the `abort` command with a typed reason handles a leftover directory after a power loss.
- Its reason goes to `abort.json` first, written by code that opens no block log, before anything else. Then the directory is moved to `sessions/_aborted/<name>-a<attempt>/`. Nothing reads an outcome from an aborted attempt; the analysis reads only its `abort.json`.
- Redo seeds are the schedule's seeds + the attempt index (deterministic).
- At most 2 redos per session. After a third abort the runner refuses that session, so later sessions wait too, until Willa decides.
- An aborted S1 takes its stored fixed decoder with it, so the redo calibrates the fixed decoder afresh.
- The report lists every attempt with its status and reason. Integrity checks flag a completed attempt index that does not match the aborted attempts on record.
- Preflight failures before a session directory exists (calendar, quiet machine, latency self-test) are not attempts: no data exist. They are printed only.
- Tests: `tests/test_attempts.py` (cap, seed derivation, reason before move, S1 decoder, quit key), `tests/test_final_analysis.py` (attempt listing, mismatch).

## 2026-11-11 — Pilot command per the protocol (Willa: OK on §6)
- `sim/pilot.py`, `checks/fist_check.py` (tuning and acceptance sets, threshold rule fixed before any clip), `camera-check` jitter, `--fist-ratio`, timed H11b fits, pooled closed-loop numbers only. Per-block closed-loop durations and clutch fractions are pooled, because per code they would be performance proxies.
- Pilot stop rule (Willa): if pilot 3 does not meet every usability target, the pilot stops, the failed targets are reported, and nothing is tuned further without Willa's OK.
- Bug fixed: the pilot's `--min-cutoff` and `--beta` never reached the one-euro filter (it was built with the defaults). No pilot has run, so no data are affected.
- Fist check: the missed-clutch rate is computed from counts. `1 − 0.95` gave 0.0500…04 > 0.05, which would have failed an exact-boundary result.

## 2026-11-11 — PRE-REGISTERED (revision, before the freeze and any pilot): the "adaptive stable" contrast and the variance in its power decision (Willa)
- **The contrast is across sessions (recording days), not paired within a session.** With x_s = log10(1 + day_s) and y_s = the mean log T over all kept outward trials of session s's two adaptive blocks (trial-weighted; failures at the timeout), s = S1…S7:
  slope_A = Σ_s (x_s − x̄)(y_s − ȳ) / Σ_s (x_s − x̄)².
  "Adaptive stable" holds iff the 90% CI of slope_A lies inside (−δ, +δ). The CI resamples sessions with replacement, then runs of 4 trials within each drawn cell. The fixed condition's data do not enter slope_A or its CI (`tests/test_rules.py::test_adaptive_stable_contrast_is_across_sessions_not_paired`). The same formula gives slope_F; the interaction is slope_F − slope_A on the same resampled sessions.
- **The variance component entering it:** Var(y_s) = σ²_session + σ²_within / n_s. Here σ_session is the session-level SD of the adaptive condition's mean log T, i.e. day-to-day variation in me.
- **ASSUMPTION: σ_session = 0.05 log units.** It is assumed, not measured; the pilot cannot measure it without unblinding or more sessions.
- **Rule (replaces the 2026-11-11 remedy's power model; the cap, multiples of 8 and trials-at-the-cap are unchanged, confirmed by Willa):**
  - Compute power with the pilot's blinded within-block SD plus σ_session = 0.05.
  - If power ≥ 80% at a feasible count (multiples of 8 from 24 per block, within the 30-min cap), use the smallest such count.
  - If not, H11a's stability arm becomes descriptive. This is decided before the freeze.
  - Power at σ_session = 0.10 is reported for information and never decides.
  - δ = log(1.15) / log10(509) ≈ 0.0516 is fixed.
- **Derived, for information:** Σ_s (x_s − x̄)² = 5.877. The session SD alone sets a floor on slope_A's SE of σ_session / √5.877, whatever the trial count. That gives a 90% half-width of 0.034 at σ_session = 0.05 (under δ = 0.052) and 0.068 at 0.10 (over δ). So at 0.10 the arm could not be resolved stable with any number of trials.
- **Test added:** `tests/test_pilot.py::test_pilot_flags_reach_filter_tracker_task_and_display` drives `cmd_pilot` with fake camera, tracker and display and checks that every pilot flag reaches its consumer: `--min-cutoff` and `--beta` the filter, `--gain` the hand mapping, `--fist-ratio` the tracker process, `--radius` both target radii, `--camera` the tracker, `--window` the display. Defaults reach them when no flag is given. Checked against the old code: with the bug put back, the test fails (min_cutoff 1.0 ≠ 0.7).

## 2026-11-11 — PRE-REGISTERED (revision, before the freeze and any pilot): one-sided "adaptive stable"; practice confound; pre-S1 practice (Willa)
- **"Adaptive stable" is one-sided non-inferiority.** It holds iff the upper bound of slope_A's 90% CI is below +δ. Rising log T is worse; any improvement passes, however large. This replaces the two-sided ±δ rule. Unchanged: δ ≈ 0.0516; slope_A's formula (across sessions, 2026-11-11 revision above); "not supported" (fixed's 95% CI upper bound < δ, or adaptive's 95% CI lower bound > δ); fixed rises; the interaction; the power model (blinded pilot within-block SD + assumed session SD 0.05, 0.10 for information) and the remedy logic. The power check is rerun under this rule.
- **Practice confound, stated:** slope_A alone is confounded with practice. S1 (day 0) is always the first H11a session, so session order correlates with x = log10(1 + day). Over the schedule's random orders of S2–S7 the mean correlation is 0.50 (5–95%: 0.15–0.84). Example: a practice gain of 0.1 × ln(session number) in log T biases slope_A by −0.044 on average (5–95%: −0.064 to −0.026), comparable to δ. With the one-sided rule this bias favours passing stability. **The learning-adjusted comparison is the interaction, slope_F − slope_A, on the same resampled sessions**, where practice common to both conditions cancels.
- **Is the interaction rule affected? Its rule is not changed and needs no change.** It is a two-sided-test of slope_F − slope_A > 0 that never used the stability margin.
  - Its interpretation as learning-adjusted assumes practice shifts log T equally in both conditions (additive). Practice that helps one decoder more than the other would not cancel.
  - The verdict's "supported" still needs all three arms. The one-sided change only makes the stability arm easier to pass, which is why the report pairs it with the interaction.
  - fixed_rises is biased the other way by practice (conservative).
- **Pre-S1 practice** (pilot protocol §7, `sim/practice.py`, `python -m sim.runner practice`): once, after C2 and before S1. 16-trial hand-control blocks until the median acquisition time changes by < 5% between the last two blocks, capped at 6 blocks. No decoder blocks. S1's preflight refuses until it is done.
- **Tests:** `tests/test_rules.py::test_strong_adaptive_improvement_without_drift_is_stable` (slope −0.3, no drift: stable, verdict "supported" when fixed rises, never "not supported" because of the adaptive arm); `test_adaptive_rising_beyond_margin_fails_stability`; `tests/test_final_analysis.py::test_end_to_end_improving_adaptive_is_stable`; `tests/test_practice.py`.

## 2026-11-11 — Stability power under the one-sided rule, pre-pilot grid (Claude; `checks/power_stability_grid.json`, code fbbebf9)
- Power = P(90% CI upper bound of slope_A < +δ | true slope 0). 500 replicates, n_boot 2000, two blocks per condition, sessions resampled as pre-registered.
- At the assumed session SD 0.05: within-block SD 0.2 → 0.55 / 0.57 / 0.56 / 0.61 at 24 / 32 / 40 / 48 trials per block; 0.3 → 0.40–0.52; 0.4 → 0.28–0.40; 0.5 → 0.20–0.31. At 0.10 (information): 0.18–0.34. Monte Carlo SE ≈ 0.02, so the small non-monotone steps are noise.
- Ceiling: with almost no trial noise (within SD 0.01) and session SD 0.05, power is 0.67. **No trial count reaches 80% at the assumed session SD.** Under the pre-registered rule the stability arm would become descriptive whatever the pilot SD.
- Why the ceiling sits below the analytic ~0.8: the interval resamples the 7 sessions with replacement, and one session (S1, day 0) has the leverage. 34% of resamples omit it, and without it Σ(x − x̄)² drops from 5.88 to 2.03, widening the bootstrap distribution of the slope.
- The rule is not applied yet: the decision is made with the pilot's SD before the freeze. Reported to Willa, with no change to any rule.
- Correction to the entry above: "a two-sided-test of slope_F − slope_A > 0" should read "the lower bound of the 95% CI of slope_F − slope_A above 0" (the interaction rule as written in `analysis/rules.py`).

## 2026-11-11 — PRE-REGISTERED before running (Willa): one alternative interval for H11a, and the rule for adopting it
- **Alternative (the only one evaluated):** a t-based CI on the 7 session means (S1–S7), with y_s^c = the session's trial-weighted mean log T in condition c.
  - **Stability:** the OLS slope of y_s^A on x_s; SE = √(SSR / (n − 2) / Sxx); 90% CI with t(5 df). Holds iff the upper bound is below +δ.
  - **Interaction:** the OLS slope of d_s = y_s^A − y_s^F on x_s, 95% CI with t(5 df). Holds iff its upper bound is below 0, which is the lower bound of the 95% CI of slope_F − slope_A above 0 (the same direction as the current rule).
- **Evaluation** (`checks/interval_eval.py`, committed with this entry, run after it):
  - **Data:** synthetic; two blocks per condition; session offsets drawn independently per session × condition (no shared component, so the difference's session SD is √2 × the session SD; conservative).
  - **Grid:** within-block SD 0.2 / 0.3 / 0.4 / 0.5 × 24 / 32 / 40 / 48 trials per block × session SD 0.05 (assumed) and 0.10 (information).
  - **Scenarios:** null (slope_F = slope_A = 0) and effect (slope_F = the design's assumed effect, slope_A = 0). The design states one effect size, J-16's "about a 15% change in T", read as a 15% rise from day 0 to day 508: slope_F = log(1.15) / log10(509) = δ ≈ 0.0516.
  - **Replicates:** 2000 per cell for the t-based coverage and power; 1000 per cell for the bootstrap's interaction power (n_boot 2000).
  - **Coverage** of the bound each rule uses, nominal 0.95 for both. Stability: P(true slope_A ≤ the 90% CI's upper bound), one-sided. Interaction: P(true slope_d inside the 95% CI), two-sided. A 90% CI's two-sided coverage is nominally 0.90, so "≥ 0.94" is read as applying to the one-sided bound the stability rule uses.
  - **Power:** stability in the null scenario (true slope_A = 0); interaction in the effect scenario.
- **Adoption rule, applied separately to each of the two rules:** the t-based CI replaces the session bootstrap for a rule only if both conditions hold at within-block SD 0.3 and session SD 0.05:
  - coverage ≥ 0.94 in both scenarios at every trial count in the grid;
  - power ≥ 0.80 at at least one trial count in the grid.
  - The trial count itself is still set at the pilot by the registered remedy (pilot SD, 30-min cap).
  - Otherwise that rule keeps the bootstrap. If the stability rule keeps it, the stability arm is descriptive, as already registered.
  - Nothing else changes: δ, the formulas, the "not supported" clauses and the bootstrap for H11b and the learning check.
- Monte Carlo note: with 2000 replicates a coverage estimate has SE ≈ 0.005, so a true 0.95 is observed at ≥ 0.94 with probability ≈ 0.98.

## 2026-11-11 — Result of the pre-registered interval evaluation (`checks/interval_eval.json`, run from 4e9806c on a clean tree)
- **Decision by the registered rule: both rules keep the session bootstrap. H11a's stability arm is descriptive, as already registered.** No rule or code changed.
- **t-based stability rule:** coverage passes (one-sided, 0.940–0.955 at within SD 0.3, session SD 0.05, in both scenarios). Power fails: 0.50 / 0.55 / 0.53 / 0.58 at 24 / 32 / 40 / 48 trials per block, below 0.80.
- **t-based interaction rule:** power fails, 0.19 / 0.21 / 0.21 / 0.25. Coverage technically fails: 0.9395 at 40 trials per block in the null scenario, against ≥ 0.94. That is within Monte Carlo error of the nominal 0.95 (SE ≈ 0.005), and all other cells are 0.949–0.959. The decision does not depend on it, since power fails anyway.
- **Bootstrap interaction power at the design's assumed effect** (slope_F = δ, a 15% rise in T): 0.12–0.19 at within SD 0.3, session SD 0.05; at most 0.26 anywhere in the grid.
- Run note: the run passed the 10-minute tool timeout and was moved to the background by the harness; its PID (90217) was recorded in `scratch/pids/interval-eval.pid` after a command check. It finished normally (exit 0, 11 min 46 s at nice 19).

## 2026-11-11 — PRE-REGISTERED before running (Willa): H11b power, one alternative H11a design, the effect-size update, and estimation-only H11a
- **Accepted (Willa):** H11a's stability arm is descriptive; the session bootstrap is kept for both rules.
- **1. H11b power under its current rule** (`analysis/rules.h11b`, unchanged; `checks/design_power.py h11b`). Power = P(verdict "supported").
  - **Sessions:** C1 and C2, three decoders, two blocks each (ABCCBA).
  - **Effect** (Claude's operationalization; the design states no H11b effect): a full reversal of the offline order, with the extreme pair 15% apart in T, the H11a effect size. Closed-loop log T offsets: Kalman 0, Wiener log(1.15)/2, GRU log(1.15).
  - **Offline R²** per session: J-5 run 3's means (Wiener 0.575, Kalman 0.528, GRU 0.676) plus a session SD of 0.030 (the pooled SD of J-5's per-block R²). The held-out part is 15 trials × 150 bins; prediction errors are independent per decoder (conservative for the paired differences).
  - **Closed-loop noise:** session × decoder SD 0.05 (0.10 for information) and the within-block SD grid 0.2–0.5.
  - **Trials per block:** 16 (the design) and 24–48. 1000 replicates per cell, n_boot 2000.
- **2. One alternative H11a session design, decided now** (`checks/design_power.py alt`, then `decide`): S1 at day 0 (fixed-decoder calibration, always first), then S2–S7 = three sessions on the day-0 encoding model and three on day 508, in random order. Data model, effect (slope_F = δ, slope_A = 0), bootstrap and grid exactly as `checks/interval_eval.py`; 1000 replicates.
  - **Reported:** interaction power, and the order–day correlation of each design. That correlation is Pearson r between session order 1–7 and x = log10(1 + day) over S1–S7, averaged over 20,000 random orders of S2–S7 with S1 first. It is the confound that reaches slope_A.
  - **Rule:** adopt the alternative iff its interaction power at within SD 0.3, session SD 0.05, 24 trials per block exceeds the current design's (`checks/interval_eval.json`, same cell: 0.124) by ≥ 0.15, AND its mean order–day correlation is lower than the current design's. Otherwise keep the current design.
- **3. Effect-size update** (`checks/effect_update.py`, committed now, run only after E's report exists; it refuses before, via the blind guard and `E_REPORTED_COMMIT`). Simulated user only: no human data, no pilot data.
  - **Decoders:** fixed = the velocity Kalman fit on a day-0 simulated calibration block. Adaptive = refit on a fresh calibration block of the model it runs on (a new day-0 block, as S8; a day-508 block).
  - **Closed loop:** the four cells (fixed and adaptive, each on the day-0 and day-508 models), 200 outward trials each (8 blocks of 25), fixed seeds.
  - **Effect:** Δ = [m(F, late) − m(F, 0)] − [m(A, late) − m(A, 0)] in mean log T, with a block-bootstrap 95% CI. Δ / log10(509) replaces the 15% assumption as slope_F − slope_A.
  - **Then:** bootstrap interaction power on the design in force, at the same grid and session SDs.
  - **E's K:** E's kept fraction K(508) for its Kalman, naive condition, main variant, read from motor-decoding's `results/drift_sessions.csv` at `E_REPORTED_COMMIT` (read-only). E's Kalman is the PVA Kalman, not J's velocity Kalman. So K is reported as a descriptive cross-check next to the simulator's own kept fraction for the fixed decoder (offline R² on a day-508 vs a day-0 calibration block). **It does not set the effect.** This is Claude's reading of "take E's day-0-decoder K"; Willa to confirm before the script runs.
- **4. Estimation-only H11a (Willa).** If, after these steps, H11a's interaction power is still < 0.80, H11a is reported as estimation only, decided before the freeze: the slopes and the interaction with their CIs, and no supported / not-supported verdict.
  - **Evaluated at:** the pilot's blinded within-block SD, session SD 0.05 and 24 trials per block (the stability remedy is moot now the arm is descriptive), with the updated effect from step 3 and the design in force after step 2.
  - **Not yet done:** the analysis code (`analysis/rules.py`, `analysis/final.py`) still puts the stability arm in the verdict and has no estimation-only mode. Implementing both is a code change waiting for Willa's go-ahead.

## 2026-11-11 — Results of the pre-registered runs (from 25c1da1; outputs `checks/design_power_*.json`)
- **H11b power** (current rule, reversal scenario as registered), session SD 0.05: at 16 trials per block (the design), 0.79 / 0.64 / 0.47 / 0.35 at within SD 0.2 / 0.3 / 0.4 / 0.5. At 48 per block: 0.92 / 0.84 / 0.72 / 0.59. At session SD 0.10 (information): 0.37–0.74.
- **Alternative H11a design** (S1 day 0; S2–S7 = 3 × day 0, 3 × day 508), interaction power, session SD 0.05: within SD 0.3 → 0.42 / 0.52 / 0.55 / 0.55 at 24 / 32 / 40 / 48 per block; within SD 0.2 → 0.60–0.68. At session SD 0.10 (information): 0.15–0.34.
- **Decision by the registered rule: ADOPT the alternative design.** Interaction power at within SD 0.3, session SD 0.05, 24 per block is 0.417 vs the current 0.124 (+0.293 ≥ 0.15). The mean order–day correlation is 0.22 (5–95%: −0.43 to 0.87) vs 0.50 (0.15 to 0.84): lower.
- **Not yet implemented** (code and spec changes, waiting for Willa's go-ahead):
  - the schedule (`sim/schedule.py` LATER_DAYS and the S2–S7 day assignment);
  - the README's dated definition of "days" (recording days 0, 14, 32, 144, 303, 463, 508);
  - the encoding models to build after E (only day 508 beyond day 0);
  - the dry run and tests.
  - Consequence to note: x now takes two values (0 and log10(509)), so the slopes are two-group contrasts scaled by log10(509).
- **Still < 0.80 under the adopted design** (0.42 at the registered cell), so unless the post-E effect update (step 3) raises it, H11a is reported as estimation only, per the registered rule.

## 2026-11-11 — PRE-REGISTERED before implementing (Willa): endpoint design, effect guard, H11b trial rule, analysis modes
- **1. Endpoint design (adopted 2026-11-11 by the registered rule).**
  - **Sessions:** C1, C2 (day 0); S1 (day 0, calibrates the fixed decoder, always first); S2–S7 = three sessions on day 0 and three on the late day L, in an order drawn from the schedule seed; S8 (day 0, learning check). x = log10(1 + day) takes two values, so each slope is a day-0 vs day-L contrast divided by log10(1 + L).
  - **Late day L = 508,** with a fallback. After E reports, day 0's model is rebuilt and checked as already queued, and day 508's model is built and checked against the same gates (`checks/encoding_known_answer.py`, revision 2, on day 508's own split; G5 trains on day 508's training block). If day 508's model fails any gate, L = the latest recording day whose model passes all gates, among 463, 303, 144, 32, 14, built and checked in that order (descending) only as needed. The report states which day was used and why.
  - **Edge case (Claude, flagged):** if no candidate passes all gates (e.g. a gate that day 0 also fails, a known simulator limit), nothing is chosen automatically. Claude stops and asks Willa.
  - **Implementation:** `config.H11A_LATE_DAY` (set by a dated amendment if the fallback applies; `sim/endpoint.py` applies the rule to the gate results); the schedule; the README's "days" definition (a new dated amendment); the dry run; the tests.
- **2. K (Willa):** E's K at day L is a cross-check only. Δ from the simulated user is the effect.
- **3. Effect guard (Willa).** Humans compensate for a fixed decoder, so the simulated Δ is likely optimistic.
  - **Confirmatory test:** H11a is confirmatory only if interaction power ≥ 0.80 at an effect of 0.5·Δ, at the pilot's blinded within-block SD, session SD 0.05, the endpoint design, and a trial count within the cap (multiples of 8 from 24 per block). The count used is the smallest that reaches 0.80.
  - **The cap:** the largest count whose estimated H11a session (one practice block + calibration + Kalman fit + 3 measured rests + 4 blocks × trials × seconds per trial) fits 30 min.
  - **Otherwise** H11a is estimation only. Power at Δ is reported for information.
  - **Δ:** as in `checks/effect_update.py` (simulated user, 200 trials per cell; L in place of 508).
  - **Replicates and bootstrap:** 1000 replicates per power cell, n_boot 2000, as in the earlier checks.
- **4. H11b trial rule (Willa).**
  - **Rule:** the smallest trial count per block (multiples of 8: 16, 24, …) within the C session's 30-min cap that reaches power ≥ 0.80. Power is computed at the pilot's blinded within-block SD, session SD 0.05, with the registered H11b effect (the full reversal, extreme pair 15% apart in T; `checks/design_power.py`).
  - **C-session cap:** one practice block + calibration + the measured fit times of all three decoders + 5 measured rests (the pilot's mean rest) + 6 blocks × trials × the pilot's seconds per closed-loop trial ≤ 30 min. The pilot's seconds per trial come from Kalman blocks and are assumed for all three decoders.
  - **Otherwise** H11b is estimation only: estimates with CIs, no verdict. Decided before the freeze.
- **The decisions in 3 and 4** are computed by `checks/power_decisions.py` from the pilot's `usability.json` and `checks/effect_update.json`, written to `checks/power_decisions.json`, and used for the schedule's trial counts and by the analysis.
- **5. Analysis code.**
  - **H11a's verdict without the stability arm:** "supported" iff the fixed slope rises (95% CI > 0) and the interaction holds (95% CI of slope_F − slope_A > 0); "not supported" iff slope_F's 95% CI upper bound < δ; "inconclusive" otherwise.
  - **The adaptive-rising clause also becomes descriptive (Claude, flagged).** The old "not supported" clause on the adaptive arm (slope_A's 95% CI lower bound > δ) is that arm's failure side, so it leaves the verdict with it. The stability result (90% CI upper bound < +δ) and that clause are reported.
  - **Estimation-only mode** for H11a and for H11b, chosen by `checks/power_decisions.json`, which the analysis refuses to unblind without. The same estimates and CIs are reported, the verdict is None, and the report says "estimation only (pre-freeze power decision)". Tests run both modes on synthetic data.

## 2026-11-11 — Implemented (per the pre-registration in 9426a3c)
- **Endpoint design:**
  - `sim/schedule.py`: `ENDPOINT_DAYS` from `config.H11A_LATE_DAY` = 508; trial counts can come from the power decisions.
  - `sim/endpoint.py`: the late-day fallback.
  - `checks/encoding_known_answer.py --day d`: the same gates for any recording day; output `encoding_known_answer_day<d>.json`.
  - `checks/effect_update.py`: uses L and the endpoint days, and reports power at Δ and 0.5·Δ.
  - README amendment (2); design §11.21–23.
  - The dry run and the power check take their days from the schedule, so they now use day 0 and synthetic drift at day 508.
- **Decisions:** `checks/power_decisions.py` (H11a at 0.5·Δ within the cap; H11b's smallest feasible count), output `checks/power_decisions.json`.
- **Analysis:**
  - `analysis/rules.py`: H11a's verdict without the stability arm; the adaptive-rising clause is descriptive; `mode="estimation"` for both hypotheses.
  - `analysis/report.py` and `analysis/final.py`: modes from `checks/power_decisions.json`; unblinding is refused without it or while a mode is pending; the report prints "Estimation only" or the verdict.
- **Tests:** `tests/test_endpoint_decisions.py`, plus mode, endpoint and fallback tests in `tests/test_rules.py`, `tests/test_final_analysis.py` and `tests/test_schedule.py`. The tests of the old rule were rewritten to the new rule (`test_adaptive_arm_is_descriptive_outside_the_verdict`).
- **Post-E queue, updated:**
  1. Rebuild day 0 and re-check its gates.
  2. Build day 508 and check its gates; apply the fallback if needed.
  3. J-5 selection.
  4. The power check.
  5. `checks/effect_update.py`.
  - After the pilot: `checks/power_decisions.py`, then the schedule (with the decided trial counts) at the freeze.

## 2026-11-11 — J-19 re-check, the one round (revision 2 gates; model 53130e1, fingerprint e0207512cab1c107; `checks/encoding_known_answer.json`)
- **Rebuild:** validation selected the position term (not acceleration), L = 20, τ = 6 bins (120 ms; was 80 ms), k = 10, ρ = 0.908.
- **Gates:**
  - G1 FAIL: median PSTH r 0.307 < 0.7 × ceiling 0.546 = 0.383. The test block's split-half r is 0.176 and Spearman–Brown 0.299, over 7 split targets.
  - G2 pass: 97.3% of channels have pseudo-R² > 0.
  - G3 pass: median |sim/real − 1| = 0.144 ≤ 0.10 + drift 0.130 = 0.230. It would fail the first run's 0.10.
  - G4 FAIL: the 4th eigenvalue ratio is 2.54 (> 2); the others are 0.95–1.56.
  - G5 pass: synthetic/real Wiener R² 0.479 / 0.540 = 0.89 ≥ 0.8. It failed the first run at 0.75.
- **Known limits of the simulator, by Willa's one-round rule** (no further iteration):
  - G1: condition-averaged PSTHs are reproduced at r 0.31, against a noise ceiling of 0.55 on this small test block.
  - G4: the simulated shared noise over-represents the 4th residual factor by 2.5×.
- **Consequence for the endpoint fallback (pre-registered 9426a3c):** its rule needs a late-day model that passes ALL gates. G1 and G4 are failed by day 0 itself. If day 508 fails them too, the registered edge case applies (no candidate chosen automatically; Willa decides).
- **Queue paused here:** J-5 selection and the power check wait for Willa, given "if any gate still fails … stop".

## 2026-11-11 — PRE-REGISTERED before any later-day model exists (Willa): the late-day qualification rule (replaces "passes all gates")
- **A late-day model qualifies iff both hold:**
  - it passes every gate the day-0 model passes: G2, G3, G5 (revision-2 definitions, on that day's own split);
  - it is no worse than day 0 on the gates day 0 fails: G1 median PSTH r ≥ 0.307 − 0.05 = 0.257, and G4 maximum eigenvalue ratio (sim/real) ≤ 2.54 + 0.5 = 3.04. The day-0 values are from e36499b.
- **Day choice:** use day 508 if it qualifies; otherwise the latest recording day that qualifies (463, 303, 144, 32, 14, each built and checked only as needed). If none qualifies, stop and report. The report names the day used and why.
- **Implemented in `sim/endpoint.py`** (`qualifies`, `choose`), committed with this entry before any run.
- **Flag (Claude):** as worded, the G4 criterion bounds only the maximum ratio. A late-day model whose smallest ratio fell below 0.5 (under-represented noise) would still qualify on G4. That is left as written.
- **Known limits** stated in design §10: G1 and G4 fail; G3 passes only under the revised tolerance and would fail the original 10%; G4's over-represented factor is relevant to H11b.
- **Queue resumed (Willa):** J-5 selection, then HYPER, then the power check, on the day-0 model e0207512cab1c107.

## 2026-11-11 — J-5 settings, run 4 (final day-0 model e0207512cab1c107; `checks/select_hyper.json` from 843d36f)
- Wiener: 10 lags, α 1e4 (offline R² 0.567). Velocity Kalman: lag 0, q 0.3, r shrink 0 (0.505). GRU: hidden 128 (0.655; 256 gave 0.646).
- No extendable grid edge. The Kalman lag is at its lower edge, 0, which cannot be extended.
- Written into `sim/decoders.py` HYPER; this supersedes run 3. The power check runs next on these settings.
- Offline ranking on dry-run data: GRU > Wiener > Kalman, the same as the J-5 run 3 order the H11b power model assumed. Its R² inputs (0.575 / 0.528 / 0.676) were run 3's and are not re-derived.

## 2026-11-11 — Late-day rule amended (Willa; after J-5's output was committed, before the power check and before any later-day model exists)
- **Array exclusion:** a recording day whose session lacks an entire array that day 0 records is excluded before any model is built. This is the same raw electrode-table check as E's spec v2: electrode-group counts from the NWB electrodes table, never decoding output; implemented in `sim/endpoint.py` `missing_arrays`, blind-guarded. Day 144 (2014-06-27, M1 only, no PMd; excluded from E) is also listed explicitly. Day 0 has 96 M1 and 96 PMd electrodes.
- **Floor:** candidates are limited to J's recording days in E's late group (days 462–508, `experiment-e-drift-v2.md`): 508, then 463. If neither qualifies, stop and report. There is no fallback to earlier days.
- **G4 lower bound:** every eigenvalue ratio must be ≥ 0.5, alongside the maximum ≤ 3.04. This closes the gap flagged in the previous entry. G2/G3/G5 must pass and G1 ≥ 0.257, unchanged.
- **Correction (Willa):** motor-decoding's item 28 is not running; it waits for Willa's E review. The load seen earlier is E's scoring.
- **Tests** (`tests/test_endpoint_decisions.py`): candidates are the late group only, with 144 excluded; an early day is never chosen even when it would qualify; a day missing an array is excluded before its gates count (and is never built); a low-ratio model is rejected; the array check reads day 0 and refuses day 508 under J-0.

## 2026-11-11 — Queue authorization after E's report (Willa)
- When motor-decoding has a committed E report, Claude sets `E_REPORTED_COMMIT` to that commit. The trigger is the first commit after 567aa3e that adds a `docs/*report*.md` mentioning "Experiment E", H4 and H5, with `results/drift_sessions.csv` present in the tree at that commit. A watcher in `scratch/` (PID file `scratch/pids/e-report-watcher.pid`) detects it, using read-only git commands.
- Before setting it, Claude confirms from the report that it is E's verdict report; if that is ambiguous, Claude stops and asks.
- Then, in order, via `tools/bg.sh`, each output committed:
  1. the late-day array check (`checks/late_day_arrays.py`);
  2. day 508's build;
  3. day 508's gates and qualification (`sim/endpoint.py`);
  4. the effect update (`checks/effect_update.py`).
  Then stop. No latency gate, no power decisions, no schedule.
- Fallback (Willa): if day 508 is excluded or fails qualification, a dated amendment records that 463 is used and why (mechanical application of ed1ee22) and sets `config.H11A_LATE_DAY = 463`. Then steps 2–4 run for 463. If 463 also fails, stop and report.

## 2026-11-11 — Power check run 1 INVALID: compounding drift scale (Claude; bug found before committing the output)
- **Symptom:** every drift scale (0, 0.5, 1, 2) gave identical results, with fixed slopes ≈ 0.
- **Cause:** `h11a_rep` scaled `dryrun.DRIFT` from its current value. Pool workers run many replicates, and each worker's first job was a scale-0 replicate, so the drift was zeroed for all later jobs. In-process, with the drift reset, scale 2 gives fixed slope 0.415 ("supported") against −0.013 at scale 0.
- **Fix:** scale from a fixed unit (`set_drift`), with a regression test (`tests/test_checks.py::test_power_drift_scaling_does_not_compound`).
- The invalid output was moved to `scratch/power-INVALID-compounding-drift.json`, not committed as a result. The power check reruns from the fixed commit.
- **Check of earlier runs:** this compounding was not in the design-power or interval checks, which do not use the dry run's drift. No committed power result used this path.

## 2026-11-11 — Power check run 2 (valid; `checks/power.json` from faa012a)
- **Setup:** endpoint design, J-5 run 4 settings, simulated user, synthetic drift (test only), 20 replicates per cell.
- **H11a P(supported)** at drift × 0 / 0.5 / 1 / 2: 0 / 0.05 / 0.15 (24 per block) and 0.20 (36) / 1.0 (24) and 0.9 (36). P(not supported) at no drift: 0.30 / 0.65.
- **The adaptive decoder also slows under synthetic drift:** mean slope_A 0.11 at × 1 and 0.16–0.18 at × 2 (slope_F 0.14 and 0.37). Refitting does not fully recover the silenced channels and gain changes; the interaction carries the comparison.
- **H11b P(supported)** = 0.4 (10 replicates; unchanged from run 1, which did not use the drift).
- Indicative only: the simulated user is not me, and the drift is invented. The registered decisions use the pilot SD and Δ (`checks/power_decisions.py`).

## 2026-11-11 — Audit for shared-state mutation across cells and replicates (Willa; after the drift bug)
- **Read-only audit** of `checks/effect_update.py`, `sim/encoding.py`, `sim/decoders.py`, `sim/loop.py`, `sim/protocol.py`, `sim/runner.py`, `sim/pilot.py`, the vendored decoders and the check scripts. No further instance found.
  - Decoders reused across blocks and cells are reset at each block's start; their parameters are only read.
  - The fixed decoder is reloaded from its pickle each session.
  - `Simulator` only reads its encoding model.
  - `synthetic_drift` copies what it changes.
  - The vendored in-place operations act on arrays created inside the function.
  - Every RNG is seeded per block, cell or call. There is no global NumPy RNG use, and the GRU seeds torch at each fit.
  - The one module global reassigned at run time was `dryrun.DRIFT`, fixed in faa012a.
- **Regression test** (`tests/test_effect_update.py::test_cell_order_does_not_matter_and_fixed_decoder_is_untouched`):
  - the four effect-update cells, run fixed-day-0-first and adaptive-late-first with the same seeds, give identical per-cell log-T arrays and the same simulator kept fraction;
  - the fixed decoder's parameter arrays are bit-identical to their pre-run values after every cell, adaptive ones included, and its fingerprint is unchanged.
- **Code change:** `simulate_effect` gained an `order` argument (default unchanged), and the effect update now records the fixed decoder's fingerprint. Nothing needed fixing.

## 2026-11-11 23:3x — E reported; E_REPORTED_COMMIT set (authorization recorded in faa012a)
- The watcher found motor-decoding 3276336 ("Experiment E report (11c)"), which adds docs/overnight-report-2026-11-11c.md: H4 supported (4 of 4), H5 inconclusive (R 0.61 [0.47, 0.73]), verdicts as frozen under spec v3; results/drift_sessions.csv is tracked at that commit. Read-only.
- config.E_REPORTED_COMMIT = 3276336c30a711f9cb367ef85b74b2576890de1a. J-0's blind guard now allows the later recording days.
- Four refusal tests asserted the live config was None ("update this test when E reports"). They now monkeypatch E_REPORTED_COMMIT to None, so they still test the pre-report refusal. 141 passed.
- Noted for effect_update step 1 (not changed): drift_sessions.csv has columns variant,session,day,group,decoder,condition,value,note. There is no K column (K is inside `note`, e.g. "K 0.0949"), and the variants are "all units" / "without duplicates (rule 13)". The registered e_kept_fraction will refuse ("stop and ask Willa").

## 2026-11-11 (after 50a6bad) — AMENDMENT: H11a's late day is 463, not 508 (a mechanical application of ed1ee22)
- **Why:** day 508 (2015-06-26) does not qualify under sim/endpoint.py (rule ed1ee22, committed before any later-day model existed). Its gates (checks/encoding_known_answer_day508.json, 50a6bad) pass G2, G3 and G4, and G1 meets the qualification floor (median r 0.452 ≥ 0.257). **G5 fails:** R²_syn 0.325 vs R²_real 0.415, ratio 0.78 < 0.8. G5 is one of the gates day 0 passes (day 0: ratio 0.89), so the rule rejects day 508. `endpoint.from_files()` returns (None, 463).
- Day 508 was not excluded by the array check (checks/late_day_arrays.json, 03d020a: M1 96 / PMd 96, as on day 0). Day 463 (2015-05-12) also records both arrays.
- **Applied:** config.H11A_LATE_DAY = 463. Next: build day 463 (sim.build_encoding --day 463), its gates, and qualification. If 463 fails too, stop and report (no further candidates: the rule allows only E's late group).
- **Unchanged:** δ = log(1.15)/log10(509) ≈ 0.0516 stays fixed as registered. It is a slope margin, so over 0→463 it corresponds to a rise of about 14.9% instead of 15%. The verdict rules, the effect guard, the power decisions and the endpoint design are unchanged apart from the late day itself. The effect update's slope divides by log10(1 + LATE_DAY) (= log10(464)) as written.
- Tests that hardcoded 508 as the late day now read config.H11A_LATE_DAY (test_schedule, test_final_analysis, test_effect_update, test_endpoint_decisions). The rule's own tests are unchanged. 141 passed.
- The effect update's output key "E_K_kalman_pva_day508" is a label only; it reads K for LATE_DAY. Not renamed (no change without Willa's OK).

## 2026-11-11 (after the day-463 gates) — STOP: no late day qualifies (rule ed1ee22)
- Day 463 (checks/encoding_known_answer_day463.json): G1 passes (median r 0.579, threshold 0.540); G4 passes (top-5 ratios 0.80–1.01); G5 passes (0.077 vs 0.093, ratio 0.82; real-data R² is itself low on day 463). **G2 fails:** 65% of channels have positive pseudo-R² (median 0.027); day 0 passes. **G3 fails:** median |rate ratio − 1| 0.55 > tolerance 0.48 (within-session drift 0.38 + 0.10).
- Day 508 failed G5 (0.78 < 0.8). `endpoint.from_files()`: "no recording day in E's late group qualifies: stop and report. day 508: G5_decoder fails | day 463: G2_pseudo_r2 fails, G3_mean_rate fails".
- Per the rule and Willa's instruction: stopped. The effect update was not run. config.H11A_LATE_DAY stays 463 (from the amendment) pending Willa's decision; nothing deleted; no gate or criterion changed. The latency gate was not run.

## 2026-11-12 — DECISIONS (Willa), recorded before anything is run
1. **H11a is estimation only** (effect with CI, no verdict), decided now, before any human session, because no late-day model qualified under the registered rule (ed1ee22: 508 fails G5, 463 fails G2 and G3). **Late day for the estimate: 508** (one gate failed, G5 0.78 vs 0.80; 463 fails two). **Amendment:** config.H11A_LATE_DAY = 508, replacing the 463 fallback (fe25f0c). design-v0 §10 now states the late-day model failed G5, so the simulated late-day neurons carry slightly less decodable signal than the real ones.
   - Implementation: checks/power_decisions.py now writes H11a = {mode: estimation, per_block: 24} fixed. 24 per block is the registered estimation-mode count. The power-based H11a rule is kept in the file for the record but no longer applied. analysis/final.py's estimation headline no longer says "power < 0.80"; it cites the pre-freeze decision. H11b's power decision is unchanged.
   - δ unchanged (log(1.15)/log10(509)); it is now used only descriptively.
2. **Effect update for day 508, information only:** Δ, plus what power would have been at Δ and 0.5·Δ. Labelled as not used for any decision.
3. **K cross-check from E's committed R² columns** with E's spec formula K = R²(d) / R²(day 0) (spec v3: seed-matched). Note text is not parsed.
   - Source: day d's naive R² comes from results/drift_sessions.csv (`value`). Day 0's comes from results/drift_summary.csv ("day-0 test R²", same decoder and variant). Kalman is deterministic in E (seeds [0] on both sides), so seed matching is trivial.
   - Variant "all units" is E's primary. "without duplicates (rule 13)" is also reported.
   - Assertion: E's report states no per-session K for day 508 (its per-session table lists only sessions with duplicates). So the check compares against the Kalman numbers the report does state, to its 2-dp rounding: day-0 R² 0.41; early-group mean K 0.78; late-group mean K −0.03. Group means are recomputed from the per-session R² over E's early and late groups (from the CSV's `group` column), all units. A mismatch stops the run.
4. **H11b check:** C1 and C2 are day 0 by construction (sim/schedule.py: kind h11b, "day": 0). The pilot and the H11b offline fits load only day 0 (sim/pilot.py:138, runner per-session day). No late day enters H11b. A test asserts this.

## 2026-11-12 — AMENDMENT (Willa, pre-freeze, before any pilot or human session): reset to center after an outward timeout
- **Rule:** when an outward (REACH) trial times out (10 s from target onset, no successful hold), the cursor is reset to the center automatically, on the tick the timeout is scored. This applies to all conditions and all sessions, including the pilot, practice and the simulated runs, because it lives in the task (sim/task.py).
- **The reset isn't timed.** It is instantaneous: no return movement after a timeout. The failed trial's acquisition time stays at the 10 s timeout. The return phase then starts with the cursor at the center, and the existing center hold (0.3 s) begins the next trial. Return trials are not analyzed (unchanged), and the existing 10 s center-timeout reset is unchanged.
- **Why:** in the effect update (31191c8), the fixed decoder on day 508 rarely got back to the center after a timeout. Its blocks hit the tick cap after 1–3 outward trials (9 kept of 200), so outward trials were starved and Δ's fixed-late cell was nearly empty. Decided before any human data.
- Implementation and a test follow in the next commit. No other task parameter changes. Earlier simulated outputs (effect update, power checks) were produced under the old rule and are not rerun without Willa's OK.

## 2026-11-12 — DIAGNOSTIC (in memory, nothing in results/): the day-508 fixed-decoder collapse
Scripts in the session scratchpad (diag_508.py, diag2.py); output scratch/logs/diag2.log. One seed each, no CIs.
- **Channel correspondence is correct.** The day-508 model's channel i is day 0's electrode-pooled channel i (matched by electrode label; array/bank/pin identical in both NWB tables). The 56 channels silent on day 508 are zeros at their day-0 index, and the simulator generates 0 Hz on them. This matches E's count of day-0 channels below its rate filter for this session.
- **Split-half known answer:** two day-0 models fit on halves of day 0's training trials. Fixed velocity Kalman trained on model A's simulated-user data, scored on model B's: **K = 0.96** (odd vs even trials; true drift zero) and **0.99** (first vs second half). Fit noise is not being read as drift. The effect update's offline denominator is in-sample (0.585–0.592 vs 0.52–0.55 on a fresh block).
- **Real-kinematics replay:** J's velocity Kalman trained on REAL day-0 data. Real day-508 R² −1.52 vs simulated (day-508 model driven by the real day-508 kinematics) −1.62 over all rewarded trials, so the simulator's **excess drift is −0.11 in naive R²** (−0.02 re-centred). On the test block: −1.40 vs −1.77 (re-centred 0.05 vs −0.03).
- **J's Kalman is offset-sensitive on real day 508: R² −1.40, vs +0.04 for E's PVA Kalman on the same recording.** Re-centring the inputs brings it to E's order (K 0.40 vs E's re-normalized 0.21). The closed-loop collapse is mostly real day-508 rate change meeting an offset-sensitive decoder, not simulator excess drift.
- **J's decoders are tuned on simulated-user data:** J's velocity Kalman scores R² 0.12 on real monkey day 0, vs 0.41 for E's PVA Kalman (design-v0 §10).

## 2026-11-12 — AMENDMENT (Willa, pre-freeze, on principle: deployed BCIs normalize inputs online): causal per-channel running-mean subtraction
- **Rule:** every decoder (Wiener, velocity Kalman, GRU; fixed and adaptive; H11a, H11b, pilot, practice, simulated runs) receives causally normalized inputs.
  - The running mean m_t is an exponential moving average per channel with a 60 s time constant (α = 1 − exp(−0.02/60) per 20 ms tick), updated every tick from that decoder's own smoothed inputs: m_t = (1 − α) m_{t−1} + α x_t.
  - It is initialized from that decoder's calibration block: m = the mean of its inputs over its fit bins.
  - The decoder receives x_t − m_t + m_cal. Running-mean subtraction is expressed in the calibration block's frame, so the fitted model is unchanged and its own input scaler still applies. On stationary calibration data the decoder sees what it was trained on.
- Identical code path and time constant in every condition. H11a's question becomes "does refitting help beyond standard online normalization?"
- **Implementation choices (for review):**
  - (i) The state lives on the decoder object. It starts at m_cal when the decoder is built for a session (S1's fixed decoder is rebuilt from its store in every session). It carries across that decoder's blocks within the session, and blocks of other decoders don't touch it. Per-block decoder state (filters, lags, GRU hidden state) still resets every block.
  - (ii) Offline scoring (batch_predict, offline R²) applies the same causal EMA from m_cal over the scored recording, so offline and online inputs agree.
  - (iii) In the effect update, each cell (8 blocks) is one "session": it gets a fresh copy of its decoder, so the order of cells cannot leak state.
  - (iv) HYPER (J-5) is not retuned.
- Earlier outputs (effect update 5984b2a / 31191c8; power checks) predate this and the timeout reset. The information-only rerun follows the implementation.

## 2026-11-12 — DIAGNOSTIC (in memory): the day-0 regression after the timeout reset and normalization
- **EMA time constant at runtime: correct, no bug.** α in use = 1 − exp(−0.02/60) = 3.333e−4, one update per loop tick (checked by counting).
  - RealClock (sessions; 30 s simulated-user block, no camera): mean tick interval 20.002 ms (median 19.995, p99 23.1), so τ_eff = 60.00 s of wall time.
  - FastClock (simulated runs): the encoder, task and simulated user all advance 20 ms of simulated time per tick, so τ_eff = 60.00 s of simulated time. Wall time per tick (0.07 ms) is irrelevant there.
- **Day-0 ablation:** the effect update's day-0 cells, same seeds, 8 × 25 outward trials. (a) reproduces 31191c8 and (d) reproduces fdef5a5 exactly.

  | arm | F_0 success / timeouts / median T | A_0 success / timeouts / median T |
  |---|---|---|
  | (a) neither | 1.000 / 0.000 / 3.09 s | 0.990 / 0.010 / 3.28 s |
  | (b) timeout reset only | 1.000 / 0.000 / 3.09 s | 0.990 / 0.010 / 3.19 s |
  | (c) normalization only | 0.970 / 0.030 / 3.22 s | 0.935 / 0.065 / 3.29 s |
  | (d) both | 0.950 / 0.050 / 3.80 s | 0.925 / 0.075 / 3.88 s |

  The timeouts come from normalization. The reset alone is neutral, but combined with normalization it raises median T. The mechanism is not yet identified.

## 2026-11-12 — AMENDMENT (Willa, pre-freeze, before any pilot or human session): fixed inter-trial delay, no return trials
- **Rule:** after every outward trial (success or timeout), the cursor recenters automatically. The next outward trial starts after a fixed 0.5 s delay, with no center hold. Return trials are removed. Applies to all conditions and sessions, the pilot and practice included (it lives in sim/task.py). The number of outward trials per block is set by the schedule, not by decoder quality.
- Replaces the 2026-11-11 return trial (center hold 0.3 s; 10 s center-timeout reset) and the 2026-11-12 outward-timeout reset (bb4c53c), which this generalizes.
- **Implementation choices (for review):**
  - (i) Every block also starts with the 0.5 s delay (the first trial is treated like the others).
  - (ii) During the delay the cursor is held at the center: the loop recenters it every delay tick, and in hand mode it re-anchors the hand. Every outward trial therefore starts with the cursor at the center. The decoder keeps running on the delay-period activity, so its state and the running mean update as usual.
  - (iii) config.TASK gains intertrial_delay_s = 0.5. center_hold_s is no longer used by the task; it is kept in the config and not deleted.
- Acquisition time, success, timeout (10 s) and the outcomes are unchanged.

## 2026-11-12 — DIAGNOSTIC (in memory): the day-0 regression is hand drift through the position term
- Effect update rerun under the fixed delay (8b7b846, 45a9dd1): adaptive day-0 success was 94.5% vs 99% in arm (a), so the hand-drift test ran (scratchpad hand_drift.py; scratch/logs/hand-drift*.log).
- In decoder mode the intended position fed to the encoding model's position term (hand displacement minus clutch moves since block start) grows without bound. Within a block it reaches 345 cm under the old rule and 193 cm under the current one, while the term is clipped at 7.84 cm. In hand mode (calibration) it is re-anchored at every reset and stays bounded.
- The simulated user clutches: 218–230 events per 200 trials under the old rule, 124 under the current one.
- Test arm (simulated hand and its origin recentred with the cursor): day-0 success 99.0% / 98.0% (fixed / adaptive), median T 3.09 / 2.70 s, drift under about 10 cm. Mechanism confirmed. (A first version of the arm was wrong: it moved the hand to its clutch-shifted origin, outside its range. It was discarded.)

## 2026-11-12 — AMENDMENT (Willa, pre-freeze, before any pilot or human session): re-anchor the intended position at every recenter
- **Rule:** at every recenter (every 'reset': after each outward trial and through the 0.5 s delay), the hand origin is re-anchored to the current hand position. The intended position fed to the position term is therefore the hand's displacement since the trial started (clutch moves still excluded within a trial). This matches the monkey task, where every trial starts at the center.
- Applies to every mode (hand, decoder, oracle), condition and session, the pilot and practice included (sim/loop.py). Hand mode already re-anchored; decoder and oracle modes now do too.
- **Rationale:** the encoding model's position term was fit on bounded, center-anchored positions. Unbounded accumulation in decoder mode pins it at its clip.
- Earlier simulated outputs predate this. Rerun, information only, after the implementation and tests.

## 2026-11-12 — DECISION (Willa): within-trial position excursions accepted
- Re-anchoring bounds the intended position across trials, not within one. In failing trials, and in successful decoder-mode trials where the hand moves farther than the cursor, it leaves the fitted range (day-0 fixed decoder: per-trial max median 12.8 cm in successful trials; day 508 failing trials up to 96 cm), and the position term saturates at ±7.84 cm. Documented in design-v0 §10.
- Test (replacing the bounded-range test that did not hold): the position term's clipped input stays within the encoding model's fit range in decoder mode, including long failing trials with clutching, and saturates at its edge there.

## 2026-11-12 — DIAGNOSTIC (in memory): the day-0 offline R² drop under the fixed-delay rule (0.527 → 0.311)
Fixed velocity Kalman, 60-trial hand-mode calibration block (seed 700001), scored on the last 25% of a fresh block (seed 700005), normalized. Scratchpad cal_ablation.py, cal_cross.py, cal_clutch.py, cal_rest.py.
- Ablation: (a) old rule 0.527; (b) fixed delay 0.311; (c) delay bins excluded from training and scoring 0.340; (d) delay labels set to the cursor's (0) 0.312.
- (b): 29.6% of calibration bins are in delays. Hand speed there: median 0.93, mean 1.53 cm/s (reach: median 7.13, mean 9.35). Labels are the hand's velocity (`hand_vel`; effect_update.calibration and sim/protocol.py). They equal the cursor's except in delays (cursor held at the center) and in clutched bins.
- **Decomposition, about −0.22 in all:**
  - **Clutched bins, about −0.09.** Under the fixed-delay rule the hand no longer returns to the center between trials, so the simulated user clutches during calibration (2.0% / 1.0% of bins; never under the old rule). Clutched bins carry hand-velocity labels of about 15 cm/s (the clutch recentring) while the encoder sees zero velocity. Excluding them: 0.397. Cursor-velocity labels: 0.388.
  - **Delay bins, about −0.035.** Clutched and delay bins excluded: 0.432.
  - **Less movement to fit, about −0.045.** The return trials (45% of old-rule bins, median 10.3 cm/s) are gone: 2877 vs 5206 bins above 3 cm/s. On the same clean scoring set, a decoder fit under the old rule scores 0.477 vs 0.432.
  - **The new blocks' reach bins are harder to decode, about −0.065.** The same old-rule decoder scores 0.542 on old reach bins vs 0.477 on new reach bins. Not decomposed further.
- No change made. A fix is Willa's decision (her fallback: center-hold calibration blocks, fixed delay only in decoder blocks).

## 2026-11-12 — AMENDMENT (Willa, pre-freeze, before any pilot or human session): calibration task rule and clutch exclusion
- **(1) Calibration blocks (hand mode, including S1's calibration, the adaptive refit's calibration and the pilot's) revert to the old rule:** a 0.3 s center hold starts each outward trial, and return trials are back (10 s center-timeout reset). This is the rule at bb4c53c, ablation arm (a).
- **(2) Decoder blocks keep** the fixed 0.5 s delay with no center hold, recentring after every outward trial, and re-anchoring of the intended position at every recentre.
- **(3) Clutched bins are excluded from every decoder fit** (calibration, adaptive refit, H11b fits including the GRU's early-stopping bins, J-5 selection): while clutched the encoder sees zero velocity, but the label is the clutch's repositioning speed. The calibration mean used by the online normalization is taken over the same bins.
- **Rationale** (day-0 diagnostic above): fresh-block offline R² of the fixed Kalman was 0.527 under the old rule and 0.311 under the fixed delay. Clutched bins cost about 0.09 (they never occur under the old rule in calibration), delay bins about 0.035, and the lost return-trial movement about 0.045.
- **Limit (design-v0 §10):** reach bins under the fixed-delay rule are harder to decode than under the old rule, by about 0.065 in R² for the same decoder (0.542 vs 0.477). Unexplained. Decoders are calibrated under the old rule and run under the new one.
- **Implementation choice (for review):** the rule follows the block's mode. Every hand-mode block uses the center-hold rule, including practice and pilot hand blocks. Decoder and oracle blocks use the fixed delay.

## 2026-11-12 — AMENDMENT (Willa, pre-registered before any latency-gate result exists): the quiet-machine check
- **Why:** the old check required the 1-minute load average < 1, before and after the gate and in every session preflight. On this Mac the idle baseline sits near 1, and the gate's own 30-minute real-time run adds load. The after-run check (checks/latency_gate.py) could therefore void a valid run. The first launch at 12:36 refused at its precheck (load 1.12, no heavy process); a retry waiting for load < 0.8 was stopped before it launched the gate. No gate measurement exists.
- **New rule** (sim/quiet.py; the latency gate before and after, and every session preflight in sim/runner.py). Quiet iff both hold:
  - (1) **No other heavy process:** no process outside the simulator's own tree uses > 20% CPU sustained over a 10 s window (CPU time consumed in the window ÷ 10 s), and no python or docker process runs outside the tree. Executable name matched case-insensitively.
  - (2) **System CPU idle ≥ 70%** over the same window, excluding the simulator's own tree: 1 − Σ (CPU time of processes outside the tree) ÷ (10 s × number of logical CPUs).
- Load averages are still recorded and not used to decide. The own tree is unchanged: this process, its parent, and all their descendants (tracker, pool workers).

## 2026-11-12 — SMOKE TEST finding and USABILITY CHANGE to the setup steps (Willa; not a task rule)
- **Finding:** the smoke camera step showed only text and "No hand detected". Diagnosis:
  - The tracker process could not open the camera. OpenCV logged "not authorized to capture video (status 0), requesting...". macOS granted Terminal camera access at 13:39:36, five seconds after the step started (13:39:31), so the first open raced the permission prompt.
  - After the grant: the built-in FaceTime HD Camera (the only camera) opens through AVFoundation at 1920×1080 (default), 31.7 fps; exposure fine (mean 120/255).
  - Two software bugs surfaced (not yet fixed; reported to Willa first): (a) the main process did not notice the tracker process had died and showed "No hand detected" indefinitely; (b) the stuck step ignored SIGTERM (SDL turns it into a quit event the setup loop does not handle) and needed SIGKILL on its verified PID.
- **Usability change (setup steps only):** during the camera check and the fist check (pilot, smoke test), the window shows a live camera preview with the detected hand landmarks and a clear HAND DETECTED / NO HAND indicator.
  - The tracker process supplies a downscaled preview frame and the 21 landmarks through shared memory, and writes the fist-check clips itself, so OpenCV and pygame still never load in one process.
  - The preview exists only when a tracker is started with preview=True (camera check, fist check). Session, practice, pilot and smoke blocks start their trackers without it, so it cannot appear in hand or decoder blocks; their display is unchanged (cursor only).

## 2026-11-12 — Fixes (Willa): tracker death and window-quit
- **(a) Tracker death.**
  - `Tracker.start()` returns only after the camera opened and the first frame was processed; otherwise it raises with the tracker's reason (camera not opened, no frame within 5 s, any exception).
  - In every block (session, practice, pilot, smoke, latency gate) the loop checks the tracker each tick. If it has died, the block stops at once with aborted = "tracker process died: <reason>" (abort_cause tracker). The trial in progress is never scored, so it is never a decoder failure.
  - The same field feeds each block type's existing abort path:
    - sessions: SessionAborted, then abort.json;
    - practice and pilot: a stop with the reason;
    - smoke: a stop after the block log is saved;
    - latency gate: INVALID, no result written.
- **(b) Window-quit.** Every pygame loop (blocks, messages with and without waiting, rests, setup, preview, fist recording) handles the window-quit event the same way as Esc. SDL turns SIGTERM into that event, so `tools/bg.sh stop` now ends a waiting window cleanly. A fist clip stopped mid-recording is renamed *.mp4.stopped and never used.
- Tests: tracker start (first frame; camera that cannot open), simulated and real tracker death, the session abort record, quit events in every loop, and a real SIGTERM to a waiting window. Mutation-checked; 173 passed.

## 2026-11-12 — SMOKE TEST finding and USABILITY FIX (Willa): the timing self-test froze the window
- **Finding:** before every block (session, practice, pilot, smoke) the latency self-test fits a timing GRU and runs 500 real-time ticks with no screen update and no event processing, about 15 s. The window looked frozen, Willa pressed Esc, and the queued Esc cancelled the next screen, so the smoke hand step stopped before its block.
- **Fix (display and input only; the self-test's measurement and criterion are unchanged):**
  - Show "Timing self-test, about 15 s. Please keep your hand still. Esc stops." for the whole wait.
  - Keep the window responsive: events are processed while the GRU fits (the fit runs in a worker thread) and on every self-test tick.
  - **The abort key works during the wait** (discomfort is a stop criterion): Esc or a window-quit stops at once, with the reason, as an abort.
  - **Every other keypress during the wait is discarded,** and the event queue is cleared when the wait ends, so nothing pressed during it can act on the next screen.
  - The only new per-tick cost is processing events (no drawing). compute_ms excludes it; late_s may include a few microseconds.

## 2026-11-12 — SMOKE TEST record (not a pilot; not counted toward the 3-pilot cap; default settings, no tuning)
Run smoke/run-20261112-135353/ (the analysis refuses smoke/). No task outcome was computed or shown. An earlier attempt (run-20261112-133931) stopped at setup: camera permission (logged above).
- **Camera check:** 23.4 fps (below the pilot's ≥ 25 fps setup requirement), tracking lost 0%, rest jitter 0.078 cm (≤ 0.1), inference 13.0 ms/frame.
- **Fist check** (default threshold 1.3, untuned): false-clutch 0%, missed-clutch 0% (216 / 217 frames, no hand-absent frames). Software finding: clips are written with a fixed 30 fps header while the camera delivers about 23 fps, so playback is about 30% fast and the 0.5 s settle skip covers about 0.65 s. Not fixed.
- **Hand block** (16 trials): completed after the self-test usability fix. The first run was stopped by a queued Esc during the frozen self-test (fixed: 48b4f3d). Self-test passed; 0 stalls (> 20 ms); compute p99.9 0.31 ms; latest tick 0.12 ms; tracking lost 0%; camera frame age (median) 36 ms; 9 GC collections, none stalling; clutch unused; hand speed above the encoder's speed clip on 6.2% of ticks.
- **Decoder block** (velocity Kalman fit on the 16-trial smoke hand block; 8 trials planned): Willa stopped it after about 15 s because **the cursor was unusable** (usability finding). 0 stalls; latest tick 0.01 ms; **tracking lost 5.2% of ticks** (the pilot's limit is ≤ 2% per block).
  - The decoder was fit on far less data than a session's 60-trial calibration, so this does not show whether a calibrated decoder is usable. P1's calibration block will.

## 2026-11-12 — AMENDMENT to the quiet-machine rule (Willa; pre-registered before any result of the instrumented gate run)
- **Why:** the instrumented gate's precheck refused because WindowServer used 29.6% CPU over the 10 s window. WindowServer is macOS's display compositor, which renders the simulator's own window; screen activity drives it. Idle was 79.4% and no python or docker process ran. No gate measurement exists from that attempt.
- **Rule:** WindowServer (executable name `WindowServer`) is exempt from the per-process 20% limit. Its CPU still counts toward the system-idle requirement (≥ 70%, excluding the simulator's own tree). Everything else is unchanged.
- Applies to the latency gate (before and after) and all session preflights (sim/quiet.py).

## 2026-11-12 — Latency gate PASSED (instrumented, 6044deb); fist-clip frame-rate fix
- **Gate** (from 07beb81, Mac left idle, quiet before and after: idle 94.3% / 98.6%):
  - all three decoders pass: 0 missed ticks; latest tick 7.7 / 7.7 / 12.7 ms; compute p99.9 0.38 / 0.28 / 0.55 ms (Wiener / Kalman / GRU);
  - no stall > 20 ms, so there was nothing to attribute;
  - GC: 128–135 collections per decoder, at most 0.72 ms in any tick; GC is not a stall source.
  - The first run's 50–70 ms stalls (5228c37) happened while the Mac was in use. The idle rerun has none, which fits an environmental cause but does not prove it (the first run kept no per-tick data). No fix proposed.
- **Fist clips** are now written at the tracker's measured frame rate instead of a fixed 30 fps label (smoke finding: about 23 fps clips played about 30% fast, and the 0.5 s settle skip covered about 0.65 s). Test with a 15 fps source; mutation-checked. The two smoke clips keep their old label; they were not used for any decision.

## 2026-11-12 — PRE-FREEZE DECISIONS (Willa), logged before implementation
1. **Design limits:** both latency-gate runs are recorded. Run 1 (5228c37) failed with rare 50–70 ms stalls (Wiener 8, Kalman 6 missed ticks) while the Mac was in use; the cause is unproven. Run 2 (6044deb, instrumented, idle Mac) passed with 0 missed ticks; GC is ruled out.
2. **Timing in real sessions (pre-registered):** per-tick timing logging stays on in every real session (it is part of every block log). Missed ticks (ticks starting > 20 ms late) are reported per block. Any block with more than 5 missed ticks is flagged. The analysis reports a sensitivity line excluding the flagged blocks; the primary analysis includes them.
3. **Movement instruction:** read identically at every session (and the pilot): "Make smooth, moderate-speed reaches; don't flick." **Pilot usability target:** encoder speed-clip saturation (ticks whose hand speed exceeds the encoding model's speed clip) ≤ 2% of hand-block ticks, reported per block.

## 2026-11-12 — AMENDMENT: camera hand velocity from consecutive frames (Willa; P1 finding, logged before implementation)
- **Finding (P1 tuning block 1, gain 30, default filter):** encoder speed-clip saturation was 6.6% of ticks (pilot target ≤ 2%). The velocity sent to the encoding model is the tick-to-tick difference of a position extrapolated between camera frames (`CameraHand.sample`). With ~32 ms frames and 20 ms ticks, the per-tick speed saw-tooths during a reach (e.g. 18, 2.5, 22.8, 15.7, 4.1, 19.2 cm/s). 82 of the 103 runs over the clip lasted one tick. A 3-tick mean gives 4.1%: the remaining part is real reach speed (99th percentile 37 cm/s vs the 21.4 cm/s clip). The smoke test showed the same (6.2%). This affects the simulated neural activity in every real-camera block, not only the pilot.
- **Change:** `CameraHand` velocity = filtered position difference between the two latest camera frames divided by the difference of their own capture timestamps, held between frames. No extrapolation-based tick differences. Velocity is 0 while tracking is lost, and also until two frames have arrived after a loss (no velocity across the gap). The reported position (extrapolated to the tick, at most one frame interval) is unchanged.
- **Tests:** a hand at a known constant speed, ~32 ms frames, 20 ms ticks, gives a flat velocity equal to that speed (no saw-tooth); the position output equals the old one; existing loss and clutch behaviour still pass.
- **What it cannot affect:** `CameraHand` is used only through `runner.setup_camera`/`camera_check` (real-camera sessions, practice, pilot, smoke; the session latency self-test's timing). The J-19 encoding gates, J-5 selection, the effect update and effect cells, the latency gate, power and power decisions, the dry run and the real-kinematics replay use the simulated user, recorded traces, real monkey kinematics or synthetic data, never `CameraHand`. None of them is rerun.
- **Pilot record:** P1 tuning block 1 (`pilot/P1/tune-20261112-171651/`) stays saved as run on the old velocity. Willa's note: in block 1 her elbow was lifted/moved and she did not practise the clutch, so block 1 does not inform the gain decision. Block 2: same settings, elbow resting throughout, smooth ~1.1–1.3 s reaches, 2–3 clutches; if not all targets are reachable with the elbow resting, block 3 raises the gain.

## 2026-11-12 — P1 stopped: encoder runaway in the first rehearsal block; AMENDMENT: closed-loop encoder guard (Willa; logged before any code)
- **What happened (P1 main stage, 7ab6e56, gain 50):** calibration (60 trials) was healthy (at most 81 simulated counts per tick summed over the 75 channels). In the first coded rehearsal block, at tick 554 (~11 s), a hand velocity of (−27.9, 26.3) cm/s (38 cm/s) produced 600 counts in one tick. From there the counts ran away (up to 22,411 in one channel-tick; 8.5% of ticks over 100), the Kalman's output reached tens of thousands of cm/s, and the cursor was pinned to the top/bottom edge or spiked sideways, not responding to the hand. Willa pressed Esc after ~93 s (`pilot/P1/main-20261112-173425/`, meta aborted "quit key"). Only encoder inputs, counts and decoded velocities were inspected; no task outcome was computed.
- **Cause:** the encoding model clips the speed feature (21.4 cm/s, J-3) and the position (7.84 cm), but not the velocity components; above monkey M's range the exponential GLM extrapolates, bounded only by exp(10) per channel per bin. Hand speed > 40 cm/s occurred on 521 ticks of the block (2 in calibration), likely while chasing an unresponsive cursor.
- **Same failure earlier:** smoke decoder block 214 exploded ticks (> 100 counts), smoke hand block 70, P1 tuning block 1 (old velocity) 122; P1 tuning blocks 2–3: none.
- **Fix (1), velocity clip:** at the encoder input in `Simulator.step`, the velocity vector is rescaled to the speed clip when its norm exceeds it (direction kept). Every lagged velocity feature then stays in the range the speed feature already uses.
- **Fix (3), rate ceiling:** per channel, ceiling_c = ceil(1.5 × monkey M's maximum observed count per 20 ms bin on channel c), from the model's own recording day (the binned counts the model was fit on: `data.pooled_channels(day, day-0 labels)`). Both the expected rate and the sampled count are capped at ceiling_c. Day 0: ceilings 2–9 counts per bin. Day 508: 3–12; its 56 channels with a maximum of 0 get ceiling 0 and are all already silent in the model, so nothing changes there. Stored per day with the channel labels in a committed file built from committed code (`models/encoding/rate_ceiling.json`).
- **Counters, per block:** ticks with the velocity clipped, ticks with any channel at the ceiling, and channel-ticks at the ceiling; in the block meta, in pilot/smoke usability, and in session block records.
- **Scope (Willa):** closed loop only. The guard is switched on by `Block` (sessions, practice, pilot, smoke, and the simulated-user runs: J-5, effect update/cells, latency gate, power via the dry run). Offline simulation on monkey M's own kinematics (`EncodingModel.simulate`: the fit's latent-scale refinement, the J-19 gates, the encoding known-answer check, the day-508 real-kinematics replay) stays unchanged, so the stored models reproduce from code. Monkey M's velocities exceed the clip in 0.86% (day 0) / 4.0% (day 508) of bins, but these are within the data the models were fit on.
- **Tests:** a 60 cm/s hand never produces counts above the ceiling; directions preserved by the clip; a runaway feedback scenario (decoded velocity fed back as hand velocity) stays bounded; offline `simulate` unchanged.
- **Existing results:** each simulator-driven result (J-5, effect update, effect cells, latency gate, power) is run once with the guard from committed code. Where no velocity was clipped and no ceiling hit, the output must be bit-identical to the committed one (checked and reported; nothing recommitted). Where any guard event occurred, the new output is the rerun and is committed with its counts. The J-19 gates and the replay are offline (unchanged by the scope).
- **CORRECTION (append-only) to the 2026-11-12 smoke-test entry:** "the decoder was fit on far less data than a session's 60-trial calibration, so this does not show whether a calibrated decoder is usable" was the reading at the time. The smoke decoder block had 214 ticks over 100 counts (mean 7,096 counts per tick), so the "cursor was unusable" finding is better explained by this encoder runaway than by the small calibration.
- **Pilot store:** `pilot/fixed_decoder.pkl` (from P1's clean calibration, written before the abort) is archived unused as `pilot/archive/P1-aborted-fixed_decoder.pkl`: not used, not deleted. P2 finds no store and makes its own, as P1 did.
- **P1 status:** stopped (stop criterion: the simulator was unusable). P1's setup, fist check and tuning results stand (gain 50 chosen in block 3). P2 is tomorrow morning (Willa), on the guarded encoder.

## 2026-11-12 (night, unattended) — J-5 under the encoder guard selects a different Wiener alpha; HYPER kept (conservative)
- J-5 rerun from 0c3bd48 (c7ff03a): Wiener best 10 lags alpha 1e3 (R² 0.638), was alpha 1e4 (0.568; now 0.611). Kalman (lag 0, q 0.3) and GRU (128) unchanged; Kalman R² 0.509 → 0.581, GRU 0.656 → 0.640.
- Not covered by a rule Willa gave tonight; conservative option: **HYPER in sim/decoders.py is not changed** (it feeds the spec and the power check), and the remaining reruns tonight use the current HYPER. Whether HYPER follows J-5's rule (alpha 1e3) is Willa's call in the morning; if it changes, the power check reruns with it.
- The effect update uses the Kalman only (unchanged choice), so it is unaffected by this question.

## 2026-11-12 (night, unattended) — Reruns under the closed-loop encoder guard: summary
All from committed code on a clean tree; old-vs-new tables are in each commit message. The neural activity is simulated.
- **J-5** (c7ff03a): Wiener 10/1e4 → 10/1e3 (R² 0.568 → 0.638); Kalman and GRU unchanged. HYPER kept (entry above).
- **Effect update** (1ab8a3c) and **cells** (f268bfd), information only: Δ 0.592 [0.456, 0.731] → 0.612 [0.471, 0.763]; F_late success 2% → 16.5%, A_late 74% → 76.5%; fixed offline R² late −0.99 → −0.20. Power at Δ 0.98–1.00 (unchanged), at 0.5Δ 0.55–1.00 → 0.58–1.00.
- **Power run 4** (from f268bfd): H11a P(supported) at drift scale 0 / 0.5 / 1 / 2: 0 / 0.20–0.40 / 0.90–1.00 / 1.00 → 0 / 0.55–0.75 / 1.00 / 1.00; P(not supported) at scale 0: 0.70 / 0.50 → 0.50 / 0.70 (24 / 36 per block; n = 20). H11b 0.1 supported / 0.9 inconclusive (unchanged).
- **Latency gate, guard counts only (no rerun; Willa).** I replayed the gate's exact blocks (same seeds, 30,000 ticks each) with the fast clock in the scratchpad, since the simulated user does not depend on wall time. Results, as velocity-clipped ticks / ticks with any channel above the ceiling / channel-ticks above the ceiling:
  - calibration: 6.4% / 5.8% / 0.096%;
  - Wiener: 5.2% / 5.7% / 0.099%;
  - Kalman: 4.2% / 4.5% / 0.079%;
  - GRU: 5.3% / 6.1% / 0.105%.
  The gate's timing verdict (6044deb) is about compute time and is not affected; the guard adds a few vector operations per tick.
- **How often the ceiling binds in normal operation** (strict counter), as ticks with any channel above the ceiling / channel-ticks:
  - Willa's real hand, P1: calibration 0.25% / 0.005%, tuning block 2 0.38% / 0.008%, tuning block 3 0.07% / 0.002%;
  - monkey M's day-0 kinematics: 0.04% / 0.001%;
  - the simulated user: 4.5–6.8% / 0.08–0.10%, because its speed is above the clip on 4–6% of ticks (95th percentile 22 cm/s) and it sustains near-clip speeds.
  For the real hand it is ~0. For the simulated-user results the guard binds on ~5% of ticks but on ~0.1% of channel-ticks, and the changes above are what that does.
- **Nothing is running.** The P2 preflight runs its own quiet check.

## 2026-11-13 — HYPER follows the J-5 selection under the encoder guard (Willa); power rerun queued after P2
- Willa: apply J-5's selection (c7ff03a) per the registered J-5 procedure, resolving the overnight hold (e8425fe). HYPER Wiener: 10 lags, alpha 1e4 → 1e3 (best validation R² 0.638; interior of the alpha grid, no extension needed). Kalman and GRU unchanged.
- Affected: the H11b decoders (Wiener) in C1/C2 and the power check's H11b arm. Not affected: the effect update and cells (Kalman only). The latency gate (6044deb) recorded alpha 1e4; alpha does not change the Wiener's per-tick compute (same 10 lags × 75 channels), so it is not rerun.
- Power check rerun with the new HYPER: queued to start only after P2 has finished and its records are committed (clean tree; P2 needs a quiet machine).


## 2026-11-12 (evening, during P2) — Pre-freeze usability changes: setup reference, hand-position screen before every block, hand scale and origin logged
- **What (Willa):** after P2 tuning block 1 clutched about twice as often as P1 block 3 (10.8% vs 5.7%) with a larger range of motion in the image, every setup and every block now starts on a hand-position screen: the live preview with a reference marker and "hand at reference: yes/no", SPACE accepted only within 0.05 image widths of the reference; the preview is switched off before the block (a block refuses to start with it on). Every block logs the setup origin and hand scale, its pre-block check, and a per-tick hand scale (wrist to index-finger knuckle); hand blocks report the median.
- **Reference:** P1's fist-check accept-open clip, whole-clip median (Willa's choice), because P1 tuning block 3's image position cannot be rebuilt: the setup origin was never logged, so blocks hold only origin-relative positions. Correction to my P2-block-1 comparison: its "median hand position" shift was relative to each session's own origin, not an image position; the range-of-motion, speed and clutch comparisons do not depend on the origin and stand.
- **Pre-freeze, usability only:** no criterion, no decoder, encoder or task parameter changes. The preview runs only on the hand-position screens (the tracker copies no frame while it is off). Tests: `tests/test_reference.py`; `tests/test_tracking.py` and `tests/test_pilot.py` updated to the new screen.

## 2026-11-12 (evening, during P2) — Speed-clip usability target: definition corrected to ticks driving the encoder
- **What (Willa):** the 2% speed-clip target counts the ticks driving the encoder (not clutched), the target's stated purpose (encoder saturation); the all-ticks fraction is still reported beside it (`speed_clipped_frac`, now with `speed_clipped_frac_driving`).
- **Timing, disclosed:** noticed after seeing P2 tuning block 1, where 89 of its 111 over-clip ticks (3.2% of all ticks) were clutched repositioning, which gives the encoder zero intended velocity; over driving ticks it is 22 of 3,137 (0.7%). P1 block 3: 16 over-clip ticks, all clutched (0.0% driving).
- **Not changed by this:** P2 block 1 still fails the usability criteria on acquisition time (median 2.26 s against 0.8–1.3 s) either way.

## 2026-11-12 (evening, after P2) — Pre-freeze usability: distance check on the hand-position screen; P2 observations
- **What (Willa):** the setup and pre-block screens also check the hand's distance to the camera: hand scale within 0.85–1.15 of the reference, shown as "move closer" / "move farther"; SPACE needs position and distance. The ratio is to the reference clip's held-still hand scale (0.177), not its whole-clip median (0.206), because the screens ask for a still hand and the held-still part is the same posture; the whole-clip ratio is logged too. With the whole-clip value, P2's main-stage setup (0.173) would read 0.84.
- **Observations from P2, recorded as such (Willa), not failures:** decoder-block speed clip 2.8–3.4% of driving ticks (the 2% target applies to hand blocks); hand scale 0.173 at the main-stage setup, 0.211 in calibration, 0.229–0.240 in the decoder blocks.
- **Pre-freeze, usability only:** no criterion, decoder, encoder or task parameter changes. Tests: `tests/test_reference.py` (distance check and refusal).

## 2026-11-12 (evening, after P2) — Audit by the simulator session of the motor-decoding session's changes here (c9b9c82, 5e76ad3, the uncommitted distance check); power order
- **Context:** Willa's simulator prompts went to the motor-decoding session by mistake (19:46–20:40; `docs/handoff-from-motor-decoding-2026-11-12.md`, aa67910). Willa asked this session to audit those changes against CLAUDE.md and the decision-log conventions, keep or fix them, and commit. The neural activity is simulated.
- **c9b9c82 (setup reference, hand-position screens, per-tick hand scale; speed-clip definition).** Kept. Audit:
  - *Convention breach:* the two decision-log entries were committed together with the code, not before it. Recorded here; nothing is rewritten (append-only).
  - *Criterion changed after a result:* the speed-clip target's definition (ticks driving the encoder) was changed after P2 tuning block 1 was seen. That needs Willa's OK. The entry attributes the change to Willa and discloses the timing, but the OK came through the other session; **Willa to confirm** before the pilot verdict relies on it. Under the old all-ticks definition, P2 block 1 is 3.2% ✗ (driving ticks: 0.70%, checked from the log here).
  - *Not a PILOT-parameter change:* gain, radius, filter, fist ratio and landmark were the same in all three P2 stages (`usability.json`; main stage `params_same_as_last_tune: true`). But the code changed within P2, between tuning block 1 (c0b0cf5) and block 2 (5e76ad3).
  - *Latency:* block trackers are now preview-capable processes (the preview is off during blocks) and compute a hand scale every frame. The latency gate (6044deb) ran on the old plain tracker. It is not rerun tonight (it needs a quiet machine, and the power run comes next). P2's in-session self-tests on the new tracker passed (compute p99.9 1.57 and 1.91 ms; limit 20 ms). Whether to rerun the gate before the freeze is Willa's call.
  - The other test edits (`equal_nan` in `test_determinism`, the rewritten preview source scan, fakes with `alive`/`message_live`) match the behaviour change and weaken no assertion on the encoder, decoder or task.
- **5e76ad3 (`pilot/reference_P1.json`).** Kept. It holds only medians, the clip name and the clip's sha256, with no frames; the clip stays in `data/clips/` (gitignored).
- **Uncommitted distance check.** Kept as written, including the held-still reference scale (0.177). That choice was the other session's, not Willa's. It is kept because the screens measure a still, open hand and the held-still part is the same posture. The whole-clip median (0.206) includes reaching, during which the hand scale is larger (P2 hand blocks: medians 0.209–0.211), so the whole-clip value would have said "move closer" at P2's main-stage setup (0.84), towards the drift the check is meant to catch. Both ratios are logged. The position check still uses the whole-clip median position (Willa's choice), 0.014 image widths from the held-still position (tolerance 0.05). This entry is committed before the code (convention); the code was written first, by the other session.
- **P2 notebook entry.** Kept after checking every number against `pilot/P2/`. One fix: the quiet-check idle values now list all three stages (0.964, 0.930, 0.955; 0.930, tuning block 2, was missing). Step-7 items not yet answered stay marked as not recorded.
- **Power, in order (no option is changed):** the queued watcher (b76268a) runs plain `checks/power.py` with the new HYPER once P2's records are committed. Then `checks/power_decisions.py --pilot pilot/P2/main-20261112-202034/usability.json` runs (Willa: pilot SD 0.598, dof 91). The protocol's `checks/power.py --stability` run is not started; Willa did not ask for it tonight, and H11a is estimation only (amended 2026-11-12). It is listed as open before the freeze.
- **Correction:** the entry headed "2026-11-13" above (b76268a), and the watcher's comment, were written on 2026-11-12 (evening). The date was mine and wrong.

## 2026-11-12 (evening, after P2) — Willa's answers to the audit (a148ce1): speed-clip correction confirmed; latency gate rerun before the freeze; no stability run
- **Speed-clip definition (driving ticks): confirmed by Willa.** The decision was hers, relayed through the motor-decoding session. The disclosed timing stands: it was noticed after P2 tuning block 1 was seen, and under the old all-ticks definition that block is 3.2%; on driving ticks it is 0.70%.
- **Latency gate: rerun before the freeze (Willa).** The tracker changed after the last gate run (6044deb): block trackers are now preview-capable with the preview off, and compute a hand scale every frame (c9b9c82). The gate (`checks/latency_gate.py`) is rerun on the final pre-freeze code, unchanged, on a quiet machine (planned: the morning of 2026-11-13), and committed before the freeze.
- **`checks/power.py --stability`: not run (Willa).** H11a is estimation only (the pre-freeze decision of 2026-11-12, after the G5 failure: no late-day model qualified), so the stability arm ("adaptive stable", an H11a contrast) is descriptive and a power check of it decides nothing. The protocol line (§2 step 6, "before the spec freeze, the power check is rerun with this SD") is satisfied for H11b through `checks/power_decisions.py`. `checks/power_stability.json` is not produced.
- **P2 pilot verdict:** with no accidental clutch noticed in the closed-loop blocks (Willa) and the confirmation above, P2 meets every "done" criterion (lab notebook). The pilot is done. The spec freeze still waits for Willa's OK, after the power rerun, `power_decisions.py` and the latency gate rerun.
- **Not done, waiting for Willa:** writing the final PILOT parameters to `sim/config.py` (§3: gain 50 cm/unit, the one value that differs from config; radius 1.5, filter 1.0/0.05, fist 1.284 and landmark 5 are already the config values). Not asked for tonight.

## 2026-11-12 (evening, after P2) — Final PILOT parameters written to sim/config.py (protocol §3; Willa)
- **What (Willa):** the parameters P2 met the pilot-done criteria with (`pilot/P2/*/usability.json`, f7ac42a; verdict in the lab notebook) go into `sim/config.py`, and each `PILOT` marker becomes "set at pilot, 2026-11-12 (P2)".
- **Value changed:** `TRACKING.gain_cm_per_unit` 30.0 → 50.0. Chosen in P1 tuning block 3 (one change, gain only: block 2's vertical range left the up targets out of reach) and used unchanged through P2 (`--gain 50`).
- **Unchanged, markers only:** target radius 1.5 cm, centre radius 1.5 cm, one-euro min cutoff 1.0, beta 0.05, fist ratio 1.284 (P1 fist check, e927b08). P2 ran at these config values.
- **Affected:** the camera hand only (`sim/hands.py`, the gain from image units to cm), so sessions, practice and future pilot blocks without `--gain`. Not affected: the dry run, the power check and `power_decisions.py` (the simulated user works in cm), the encoder, the decoders, the task rules and the analysis.
- **Order:** after the power rerun's commits and before the latency-gate rerun, so the gate runs on the final pre-freeze code (Willa). The gate's compute does not depend on the gain. The spec freeze still waits for Willa's OK.

## 2026-11-12 (evening, after P2) — analysis/final.py: load_modes reads the power-decisions path at call time (test-isolation defect, no behaviour change)
- **Found by** the full suite on the gain change: `tests/test_final_analysis.py::test_unblinding_needs_the_power_decisions` failed (DID NOT RAISE). `load_modes(path=POWER_DECISIONS)` bound its default at import, so the test's monkeypatch of `final.POWER_DECISIONS` was ignored. The test had passed only because `checks/power_decisions.json` did not exist before a9c5111. It is unrelated to the gain.
- **Fix (simulator session; conservative option, unattended):** `load_modes(path=None)` resolves `POWER_DECISIONS` when called. Production behaviour is the same: it refuses when the file is missing or a mode is pending, and otherwise returns the modes from `checks/power_decisions.json`. The test is unchanged. Pre-freeze, analysis code only; no rule, criterion or output changes.

## 2026-11-12 (evening, after P2) — Pre-freeze: C sessions use 32 trials per H11b block (Willa); load_modes fix OK'd
- **load_modes fix (d04a275, 67532f1):** Willa's OK.
- **Decision (Willa, pre-freeze):** H11b is estimation only (a9c5111), so the C sessions (C1, C2) use **32 trials per block** instead of the default 16, to tighten H11b's confidence intervals. The basis is blinded pilot information only: P2's pooled within-block SD and seconds per trial, with no condition labels. It was made before any outcome, and no C session has run. The mode stays **estimation only**: no verdict at any count, so 32 does not switch on a test. The power at 32 (0.426, a9c5111) is information, not a criterion.
- **At the freeze:** the schedule is generated with `trials={"h11a_block": 24, "h11b_block": 32}` (`sim/schedule.write`). `checks/power_decisions.json` keeps its rule output (H11b per_block 16), and the count used is this entry's. Practice 16, calibration 60 and the H11a blocks 24 are unchanged.
- **30-min cap check (the power-decisions formula and P2's timings):** fixed part 9.06 min (practice 0.96 + calibration 2.90 + H11b fits 0.05 + 5 rests × 1.03), plus 6 blocks × 32 × 4.40 s = 14.09 min, gives **23.2 min ≤ 30 ✓**. Adding P2's measured main-stage overhead (setup, self-test, screens, adaptive fit: 1.3 min) gives **24.5 min ≤ 30 ✓**. Margin: the session stays within 30 min up to 6.1 s per trial (6.5 s without overhead), 39% above P2's 4.40 s. P2's rate comes from Kalman blocks; the Wiener and GRU blocks may be slower. The cap from the rule is 40 per block (28.0 min with overhead).
- **Not affected:** H11a (24 per block; S1–S8), the analysis rules and modes, and the latency gate (per-tick compute does not depend on the trial count). Neural activity is simulated.
- **Next (Willa):** the latency-gate rerun on the final code on a quiet machine (morning of 2026-11-13), then the freeze with Willa's OK, then the one-time practice. Nothing runs before then.

## 2026-11-12 (night, pre-freeze) — Sessions always complete; session lengths recorded; trial counts from config; results guard; end-to-end dry run (Willa)
- **(1) Pre-registered (Willa): every session runs all of its scheduled trials, even past 30 min.** The 30-min figure is a planning target: it sizes the trial counts (power decisions; a05c028), but it is not a stop rule. A session ends early only for discomfort (pain, arm fatigue ≥ 8/10) or a §4 stop criterion; the abort and redo rules (design §5.5) are unchanged. Nothing in the code stops a session on time. The block tick cap (`Block.max_ticks`, 2 × (timeout + 1) s per trial) is a safety bound that every trial's timeout keeps out of reach. **Each session's actual length is recorded** in `session.json`: `wall_minutes` (monotonic clock, start to end, including rests and screens), `block_minutes` (block ticks × 20 ms) and `rest_minutes`, plus `over_planning_target` (wall > 30 min; information, never a criterion).
- **(2) Trial counts from one committed config value:** `config.TRIALS_PER_BLOCK = {practice 16, calibration 60, h11a_block 24, h11b_block 32}`. `sim/schedule.py` reads it, and `make`/`write` no longer take an override. This makes a05c028's counts the code's, not a note for the freeze. Test: `tests/test_schedule.py`. Effect on later dry runs and power reruns: the C sessions run 32 per block (from 16); existing outputs are unchanged and are not rerun.
- **Results guard (Willa: dry-run output in a scratch directory the analysis refuses for real results):** `analysis/final.run` refuses to write `results/` unless the sessions and schedule are the repo's own `sessions/` and `schedule/`. A scratch or synthetic directory can therefore be analysed only into a scratch output. Test: `tests/test_final_analysis.py`.
- **(3) End-to-end dry run on the final code (after (1) and (2) are committed):** a draft schedule (`sim.dryrun`, a different seed, never the frozen schedule), with S1 and C1 run with the simulated user on the fast clock through `protocol.run_session`, the session code the runner calls. The runner's preflight (freeze, quiet machine, camera, display) cannot run before the freeze or without the webcam, so it is not covered. Then `analysis/final.py` in blinded mode on those sessions, all into `scratch/dryrun-e2e-*` (gitignored). Reported: timings, encoder-guard counts and any failure. Synthetic data; the neural activity is simulated.
- **Dry-run result (0766924, clean tree; `scratch/dryrun-e2e-20261112-212124`, gitignored; synthetic, simulated neural activity):** C1 and S1 completed all scheduled trials: C1 practice 16, calibration 60, 6 × 32; S1 practice 16, calibration 60, 4 × 24. The blinded analysis ran with no integrity problem (sealed key matches; 0 of 288 trials excluded; no reruns) and listed the 8 unrun sessions as missing. The results guard refused `--out results` for these sessions, and `results/` was not created. No failure. Simulated block time: C1 16.9 min (32 per block), S1 8.5 min. Encoder guard on the simulated user: velocity clipped on 4–7% of ticks per block, ceiling hits on 4–9% (one C1 decoder code is the highest; consistent with 2026-11-12's simulated-user figures).

## 2026-11-12 (night, pre-freeze) — Amendment: small-sample t intervals beside the bootstrap; H11b's bootstrap labelled conditional on C1/C2 (Willa); practice order kept
- **No data exist:** no real session has run (`sessions/` does not exist), and nothing is unblinded. Planning basis: docs/precision-note.md (49c7020), which flagged that resampling 2 sessions understates between-session uncertainty.
- **H11b:** the registered block-bootstrap intervals are unchanged and are reported explicitly as **conditional on the two C sessions** (within-session uncertainty only; C1 and C2 are not a sample of sessions). Beside them, a **conservative small-sample interval** is added for every pair, on both the offline R² difference and the closed-loop difference: a t interval on the two session-level differences d_s (mean ± t₀.₉₇₅,df · sd/√n), **df = n_sessions − 1 = 1**.
- **H11a:** beside the bootstrap, a **t interval on the session-level slopes**: OLS of each session's cell mean log T (S1–S7) on x = log10(1 + day), for the fixed slope, the adaptive slope and the difference (the slope of y_fixed − y_adaptive). The SE comes from the residual variance, with **df = n_sessions − 2 = 5**.
- **Role:** both are reported intervals and change no verdict. Both hypotheses are estimation only (a9c5111), and the verdict rules (for the record) still use the bootstrap. The report labels each interval with its method and df.
- **Implementation:** `analysis/final.py`, from the session-level estimates the analysis already computes (per-session cell means; per-session offline R² from each C session's `02_offline.npz`). Tests on synthetic sessions with known answers. The precision note's caveat will point to this amendment.
- **Practice order (Willa):** protocol §7 is kept: the one-time practice runs once, after C2 and right before S1. Tomorrow (2026-11-13) is only the latency-gate rerun and the freeze.

## 2026-11-12 (night, pre-freeze) — Correction to design §10's G5 sentence (Willa)
- design-v0.md §10 ("Late-day model") said day 508's G5 Wiener was "trained on real day-0 data". The code (`checks/encoding_known_answer.py`, revision 2: "the same gates on that day's own split and model, G5 training on that day's training block") trains it on **day 508's own real training block**. It then scores it on day 508's held-out test block fed real counts (R² 0.415) and simulated counts (0.325). The numbers, the ratio (0.78), the gate (≥ 0.8) and the consequence (H11a estimation only) are unchanged; only the description was wrong. Found while checking the summary draft against the code.

## 2026-11-12 (night, pre-freeze) — Design change: a third H11b session, C3 (Willa; no data exist)
- **What:** H11b gets a third session, **C3**: the same design as C1/C2 (day 0, three decoders in ABCCBA, 32 trials per block, the same calibration and fits). It runs after C2 and **before the one-time practice and S1**. Order: C1, C2, C3, practice, S1–S8: **11 sessions** (Willa schedules them; the calendar rule is unchanged).
- **Counterbalancing (continuing the scheme):** each of the three decoders is the first decoder in exactly one C session (a permutation of the three, at random). The other two follow in a random order, then the mirror: ABCCBA.
- **Why:** H11b's small-sample t interval (amendment b18d37b) gets **df 2** instead of 1. The bootstrap intervals stay labelled as conditional on the C sessions (now C1–C3).
- **Mode unchanged:** H11b stays **estimation only**, 32 per block. The power decision (a9c5111) was computed with 2 C sessions (`checks/design_power.h11b_rep`). It is not rerun (Willa, no power reruns tonight), and a note says so. With 3 sessions the power could only be higher, and it decides nothing now.
- **Changes:**
  - code: `sim/schedule.py` (C3 and the counterbalancing), `sim/runner.py` and `sim/practice.py` (practice after C3), `analysis/report.py` (H11b runs when every scheduled C session is complete, not "2"), `analysis/final.py` (labels; counts from the schedule);
  - docs: the protocol, the checklist, the README, a design §11 amendment line, the power_decisions note, the precision note (new expected half-widths) and the summary draft;
  - tests.
- Pre-freeze; no session has run.
- **Follow-up (Willa):** the stale "C1 and C2" text is updated in place, replacing the reading note: design §5.3, §5.4 (the C-session length line and the 11-session calendar target), §7 (H11b) and the status line's session count; and `checks/power.py`'s docstring (its H11b arm follows the schedule, so it already runs C1–C3). Amendment 26 stays as the record of when the change was made. Dated decision records (§11 item 20, which says "after C2" as decided on 11-11) are left as written.

## 2026-11-12 (night) — Latency gate run 3 on the final pre-freeze code (b2da3f8): FAILED (GRU); no freeze
- **Watcher bug (simulator session):** the watcher meant to start the gate when the machine was quiet (21:46–22:22) piped `sim.quiet` into a second Python process. `sim.quiet`'s own tree covers only itself, its parent and its descendants, so that sibling process was always flagged and all 32 polls failed. The gate never started. It was stopped by its PID file. A clean check (output to a file) passed at 22:23. Willa chose to run the gate at once ("gate now").
- **Run 3** (`checks/latency_gate.py`, unchanged, at b2da3f8, clean tree, 22:24–22:54). The machine was quiet before (idle 0.950) and after (0.985); Willa did not touch the Mac.
  - Wiener: pass, 0 missed ticks, compute p99.9 0.30 ms.
  - Kalman: pass, 0 missed ticks, p99.9 0.25 ms.
  - **GRU: FAIL, 11 missed ticks** (max late 84.9 ms, max compute 91.3 ms; p99.9 2.02 ms, which passes).
- **The stalls:** all in one burst about 5 s long, 188–193 s into the GRU run. They are spread across every stage of the tick (one tick spent 86.9 ms reading the hand sample from shared memory; others in the encoder, task and decoder), with no GC (≤ 0.73 ms per tick over the run). The power log shows no sleep or display-sleep event (sleep and display sleep are off). The pattern is the whole process being descheduled, not the GRU's compute. **The cause is unproven**, as with run 1 (5228c37).
- **Status:** the freeze requires a gate pass on the final code, so **no freeze**. The criterion is unchanged. Whether to rerun, investigate, or treat this as a known limit is Willa's call (a change to a gate after seeing its result needs her OK). C1 cannot run until the freeze.

## 2026-11-12 (night) — Pre-registered before the gate rerun (Willa): environment fixes only, gate criterion unchanged; run 3 disclosed deviation; watcher fix
- **Gate criterion unchanged:** per decoder, compute p99.9 ≤ 20 ms and 0 missed ticks (none > 20 ms late), over 30,000 real-time ticks on a quiet machine.
- **(a) App Nap and sleep:** the gate and every session (`runner session`, `runner practice`) declare an NSProcessInfo activity (user-initiated, latency-critical; via the Objective-C runtime) for their lifetime, and run under `caffeinate -dimsu` (started by the process itself, watching its own PID). Both are recorded in the output (`environment`).
- **(b) External sampler during the gate:** a separate process (`tools/sampler.sh`, a child of the gate) logs every 1 s: wall time, the frontmost app, and the top processes by CPU. It is saved beside the gate output (`checks/latency_gate_sampler.log`). The gate records each decoder block's wall-clock start, so each stall can be matched to the sampler. The sampler adds a small load (one `ps` and one `lsappinfo` call per second), disclosed here.
- **(c) Procedure:** before the gate and every session, quit the Claude desktop app and turn on Do Not Disturb/Focus (gate docstring, session checklist). The gate, session and practice preflights print and record a **warning** (not a refusal) if the Claude desktop app is running.
- **Run 3 (02f23b6) is recorded as run under a disclosed deviation:** an automatic focus change by another app. Willa saw the Claude desktop app come to the front by itself (no input from her). From the unified log, a coincidence in time, not proof:
  - 22:27:02: the app's Info.plist was rewritten (the app auto-updated on disk during the gate; now version 5.11492.2);
  - 22:47:12–15: the old Claude process (58040) closed its windows and exited;
  - 22:47:19: a new Claude process (62261) was launched and made itself frontmost (SetFrontProcess, 22:47:19.833; WindowServer "Process now frontmost");
  - Spotlight (`mds`) was the busiest logger in the window.
  - The GRU stall is estimated at 22:47:18–23 (±10 s; from the run's end time and block order; run 3 did not record block wall times). No App Nap or throttling event is logged for the gate's Python process (runningboard does not role-manage it; it holds a power assertion).
- **Watcher fix:** `python -m sim.quiet --exit-code` exits 0 when quiet and 1 otherwise, writing its JSON to a file, so no second Python process parses it. The watcher (`tools/when_quiet.sh`) uses only that. Tests: a sibling Python process is flagged by the quiet check (the bug), the exit code matches the check, and the watcher starts its command only on exit 0 (stubbed check).
- **Rerun:** a watcher starts at 06:45 on 2026-11-13. It waits for a clean tree at the committed HEAD and for the quiet check, then runs the gate. It is reported in the morning, and nothing is frozen without Willa's OK. **If it fails again: report the sampler's view of each stall, and stop.**

## 2026-11-12 (night) — Latency gate run 4 on the final pre-freeze code (271fbdc): ALL PASS
- Run with the pre-registered environment (175ae62), 23:25:59–23:56, started by `tools/when_quiet.sh` on its first poll. Willa had paused the motor-decoding session, quit the Claude desktop app (none running at the start: `claude_app_pids` []) and left the Mac untouched. App Nap activity declared; caffeinate PID 65128. Quiet before (idle 0.963) and after (0.987).
- Wiener, Kalman and GRU: **pass, 0 missed ticks each**, compute p99.9 0.29 / 0.29 / 0.45 ms (max 0.94 / 0.88 / 1.32 ms), latest tick 7.7 ms; no stalls; GC ≤ 1.11 ms per tick.
- Sampler (`checks/latency_gate_sampler.log`, 1,749 samples at 1 s): Terminal was frontmost the whole time (no focus change). Brief background daemon spikes (PerfPowerServices, siriinferenced, photoanalysisd, UsageTrackingAgent; ≤ 9 s each) caused no missed tick.
- This is the gate result on the final code. Run 3 (02f23b6) stays recorded as failed under a disclosed deviation. The freeze waits for Willa's OK.

## 2026-11-13 (00:00) — SPEC FREEZE (Willa's OK)
- Willa: "OK to freeze", after latency gate run 4 passed on the final code (6bdea9a).
- **The freeze commit** is the commit that adds `docs/specs/experiment-j-v1.md`: a header, then design-v0.md verbatim. The header gives the base code commit, frozen config values, trial counts, modes, the sha256 of the analysis files, the known limits and the **full latency-gate history** (Willa: run 1 fail, Mac in use; run 2 pass; run 3 fail under the disclosed deviation; run 4 pass on the final code with the App Nap/caffeinate fixes). This decision log, up to and including that commit, is part of the spec by reference.
- **Then, in one commit:** `config.FREEZE_COMMIT` = that commit; the README status; the session schedule generated once (`sim/schedule.write`, random seed) with `schedule/schedule.json` committed and `schedule/key-sealed.json` gitignored.
- **Sealed-key backup (Willa):** a copy outside the repo, in `~/Documents/j-sealed-key-backup/`. It is not opened and not committed. Both copies are verified against the committed `key_sha256`.
- `tests/test_runner.py::test_session_refused_until_freeze` now sets `FREEZE_COMMIT = None` itself (it asserted the real value was None). It tests the same refusal.
- Changes after the freeze are dated amendments and are reported (design §6). C1 is 2026-11-13 at 08:00.

## 2026-11-13 — Disclosed deviation: decoder identities in C1's logs; post-freeze amendment A1 (logging only); limitation: encoder saturation (Willa)
- **Deviation (disclosed):** `sim/loop.py` writes the decoder's name (`decoder`) and fingerprint (`decoder_fingerprint`) into every block's meta, and `sim/protocol.py` writes H11b's `decoder_fingerprints` (name → fingerprint) into session.json. In H11b sessions that puts each code's condition in the logs, contrary to J-15 ("logs carry the block code only"). Found after C1, while reporting its blinded usability. C1's records were committed unedited (3bd9bfb). Willa has seen no code→decoder mapping and will not open those fields before unblinding. Claude saw one C1 code's mapping while listing the block meta keys and has not disclosed it. C2 and C3 use different codes in independently drawn orders, so C1's mapping says nothing about them. The analysis never reads these fields.
- **H11a has the same path, less directly:** the block meta's `decoder_fingerprint`, together with session.json's `fixed_fingerprint`/`adaptive_fingerprint`, would map each H11a code to its condition. The decoder name there is Kalman for both conditions.
- **Amendment A1 (post-freeze, Willa; logging only, no analysis change), from C2 on, every session:** `sim/protocol.py` removes `decoder` and `decoder_fingerprint` from each block's meta before the block is saved. It writes them, together with H11b's `decoder_fingerprints`, to a sidecar `sessions/<S>/decoder-identity-sealed.json`, which is gitignored and rewritten after each block. Its sha256 is committed in session.json (`decoder_identity_sha256`). The sidecar is sealed like the schedule key and opened only at unblinding.
  - **Kept in session.json:** H11a's `fixed_fingerprint`/`adaptive_fingerprint`. `analysis/final.py`'s integrity check reads them (S1 fixed = adaptive; S2–S8 load S1's fixed decoder), and "no analysis change" rules out moving them. Once the block logs carry no fingerprint, they no longer link a code to a condition. This reading is conservative and is reported to Willa.
  - **Unchanged:** `sim/loop.py`, `sim/logio.py` (a frozen analysis file) and every analysis file, so no frozen analysis-file hash changes. The pilot, gate and checks keep their logging.
  - **Test:** a dry run of C1, S1 and S2 in which no block JSON or session.json contains a decoder name (Wiener, Kalman, GRU) or a block-level fingerprint; the sidecar exists, is gitignored and matches its recorded hash.
- **Limitation (Willa), to be reported after unblinding:** in C1's three NE attempts the encoder guard's velocity clip bound on 15–19% of ticks (the speed clip on 16–21% of driving ticks), against 2–4% in the other blocks. A poorly performing decoder may therefore be degraded further by encoder saturation: poor control → fast corrective hand movement → saturated simulated activity → worse decoding. The H11b comparison then confounds decoder quality with saturation.
- **Planned post hoc analysis (labelled post hoc), at unblinding:** a breakdown of encoder-guard fractions (velocity-clipped ticks, ceiling-hit ticks, speed clip on driving ticks) by decoder and session, over every attempt, reruns and replaced first attempts included. It is descriptive and decides nothing. It is not implemented before unblinding.

## 2026-11-13 — Post-freeze addition (Willa): figures/report generator, reporting only
- **New file `analysis/figures.py`** (not one of the frozen `ANALYSIS_FILES`; no frozen file changes). Its only input is `analysis/final.py`'s output (`analysis.json`), recorded with its sha256. It computes no new statistic and changes no verdict. Every interval it draws is copied from `analysis.json`. The only derived quantities are plotting conveniences: the OLS intercept that places each H11a slope line through the session means (the slope is final.py's), and differences turned into log-T units, which is a sign flip of final.py's closed-loop score (−mean log T).
  - (a) **H11a:** session mean log T by recording day (x = log10(1 + day)) for fixed and adaptive (S1–S7), with S8 shown separately as the learning check. The slopes (fixed, adaptive, fixed − adaptive) come with final.py's bootstrap 95% CIs (90% for adaptive as well) and its t intervals (df 5), and ±δ is marked. final.py gives no per-session CI, so none is drawn.
  - (b) **H11b:** per decoder, closed-loop mean log T against offline R² (each session and the C1–C3 mean), plus pairwise differences with final.py's bootstrap 95% CIs (labelled conditional on C1–C3) and t intervals (df 2).
  - (c) **Usability per session**, from the blinded stage: blocks, trials, exclusions, reruns and replaced attempts, missed ticks, timing flags, integrity problems.
  - **Encoder-guard counts are not in final.py's outputs** (it reads trials and timing only), so the generator cannot show them while reading only `analysis.json`. This is reported to Willa. The planned post hoc guard breakdown by decoder (entry above) is a separate, labelled analysis at unblinding.
- **Blinding:** without an `unblinded` section, only (c) is produced. Writing under `results/` requires a clean tree, and `analysis.json` must be the one in `results/`. A dry-run analysis goes to scratch only.
- **Every output opens with the statement** that the neural activity is simulated and that I am the only participant.
- **Test:** end to end on a full dry run (all 11 sessions; synthetic drift; simulated user) → `final.run(--unblind)` in a temporary directory → figures and report. Plus unit tests of the interval copying and the blinded-only path.

## 2026-11-13 — S2 preflight check (no session run); fix: S1's fixed decoder is committed with S1. Figures: encoder-guard counts (Willa, option 1)
- **Correction:** I said on 2026-11-13 that S2, S3 and S6 (day 508) cannot run until E reports. That was wrong. E reported on 2026-11-12, and `config.E_REPORTED_COMMIT` = motor-decoding 3276336 was set in d379b8b.
- **S2 preflight, step by step, at f1a97bf without starting a session:**
  - **Passes:** `check_git` (frozen, descends from c980ef2, clean, schedule committed); `guards.check_day(508)` (E_REPORTED_COMMIT set; all recording days allowed); `build_encoding.load_for_day(508)` (fingerprint 4afd22c5f9e9a87d matches the committed manifest; `source` = fit; `models/encoding/day508.npz` and the manifest are tracked and unchanged since 3e2a0a5 / cb6d6f4); no leftover S2 directory (attempt 0).
  - **Day 508's gates:** `checks/encoding_known_answer_day508.json` (built at 3e2a0a5, same commit as the model) has all_pass False: G1 fails (as for day 0; it meets the qualification floor) and G5 fails (0.78 < 0.80). It is used under the 2026-11-12 amendment (H11a estimation only, late day 508; `config.H11A_LATE_DAY` = 508). The runner does not check gate results, and this is not a blocker.
  - **Not blockers by design:** the runner runs sessions in schedule order, so today it would run C2, not S2. Before S2 come C2, C3, the practice and S1. S2 also needs S1's fixed decoder (`sessions/fixed_decoder.pkl`), which S1 writes.
  - **Blocker found:** S1 writes `sessions/fixed_decoder.pkl`, which is not gitignored, but the runner's message after a session says only "commit sessions/S1 now" (the checklist also says `sessions/<S>/`). If only `sessions/S1` were committed, the untracked pickle would leave the tree dirty, and `check_git` would refuse S2 (and every later session).
- **Fix (pre-session; runner message and checklist only, no protocol or analysis change):**
  - `sim/runner.py`: after a session, the message lists the exact paths to commit, through a small helper `paths_to_commit(session)`. That is `sessions/<S>`, plus `sessions/fixed_decoder.pkl` after S1. Test included.
  - `docs/session-checklist.md`: after S1, the fixed decoder is committed in the same commit.
  - The pickle is committed, not gitignored, so the decoder S2–S8 load is preserved in history. Its name says "fixed" but no code, and its fingerprint is already in S2–S8's session.json (amendment A1 keeps it).
- **Figures, encoder guard (Willa, option 1):** `analysis/figures.py` also reads each complete session's `session.json` (blinded data), but only the per-block `encoder_guard` counts, `n_ticks`, `label` and `code`.
  - **Blinded:** totals per session only, never per code. Closed-loop blocks are pooled over every attempt, reruns and replaced first attempts included. The hand blocks (practice and calibration) are pooled separately. Shown: velocity-clipped ticks, ticks with any channel at the ceiling, and channel-ticks at the ceiling, as fractions of ticks.
  - **Per code, only when analysis.json is unblinded and its sealed key matched:** each code with its condition, read with `schedule.condition_of` as `analysis/report.py` does at unblinding. This is the planned post hoc breakdown (entry above), labelled post hoc and descriptive.
  - Writing under results/ also requires the real sessions/ and schedule/ directories.

## 2026-11-14 (night, after C2) — Post-freeze amendments A2 (calibration-quality rule) and A3 (camera check in the session preflight) (Willa); C2 aborted under A2
- **Disclosure:** both amendments were written after Willa saw C2's blinded usability (tracking loss and excluded trials per block, speed clip, clutch, hand scale, timing, session encoder-guard totals). No outcome of any session (acquisition times, offline R², any H11a/H11b quantity) has been computed or seen. They are outcome-blind and are logged here before any code.
- **What prompted them (blinded):** in C2, tracking was lost on 15.5% of calibration ticks, and 13 of 60 calibration trials (21.7%) had tracking lost on > 10% of their ticks. All three decoders were fit, and offline R² computed, on that block. Block 1 then had 24 of 32 trials excluded and was rerun under the existing rule. No frozen rule covered calibration.
- **A2 (every session, C1 included):** if more than 10% of a session's calibration trials are excluded (tracking lost on > 10% of the trial's ticks: the existing exclusion rule, `protocol.excluded_fraction`), the session attempt is treated as aborted. The reason (excluded count, fraction, threshold, "A2") is logged in abort.json, the attempt's data are kept under `sessions/_aborted/` and reported, and the session is redone under the existing abort rules (design §5.5: seeds + attempt index, at most 2 redos).
  - **In a session:** checked right after the calibration block, before any decoder is fit. It aborts the attempt through the existing automatic abort path.
  - **Already completed sessions:** a runner command applies A2 to a completed session's logs (calibration trials and per-tick `tracked` only; nothing else is read). It refuses if the session passes A2, and refuses if a later scheduled session is already complete, so no completed session that a later one depends on is moved. abort.json records that the session had completed and that A2 was applied after it.
  - **C1:** 0 of 60 calibration trials excluded. It passes and stays complete.
  - **C2:** 13 of 60 (21.7%). It fails and is aborted as attempt 0. The runner's next session is the C2 redo (attempt 1, seeds + 1), on the same recording day with the same codes and block order as the schedule entry.
- **A3 (every session's preflight; the pilot and the pre-S1 practice are unchanged):** after the hand is set at the reference and before the latency self-test, a 10 s camera check with the hand held at the marker. It needs a frame rate ≥ 25 fps (new frames counted over the 10 s) and tracking lost on < 1% of 20 ms polls. Otherwise the runner refuses to start. Nothing has been written to the session directory yet, so it is not an attempt. The result is recorded in session.json (`camera_preflight`). The thresholds are the checklist's existing manual camera-check thresholds.
- **Blinding fix found while planning A2 (logging only):** `.gitignore` ignores `sessions/*/decoder-identity-sealed.json`, which does not match an attempt moved to `sessions/_aborted/<S>-a<n>/`. Without a fix, committing an aborted attempt would commit its sealed decoder identities. The pattern becomes `sessions/**/decoder-identity-sealed.json`, with a test for both paths.
- **Unchanged:** every analysis file (no frozen hash changes), the exclusion and rerun rules, the latency self-test and the quiet check. `analysis/final.py` already lists aborted attempts from abort.json and reads only complete sessions.
- **Not covered by A2:** the 2026-11-13 planned post hoc encoder-guard breakdown ("every attempt") was specified before any aborted attempt existed. Whether it includes aborted attempts such as C2-a0 is for Willa to decide before unblinding.

## 2026-11-15 — Post hoc encoder-guard breakdown includes aborted attempts (Willa, before unblinding); A3 camera check added to the pre-S1 practice
- **Guard breakdown (decision recorded before unblinding; no outcome seen):** the planned post hoc encoder-guard breakdown (2026-11-13 entries; figures per code after unblinding) includes C2-a0 and every other aborted attempt. Aborted attempts are labelled "aborted" and shown separately from completed sessions, never pooled with them. It stays post hoc and descriptive, and decides nothing.
  - **Not yet implemented:** `analysis/figures.py` reads only complete sessions' session.json. An aborted attempt can lack session.json (an abort mid-session), so its guard counts would come from each block JSON's `meta.encoder_guard`. This is reporting-only code and waits for Willa's OK. No analysis file changes.
- **A3 in the pre-S1 practice (Willa):** `sim.runner practice` runs the same 10 s camera check (≥ 25 fps, < 1% tracking lost) after the hand is set at the reference and before any practice block. If it fails, the runner refuses before anything is written to `sessions/_practice/`. The result is recorded in practice.json (`camera_preflight`). The pilot is unchanged.

## 2026-12-02 — S2 attempt 0 aborted by Willa (Esc in block 2): decoder behaviour, not discomfort
- **Reason (Willa, logged in `sessions/_aborted/S2-a0/abort.json` as `participant_reason` before any block data was read; the runner's automatic reason is kept unchanged):** Willa pressed Esc during block 2 (`04_block_CQ`) because the cursor didn't respond to her hand and drifted steadily to the top of the screen.
- **Trigger:** the abort was triggered by the decoder's behaviour, not by discomfort or fatigue. Willa has been reminded to keep going through hard blocks from now on. Esc stays reserved for discomfort and the other stop criteria.
- **Runaway check (block 2 only; encoder-guard counters, per-tick counts and timing; no trial, cursor, decoded or outcome data read; no code shown):** no runaway signs as in P1. Over 1,233 ticks: 340 ticks with the velocity clipped (27.6%); 91 ticks with any channel at the ceiling, 145 channel-ticks; at most 45 counts per tick summed over the 75 channels, 0 ticks over 100, at most 12 in one channel-tick (day 508's ceilings are 3–12). Timing: tick lateness at most 0.02 ms, 0 ticks late by more than 20 ms; compute at most 0.36 ms, render at most 1.59 ms, GC at most 0.09 ms. 234 ticks had hand speed over 40 cm/s, so the guard was clipping a fast hand and kept the counts bounded.
- **Open (for Willa; nothing changed):** design §5.5 / §11.16 redoes an attempt aborted for any reason. This abort, though, followed what the decoder did in one coded block on the late day, so the abort itself may carry information about that block's condition. Whether and how the report treats S2-a0 beyond listing it is Willa's call. Neither the code nor its condition was looked up.
- **Next:** S2 attempt 1 (seeds + 1), same recording day, codes and block order.

## 2026-12-07 — Before unblinding (Willa's decisions, recorded before any outcome is seen)
- **Usability-script change (outcome-blind, reporting only):** from S6 on, by Willa's request, the lab notebook reports blinded usability at session level only (no per-block or per-code figures, so none can stand in for a decoder). For S7 the scratch usability script was changed to print session totals only. Its inputs are unchanged: trial spans, `tracked`, `clutched`, hand velocity, timing and guard counters; no acquisition times, cursor or decoded output. Run on S6, it reproduces S6's entry exactly, and on S7 it reproduces S7's. No criterion, rule or analysis changes. Previously recorded only in the S6–S8 lab-notebook entries.
- **S2-a0 (Willa; resolves the open item of 2026-12-02):** the report lists S2-a0 as an aborted attempt, with a disclosed limitation. The abort followed the decoder's behaviour in a coded block (`04_block_CQ`), so it may carry information about that block's condition, and S2's redo (attempt 1) had prior exposure to that condition. No analysis change; disclosure only. S2 attempt 1 is analysed as the completed session, as final.py already does.
- **Aborted attempts in the post hoc guard breakdown (Willa; implements 9dfea99):** `analysis/figures.py` adds C2-a0 and S2-a0 to the planned post hoc encoder-guard breakdown (unblinded only), per code, labelled "aborted", in their own table and as hollow markers right of a divider in `fig_guard_by_condition.png`. They are never pooled into `by_condition`. From an aborted attempt only each block JSON's meta label, code, n_ticks and encoder_guard are read; its identity sidecar is never read. Reporting only; `analysis/final.py` is not touched. Test: `tests/test_figures.py::test_aborted_attempts_are_listed_separately_never_pooled`.
- **Note on the 2026-11-11 final.py entry (line 70, "all 10 scheduled sessions"; not rewritten):** stale wording. Since C3 was added (2026-11-12) the schedule has 11 sessions. Read-only check: `final.inventory` takes the session names from `schedule.json` (11: C1–C3, S1–S8), and `final.run --unblind` refuses unless none is missing or unfinished. Today, with final.py unchanged since c980ef2: 11 complete, 0 missing, 0 unfinished, 0 unknown; integrity: sealed key matches, 0 problems.
- **Questionnaire (S4–S8):** no ratings were given for S4–S8 (each request's fields were unfilled placeholders, or none were given), so none are recorded or reconstructed, as for C2-a0.
- **Found, not changed:** `tests/test_amendments_a2_a3.py::test_a2_on_the_real_c2_fails` fails. It applies A2 to `sessions/C2` first, which since 2026-11-18 is the completed attempt 1 (it passes A2), not C2-a0. Stale test; no code is affected. Left for Willa.

## 2026-12-07 02:03:27 -0500 — UNBLINDING (Willa's OK, 2026-12-07)
- Pre-unblinding checks re-run at HEAD 81e743e, all pass: (1) C1–C3 and S1–S8 complete (final.inventory: 11 complete, 0 missing, 0 unfinished, 0 unknown; integrity: 0 problems), C2-a0 and S2-a0 recorded as aborted (sessions/_aborted/, abort.json); (2) clean tree; (3) analysis/final.py byte-identical to c980ef2 (blob 936ade6d); (4) sha256(schedule/key-sealed.json) = ad1692352ddbeccb…, matching schedule.json; (5) A1 (2026-11-13), A2 and A3 (2026-11-14/15), the aborted-attempt guard breakdown (2026-11-15) and the usability-script change (2026-12-07, above) are logged before this entry.
- Next: `python -m analysis.final --unblind` then `python -m analysis.figures` on this commit; outputs committed as produced.

## 2026-12-07 (after unblinding) — S5 key exposure: Willa's statement, analyst side, and corrected/added deviations
- **Recorded after unblinding.** Everything in this entry was written after the unblinding entry above (2026-12-07 02:03:27 −0500) and after the unblinded results were committed (f85f489, a0bc4ce).
- **Participant side (Willa's statement, 2026-12-07, verbatim):** "I did not expand or see that output at all." It was recorded after unblinding and can't be independently verified.
  - **Context:** the output was a Bash tool result in a terminal Claude Code session (CLI 2.1.336; transcript `3d0526dd…`) at 2026-12-03 21:23:39 EST. The command was `grep -rn "S6" schedule/*.json 2>/dev/null | head -5`. The CLI likely showed the result collapsed: the key was line 9 of a 10-line output. What was actually rendered can't be verified, and the full output is stored verbatim in that transcript file.
  - **Scope:** the printed line was the whole of `schedule/key-sealed.json`. It covered the code→condition mapping for every session, **including S6, S7 and S8, before those sessions ran** (S6 started 2026-12-04 22:46:26, about 25 h later).
- **Analyst side (Claude):** Claude saw the key in that conversation. The unblinded analysis was produced by frozen code: `analysis/final.py` is byte-identical to c980ef2 (blob 936ade6d), and `analysis/report.py`, `outcomes.py` and `rules.py` are unchanged since the freeze. The conversations that handled S6–S8 were not the one that saw the key. They received only a note that the exposure had happened (memory note and the S5 lab-notebook entry), not the key. `analysis/figures.py` (reporting only) was changed before unblinding (81e743e) to add aborted attempts to the post hoc guard breakdown; it copies intervals from `analysis.json` and computes none.
- **Deviation list (as reported to Willa at unblinding), corrected and extended:**
  - **#8, corrected:** analyst-side blinding incident after S5: Claude's grep printed the whole sealed key, including the S6–S8 code→condition mappings, before those sessions ran. Participant side: Willa states she did not expand or see the output (statement recorded after unblinding; not independently verifiable; the CLI likely showed the output collapsed, key on line 9 of 10). Analyst side: Claude saw the key; the unblinded results come from frozen code (final.py byte-identical to c980ef2); later sessions got only a note that the exposure happened.
  - **#14, added:** S3 block 1 (VK): the analysed rerun (`03_block_VK_rerun`) also exceeded 20% (5 of 24 excluded, as did the first attempt). Spec §5.5 ("rerun once at the end of the session, and the first attempt is kept in the log") is silent on a rerun that fails again. The frozen code (`analysis/report.py`: "A block rerun under §5.5 replaces its first attempt") uses the rerun, with its 5 excluded trials left out (19 analysed).
  - **#15, added:** the report's "opposite order: True" flag on GRU − Kalman (H11b) is not established by the intervals. Closed loop: neither interval excludes 0 (−0.065; bootstrap [−0.290, 0.181], t [−0.572, 0.443]). Offline: only the bootstrap excludes 0 (0.126; bootstrap [0.055, 0.229], t [−0.077, 0.328]). With three decoders, Spearman 0.50 is one adjacent pair swapped.
- **No sensitivity analysis** is run for any of these (Willa). No analysis, result or figure is changed by this entry.

## 2026-12-07 12:45 -0500 — Sealed key and decoder-identity sidecars committed (Willa, publication prep); day 508's encoding-term choice recorded
- **Published after unblinding.** The unblinding entry above is dated 2026-12-07 02:03:27 −0500; the unblinded results were committed in f85f489 and a0bc4ce. `schedule/key-sealed.json` and the 12 `decoder-identity-sealed.json` sidecars are committed in this commit, exactly as on disk, and both patterns are removed from `.gitignore`. Neither file's content is changed or reprinted here.
- **Key:** sha256(`schedule/key-sealed.json`) = ad1692352ddbeccb41d83bf2f4cd70e4dbb9aed82989ea911c7fab1072bbec6a, equal to `key_sha256` in `schedule/schedule.json` (committed in b2766c6, the freeze-applied commit).
- **Sidecars (12; checked one by one, sha256 of the file against `decoder_identity_sha256` in the same directory's session.json):**
  - Match (11): C2 1bc40c2c7a12b502, C3 db477c5f159096e6, S1 2f812b3feabcde65, S2 e3dc390abb065ff7, S3 503141941bde7341, S4 4607edb9c7a7abfb, S5 3b638806a8d6e884, S6 275a7913a3a2f052, S7 cf72a8faa3a59e11, S8 612bcf7d0541bab7, `_aborted/C2-a0` dcae4adf918d7e11.
  - **Not verifiable (1): `_aborted/S2-a0`** (8275341b3ebd4877). The attempt was aborted in block 2, before session.json was written, so no hash of its sidecar was recorded. Its abort.json lists the file by name only, and no committed file or commit holds its hash. The file's modification time (2026-12-02 15:39:43) equals abort.json's `logged_at`, and the attempt's records were committed at 753a115 (15:42:14). It is committed as found.
  - C1 has no sidecar (no file on disk).
- **Known consequence (not changed; for Willa):** `tests/test_identity_sidecar.py::test_sidecar_is_gitignored` and `tests/test_amendments_a2_a3.py::test_sealed_sidecar_in_an_aborted_attempt_is_gitignored` assert the pre-unblinding ignore rule and fail from this commit on.
- **Day 508's encoding terms (note; the 2026-11-11 "J-19 re-check" entry records only day 0's choice):** the 2026-11-11 J-19 option (c) entry set the procedure: optional acceleration and position terms, each clipped at monkey M's day-0 99th percentile, selected on validation Poisson likelihood jointly with τ and L. The re-check entry gives day 0's result (model 53130e1: position only, L = 20, τ = 6, k = 10). Day 508's model was built by the same procedure at **3e2a0a5** (2026-11-11 23:27:10 −0500, fingerprint 4afd22c5f9e9a87d). Validation selected **both the acceleration and position terms**, L = 20, τ = 4 bins (80 ms), k = 4, ρ = 0.958.
  - Source: the model's own metadata (`models/encoding/day508.npz`, `meta.selection_ll`, 98 candidates). Best per term set: acc+pos τ4 L20 −58505.80; pos τ4 L10 −58988.69; acc τ4 L10 −59182.31; vel τ4 L10 −59210.39. L = 15 and 20 were tried only for acc+pos at τ = 4, under the grid-edge rule (`sim/encoding.py` `LAG_EXT`).
  - The gate file `checks/encoding_known_answer_day508.json` (git_head 3e2a0a5, clean tree) records the same terms ["acc", "pos"], n_lags 20, tau 4, k 4, with all_pass False (G1 and G5 fail, as logged above).
  - Recorded now, after unblinding. No model, gate or result changes.

## 2026-12-07 13:00 -0500 — Publication prep: S2-a0 sidecar, gitignore tests, MOTOR_DECODING_ROOT, LICENSE, README (Willa)
- **S2-a0 sidecar (Willa's decision):** committed (it is in 23b80ea) and recorded as follows: no recorded hash anywhere; can't be verified.
- **The two gitignore tests now expect committed sidecars** (Willa; dated note in each test): `tests/test_identity_sidecar.py::test_sidecar_is_committed_after_unblinding` (was `test_sidecar_is_gitignored`) and `tests/test_amendments_a2_a3.py::test_sealed_sidecar_in_an_aborted_attempt_is_committed_after_unblinding` (was `..._is_gitignored`). Each checks that the path is tracked and not ignored.
- **`sim/config.py` (7a487b1):** `MD_ROOT` is `$MOTOR_DECODING_ROOT`, else `../motor-decoding` next to this repo. Before, it was `Path.home()/motor-decoding`, the same path on Willa's machine. No analysis file changes, and no tracked file holds a hard-coded home path.
- **Found, not changed:** `tests/test_final_analysis.py::test_results_dir_needs_clean_tree` has failed since the unblinded results were committed (f85f489): it asserts that `results/` does not exist. Stale, like `test_a2_on_the_real_c2_fails` (2026-12-07 entry). Left for Willa.
- **Reproduction check:** at 7a487b1, `analysis.final --unblind --out <scratch>` reproduced `results/analysis.json` in every field except `provenance.git_head` and `provenance.run_at`.
- MIT LICENSE added. The README now points to the v21 claims, `docs/deviations-j.md` and the reproduction steps.

## 2026-12-07 13:20 -0500 — Test maintenance: the two stale tests updated (Willa); README points to claims v22
- **Test maintenance only. No analysis, rule, criterion or result changes.** Each test has a dated note.
  - `tests/test_amendments_a2_a3.py::test_a2_on_the_real_c2_fails` now checks `sessions/_aborted/C2-a0`, the attempt aborted under A2 (13 of 60 excluded). It used to take `sessions/C2` first, which since 2026-11-18 is the completed attempt 1 (passes A2).
  - `tests/test_final_analysis.py::test_results_dir_needs_clean_tree` now checks that a run refused for a dirty tree leaves `results/` byte-identical. It used to assert that `results/` did not exist, which has been false since f85f489 committed the results.
- README: results point to claims v22 (motor-decoding b0d2bd7, `docs/specs/phase1-claims-wording-v22.md`, sha256 cbf4128e6296…), which adds J limitation (8): H11a confounds recording day with encoding-model structure. `docs/deviations-j.md` is kept.

## 2026-12-09 06:31 -0500 — Experiment J-S registered as a DRAFT spec (offline decomposition of H11a's day/structure confound); not frozen
- **Draft only (Willa):** `docs/specs/experiment-js-v1.md` (sha256 fb59e9507c68 at this commit) is a draft, not frozen. **No encoding model has been fit and no J-S outcome computed.** Before the spec was written, only code, model metadata (terms, τ, L, k, fingerprints) and the S1–S8 calibration blocks' metadata (day, encoder seed, trial count) were read; no spikes were regenerated and no decoder was run.
- **Design:** 2 × 2, recording day {0, 508} × encoding structure {S0 = pos, τ 6, L 20, k 10; S508 = acc+pos, τ 4, L 20, k 4}. Two cells exist (53130e1, 3e2a0a5). The two new cells are fit with `EncodingModel.fit` unchanged, with one-element grids (structure fixed, not selected) and stored outside the manifest.
- **Pre-registered known answers before any new fit:** K2, replay identity of the 8 logged blocks (bit for bit); K1, the fixed-structure call reproduces both existing fingerprints. A failure stops the run. Convergence criteria are defined because `fit_poisson` stops silently at 50 iterations. A non-converged cell is reported as not fit, with no retry without a v2.
- **Estimation only, no verdict;** J-S does not re-decide or re-estimate H11a. Offline R² and an offline log-error (defined in the draft; open question 1) for H11a's fixed velocity Kalman (`sessions/fixed_decoder.pkl`) and an adaptive Kalman refit per cell. Recording and structure effects, interaction, and the structure share (average of both orderings; reported only if the total change is resolved). Run-of-4 trial bootstrap within 7 scored blocks (S2–S8), paired across cells. JS_SEED 20261209, R = 20 repeats with a stated Monte-Carlo check.
- **Open for Willa before the freeze:** the log-error definition, a rule-13 line, the fixed decoder's source, and the adaptive fit fraction.

## 2026-12-09 06:33 -0500 — Experiment J-S spec v1 FROZEN (Willa)
- **Frozen:** `docs/specs/experiment-js-v1.md`, sha256 b7b9a8934158569f5b86e8b00e540199cc78ee919b48fbc9436d78f903be48c9, with Willa's OK. The draft was fb59e9507c68 (0b34833).
- **Changes from the draft (Willa's decisions):** (1) offline R² is primary and offline log-error, as drafted, secondary; (2) no without-duplicates line, and the limits say J's claims have none either; (3) the fixed decoder is J's stored `sessions/fixed_decoder.pkl`; (4) the adaptive decoder is fit on 75% of each block; (5) an added limit: the frozen J spec's §11.7 "τ = 80 ms" predates the refit, and day 0 uses τ 6.
- **State at the freeze:** no J-S encoding model fit, no spikes regenerated, no decoder run, no J-S outcome computed.
- **Next (run order in the spec):** commit the scripts; K2 (replay identity), then K1 (fixed-structure reproduction), stopping if either fails; then the two new fits, the convergence check, the descriptive gates and the estimands.

## 2026-12-09 13:05 -0500 — Experiment J-S spec v2 FROZEN (Willa), after the K1 diagnosis
- **Frozen:** `docs/specs/experiment-js-v2.md`, sha256 56cb8d3bd0288492f2d052623a9b366918b48a8bc6e6afffd56c172eadc8ac1f, with Willa's OK. v2 is v1 (b7b9a8934158, 8bde189) with only Willa's four changes.
- **Why:** under v1, K2 passed (1bcf080) and K1 failed, 0 of 2 exact fingerprints (abd1ed7). The descriptive diagnosis (`checks/js_k1_diagnose.json`, 0a54a1d) found classification (b), bit-level noise only: largest relative difference 3.2e-14 (day 508 W); no G1–G5 number changed at 3 decimals; pass/fail unchanged; repeated refits bit-identical, single-threaded and default alike. Willa accepted (b).
- **Changes:** (1) K1 = each refit of an existing cell within relative 1e-10 per parameter (max |Δ| / max |stored|) of the stored model, every G1–G5 number unchanged at 3 decimals, pass/fail unchanged, and the two repeated refits bit-identical; (2) the existing cells use J's stored models (53130e1, 3e2a0a5), not refits; (3) each new cell is fit twice and the two fits must be bit-identical, or stop; (4) the tolerance was set after the K1 diagnosis and before any new cell was fit or any J-S outcome computed; K1 checks the method, not outcomes.
- **State at the freeze:** no new J-S cell fit, no spikes regenerated for J-S scoring, no decoder run, no J-S outcome computed.
- **Next (spec run order):** commit the v2 scripts; K2, then K1 (v2), stopping if either fails; then the new fits (twice each), convergence, descriptive gates, estimands.
