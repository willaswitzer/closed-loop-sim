# Experiment J — frozen spec v1 (2026-11-13)

**The neural activity in this experiment is simulated** (an encoding model of monkey M's recordings, DANDI 000688, driven by my tracked hand). **I (Willa) am the only participant;** testing anyone else needs ethics approval.

Frozen with Willa's OK (decision log, 2026-11-13 00:00). **The commit that adds this file is the freeze commit**; `sim/config.py` `FREEZE_COMMIT` names it, and sessions refuse to run on any HEAD that does not descend from it. Code state frozen: the tree at that commit (base `6c52c5cf24` plus this file). The decision log (`docs/decision-log.md`) up to and including the freeze commit is part of this spec by reference. Changes after the freeze are dated amendments, reported with the results (design §6). **Precedence:** where design-v0 below differs from this header or from a later decision-log entry (for example §7's interval paragraph, superseded by the session-resampled block bootstrap and the t intervals), the header and the decision log govern.

## Frozen values

- Trials per block (`config.TRIALS_PER_BLOCK`): {"practice": 16, "calibration": 60, "h11a_block": 24, "h11b_block": 32}.
- Sessions: C1, C2, C3 (H11b; day 0; ABCCBA, each decoder first once), then the one-time practice (after C3, right before S1), then S1–S8 (H11a; S1 day 0; S2–S7 three day 0 + three day 508, random order; S8 day 0). 11 sessions; at most 2 per calendar day, ≥ 2 h apart. Sessions always complete all scheduled trials (30 min is a planning target).
- Modes (`checks/power_decisions.json`): H11a **estimation** (24 per block; no late-day model qualified (sim/endpoint.py, ed1ee22); estimation only on day 508, decided 2026-11-12 by Willa before any human session; not decided by power); H11b **estimation** (power < 0.80 at every feasible count, best 0.478; run at 32 per block, Willa).
- Intervals: block bootstrap, runs of 4, 10,000 resamples, sessions resampled; sensitivity runs (2, 8); plus small-sample t intervals on session-level estimates (H11a df 5, H11b df 2); H11b's bootstrap is conditional on C1–C3. δ = 0.05164 log T per log10 day (15% from day 0 to 508).
- Task (`config.TASK`): {"n_targets": 8, "target_distance_cm": null, "target_radius_cm": 1.5, "center_radius_cm": 1.5, "center_hold_s": 0.3, "intertrial_delay_s": 0.5, "target_hold_s": 0.5, "timeout_s": 10.0, "workspace_half_cm": 14.0}.
- Tracking (`config.TRACKING`): {"landmark": 5, "gain_cm_per_unit": 50.0, "one_euro_min_cutoff": 1.0, "one_euro_beta": 0.05, "loss_timeout_s": 0.2, "fist_ratio": 1.284}.
- Decoders (`sim/decoders.HYPER`): {"Wiener": {"n_lags": 10, "alpha": 1000.0}, "Kalman": {"lag": 0, "q_scale": 0.3, "r_shrink": 0.0, "state": "vel"}, "GRU": {"hidden": 128, "seed": 1}}; online normalization causal per channel, τ 60 s, every decoder and condition.
- Latency gate criterion: per decoder, compute p99.9 ≤ 20 ms and 0 missed ticks (> 20 ms late) over 30,000 real-time ticks on a quiet machine. Sessions flag blocks with > 5 missed ticks (sensitivity line without them).
- Encoding models: `models/encoding/manifest.json` (day 0, 463, 508); the closed-loop encoder guard (speed clip; per-channel ceiling 1.5 × monkey max, `models/encoding/rate_ceiling.json`).

## Analysis files (sha256 at the freeze)

- `analysis/final.py` `319f51964d0c306e75370887827eabb1ca5e2e228c766860025fbd6883caf5f7`
- `analysis/report.py` `7e002a6212a3844c2879ec7377c0af33fd4d34c54616a3c87a97eef72193701d`
- `analysis/rules.py` `7d844290ed49fbf411e69818e3147b4b6373fd8cdfa77408f5bdc8a30c24e6c0`
- `analysis/outcomes.py` `3b98235766804306a2a44b329939a2af5d928a0a06b5f75783ab79a15bcaa33d`
- `sim/schedule.py` `f102778f8798fb23f59315a656f45d0e01c827ced8cf41d863a0045bf37875ee`
- `sim/logio.py` `6dc320a386dd731c3fbb9f821d00873b2b1226a0da6e873b7916b3a8a463c8eb`

## Latency-gate history (Willa: all four runs listed)

| run | commit | conditions | result |
|---|---|---|---|
| 1 | 5228c37 | Mac in use | **FAIL**: rare 50–70 ms stalls (Wiener 8, Kalman 6 missed ticks); cause unproven |
| 2 | 6044deb | idle Mac, per-tick instrumentation | PASS (0 missed ticks; GC ruled out) |
| 3 | 02f23b6 (code b2da3f8) | quiet machine; **disclosed deviation**: the Claude desktop app auto-updated during the run and relaunched itself frontmost (22:47:19), coinciding with the stall | **FAIL**: GRU 11 missed ticks in one ~5 s burst, all tick stages, no GC; Wiener and Kalman pass |
| 4 | 6bdea9a (code 271fbdc) | final code; pre-registered environment fixes (175ae62): App Nap activity, caffeinate -dimsu, Claude app quit, Focus on, 1 s external sampler | **PASS**: 0 missed ticks for all three; compute p99.9 0.29 / 0.29 / 0.45 ms (Wiener / Kalman / GRU); Terminal frontmost throughout |

Gate criterion unchanged across all four runs. Every session declares the same environment (App Nap activity, caffeinate) and warns if the Claude desktop app is running.

## Known limits (design §10)

- G1 (condition-averaged PSTHs) and G4 (shared-noise structure) fail on day 0; G3 passes only under the revised tolerance; day 508 misses G5 (0.78 < 0.80), so H11a is estimation only.
- Velocity/speed-driven activity: no hold or planning structure (favours velocity decoders). One participant, imperfectly blinded. Intervals generalize to no one but me.
- The remaining known limits are listed in design §10 below.

---

# Frozen design (design-v0.md, verbatim at the freeze)

# Experiment J: closed-loop BCI simulator run on myself — design v0 (DRAFT, not frozen)

- **Status:** step 1 of 5 (scope and design). Nothing is built. No data loaded. Choices for Willa are marked **CHOICE J-n**, each with a recommended default (★).
- **Willa's decisions (2026-11-11):** defaults (★) for J-0 to J-19, with three changes, applied below and marked *(Willa 11-11)*:
  1. "Days" in H11 are simulated recording days (the encoding models' sessions), not calendar days. H11 goes into this repo's README, dated, with this definition and the H11a/H11b split, before any real session.
  2. Up to two sessions per calendar day, ≥ 2 h apart (§5.4). Target: all 11 sessions done by 2026-11-21 (11 since C3 was added, §11.26).
  3. J-3 limit: velocity- and speed-driven synthetic activity lacks hold and planning structure, so the simulator favours velocity-based decoders relative to real data (§10).
  - J-0 agreed: no session after day 0 is read until E's monkey-M verdicts are committed. Vendored copies with recorded hashes and a read-only loader with a bit-identity test: agreed.
- **What this is:** a simulated BCI. A webcam tracks my hand. An encoding model fit to monkey M's recordings (DANDI 000688 `0.250122.1735`) turns my hand velocity into **synthetic** neural activity every 20 ms. A decoder reads that activity and moves a cursor. I steer through the decoder and correct its errors. **The neural activity is simulated.** Every write-up says so in its first paragraph.
- **Participant:** I (Willa) am the only participant. Testing anyone else needs ethics approval through a lab or course. This is stated in the frozen spec and README.
- **Relation to motor-decoding:** this repo only **reads** `~/motor-decoding/data/sub-M/*.nwb` and that repo's frozen specs. It never writes there. That rules out importing `data.py` (`get_session` writes `data/cache/`) and importing `decoders/` in place (Python writes `__pycache__`). See §9.

---

## 0. Blocking issue: Experiment E is frozen but has not run

Design requirement 1 says day d uses an encoding model fit to monkey M's session on day d. Fitting per-channel tuning on days 14–508 is a cross-day neural analysis. The encoding fits' held-out quality and the tuning changes across days would show the H4/H5 effect sizes before E's cross-day run. E's day-0 prep was blinded on purpose (guarded loaders, "only day 0 is read").

**CHOICE J-0: when may J read sessions after day 0?**
- ★ **(a)** Only after E's monkey-M verdicts are reported and committed. Until then everything is built and tested on day 0 plus *synthetic* drift, which is used only in tests and never in a real session. E runs before phase 4 (January) in the plan anyway, so this costs nothing on the timeline.
- (b) Now, through a guarded loader that fits and saves day-d models but never prints or saves fit quality until E reports. This is weaker: the models exist and could be inspected.

The rest of this doc assumes (a).

---

## 1. Hypothesis (H11, quoted exactly from `docs/plan.md`)

> "In a closed-loop simulator run on myself, an adaptive decoder keeps target-acquisition time stable across days while a fixed decoder's time rises, and offline R² ranks the decoders differently from closed-loop performance."

It has two parts, each tested separately (§7):
- **H11a (drift):** fixed decoder's acquisition time rises across recording days; adaptive stays stable.
- **"Days"** *(Willa 11-11)*: simulated recording days, i.e. the days elapsed since 2014-02-03 of the monkey M session each encoding model is fit to. Not calendar days of my sessions.
- **H11b (offline vs closed-loop):** the offline-R² ranking of Wiener, Kalman and GRU differs from their closed-loop ranking.

**CHOICE J-1: overall verdict.** ★ H11 is reported as two verdicts (H11a, H11b), with no combined verdict. Alternative: H11 is supported only if both parts are.

---

## 2. System

```
webcam (≈30 fps) ─► MediaPipe hand landmarks ─► hand position (thread A)
                                                   │ latest sample
50 Hz tick (thread B, 20 ms):                      ▼
  hand velocity v(t) ─► encoding model, day d ─► rates λ(t) ─► spike counts n(t)
  n(t) ─► causal smoothing ─► decoder ─► v̂(t) ─► cursor += v̂·Δt ─► task logic
display (vsync, ≈60 Hz): draws latest cursor and targets
logger: every tick, every frame, every trial event
```

### 2.1 Hand tracking
- MediaPipe Hand Landmarker (Tasks API), one hand. Tracked point: ★ the index-finger MCP joint (landmark 5), which is steadier than the fingertip and lighter on the wrist. *(CHOICE J-2: tracked point; the alternative is the wrist.)*
- Position in image coordinates, mapped to workspace cm with a fixed gain (§2.3). One-euro filter on position. Its parameters are set at the pilot and then frozen.
- Camera frames (~33 ms) arrive slower than ticks (20 ms). At each tick, v(t) is computed from the latest two filtered samples (zero-order hold between frames). The camera-to-tick delay is logged per tick.
- **Tracking loss:** no landmark for > 200 ms. v is set to 0 (the encoding model then emits baseline activity), and the trial is flagged.

### 2.2 Encoding model (per recording day d)
- **Channels:** electrode-pooled sorted units on the 75 channels that day 0's training block selects (≥ 0.5 Hz), matching Experiment E's inputs exactly. Electrodes are matched across days by label. A day-0 channel silent on day d emits zeros, as in E. This keeps E's cross-day structure (rate shifts, retuning, lost channels) with nothing invented.
- **Fit:** on day d's training block (Experiment A split, 70/15/15 in time order, rewarded trials). Validation is used for selection. The test block is used once, for the known-answer test (§8).
- **Model, CHOICE J-3:**
  - ★ **(b) Poisson GLM + shared latent noise.** Per channel, log λ_c(t) = b_c + w_cᵀ·φ(v(t+τ)) + l_cᵀ·z(t). φ holds vx, vy and speed, each over lags 0..L (L chosen on validation, ≤ 10 bins). z(t) is a k-dimensional AR(1) latent (k ≤ 5) fit to the GLM residuals by factor analysis, which keeps the noise correlations that matter to decoders.
  - (a) Independent Poisson GLM only. Simpler, but it understates correlated noise, which flatters linear decoders.
  - (c) A recurrent encoding network. Better fit, but it is a research project of its own and harder to verify.
- **Lead τ, CHOICE J-4:** M1 activity leads movement by ~100 ms, and a causal simulator cannot see my future hand.
  - ★ Fit with the best lead τ (grid 0–200 ms, on validation), then apply it at zero delay: spikes at tick t come from my velocity at t. My hand stands in for intent, so collapsing the brain-to-hand lead to zero is the standard choice in online prosthesis simulators (Cunningham et al. 2011). τ is reported.
  - Alternative: fit at τ = 0. This needs no assumption, but the tuning fits worse.
- **Spikes:** Poisson draws from λ_c(t)·Δt with a seeded RNG. Seeds are logged per session and block so every session can be replayed exactly.

### 2.3 Kinematic matching (my hand → monkey M's workspace)
- **Gain:** set once at the pilot so that my comfortable reach maps to monkey M's center-out target distance (read from day 0's trials table). It is then frozen.
- **Speed clip:** the speed fed to the encoding model is clipped at the 99th percentile of monkey M's day-0 cursor speed, so the GLM is never extrapolated far. The cursor itself is driven by the decoder, not clipped.
- Clip events are logged. **Limit, stated in advance:** my arm moving in the air is not a monkey's arm on a manipulandum. The encoding model maps cursor velocity to rates, and the NWB files record cursor velocity, not hand velocity (motor-decoding README amendment 2026-11-09).

### 2.4 Decoders
All decoders read the causally smoothed pooled channels (half-Gaussian, SD 2.5 bins, as in E). They output velocity, which is integrated to cursor position, clamped to the workspace.
- **Wiener** (ridge on lags), **steady-state Kalman** (PVA state), **GRU**. These are Experiment A's types, vendored (§9). Hyperparameters, CHOICE J-5:
  - ★ selected before the freeze on dry-run calibration data (simulated user, day-0 encoding only; §8.3), with frozen rules 9–10 (selection seed ≠ reported seed; grid-edge rule). Then frozen.
  - Alternative: E's day-0 settings unchanged (Wiener 40 lags / α 1e5; GRU 512). Those were tuned on ~9× more data than a 3-minute calibration block gives, and a GRU-512 will overfit.
- **Transformer:** ★ left out of the loop (requirement 2 names Wiener, Kalman and GRU; it would also add a block per session). *(CHOICE J-6.)*

**Fixed vs adaptive (for H11a):**
- **H11a decoder, CHOICE J-7:** ★ velocity Kalman. It is the standard clinical closed-loop decoder (ReFIT lineage), refits in under a second, and is the type whose offline last place the motor-decoding README flags as possibly differing in closed loop. Alternative: Wiener.
- **Fixed:** calibrated once, on session 1's calibration block (recording day 0). Used unchanged in every later session.
- **Adaptive, CHOICE J-8:**
  - ★ **(a) Per-session recalibration from a short observation block.** Each session starts with a calibration block on day d's encoding model, where the cursor follows my real hand. The decoder is refit from scratch on that block only. Labels are my hand velocity, which equals the displayed cursor velocity, the label a real observation block uses.
  - (b) ReFIT-style online adaptation: during closed-loop trials, decoded velocity is rotated toward the target as the intended-velocity label, and the decoder is refit every N trials. It is closer to modern BCIs but has more knobs, and its performance depends on them.
  - (c) E's H5 method: CCA alignment of day d's latents onto day 0's, with a fixed day-0 decoder. This ties J to E nicely, but needs condition averages from my own day-0 calibration.
  - Under (a), session 1's adaptive and fixed decoders are fit on the same block, so they are the same decoder. That session is a built-in check: any difference between conditions there is order or noise.
- The calibration block runs in **every** session, whatever the condition order, so time on task is equal.

---

## 3. Task

**CHOICE J-9: task.**
- ★ **Center-out, 8 targets.** It has the monkey's geometry (the encoding model is fit on center-out kinematics, so this is where it is valid).
- Alternative: a grid task, which gives a cleaner bits/s but takes the encoding model outside its fitted kinematics.

**Trial timeline (★ defaults, CHOICE J-10 covers the numbers):**
- **Start:** hold the cursor in the center target for 300 ms.
- **Reach:** an outer target appears, at a pseudo-random order balanced within each block of 8.
- **Acquire:** hold inside it for 500 ms. Leaving it before the hold ends restarts the hold clock, and the trial continues.
- **Timeout:** 10 s from target onset is a failure.
- **Return:** a return-to-center trial follows each outer trial, through the same decoder. It is logged and **not analyzed**.
- **Sizes:** the target radius is set at the pilot so that hand control succeeds about 100% of the time at about 1 s. It is then frozen. The cursor is not reset between trials (as in a real BCI).

---

## 4. Outcomes (per outward trial, then per block)

| Outcome | Definition |
|---|---|
| **Acquisition time** T | Target onset → the entry that begins the successful hold (hold excluded). A failed trial is assigned the 10 s timeout. |
| **Success rate** | Fraction of outward trials acquired before timeout. |
| **Path efficiency** | Straight-line distance from cursor position at target onset to the target edge, ÷ path length up to acquisition. Successful trials only. |
| **Bits per second** | Fitts throughput, per block: Σ over successful trials of ID ÷ total block time (failures' time included). ID = log2(1 + D/W): D is the distance, W the target diameter. |
| Also logged | Time to first entry, number of entries (dial-in), overshoot, decoded vs hand velocity correlation (online R²), tracking-loss bins, speed-clip bins, tick latency. |

**CHOICE J-11: block summary of T.**
- ★ Mean of log T over all outward trials, with failures at the timeout. Log tames the right skew, and censoring at the timeout penalizes failures instead of hiding them.
- Alternative: median T over all trials.

Success rate, path efficiency and bits/s are secondary and reported with every verdict.

**Logged per trial (JSON lines + per-tick binary arrays):** session id, git HEAD, recording day, condition code, decoder fingerprint, encoding-model fingerprint, RNG seeds, target, all event times, the full per-tick trace (hand position and velocity, rates, spikes, decoded velocity, cursor), the per-frame camera timestamps and the latency breakdown.

---

## 5. Sessions

### 5.1 Recording days used

**CHOICE J-12: recording days.**
- ★ **Day 0, plus 14, 32, 144, 303, 463, 508.** These span E's early (14, 32), middle (144, 303) and late (463, 508) groups, two sessions each.
- Alternative: day 0 + 15, 144, 508 (fewer days; no group replication).

### 5.2 Session order: decoupling drift from my learning

If simulator sessions run in recording-day order, my own practice gains (times fall) run against drift (times rise), and the two are confounded.

**CHOICE J-13:**
- ★ **Session 1 = day 0 (calibrates the fixed decoder). Sessions 2–7 = the six later days in a random order** drawn with a committed seed before session 1. **Session 8 = day 0 again**: a learning check, where fixed vs adaptive should not differ and any change from session 1 is practice.
- Alternative: chronological order (simpler, confounded).

### 5.3 Before the H11a sessions: the decoder-comparison sessions (H11b)

- **C1, C2 and C3**, three sessions on day-0 encoding, run **before** session 1 (and before the pre-S1 practice).
  - They test H11b. They also saturate task learning before H11a starts, so H11a's sessions sit on a flatter learning curve.
  - In each: one calibration block, then Wiener, Kalman and GRU are all fit on it.
- **Block order:** ABCCBA, with a Latin-square assignment of the letters across C1–C3: each decoder is first in exactly one C session.
- **Offline R²:** each decoder is trained on the first 75% of the calibration block (time order), and its R² on the last 25% is the offline R². **The deployed decoder is that same model**, so the offline score is of the exact model in the loop.
  - Secondary, reported: the motor-decoding repo's E-prep day-0 R² for the same types (real monkey data; Wiener 0.540, Kalman 0.406, GRU 0.754).

**CHOICE J-14:** ★ C1–C3 before session 1, as above. Alternatives: after session 8, or interleaved.

### 5.4 Session structure and length (H11a sessions)

| Block | Content | Time (est.) |
|---|---|---|
| Setup | camera, lighting, posture check (scripted), tracking self-test | 2 min |
| Practice | 16 outward trials, hand control (cursor = hand), not analyzed | 1.5 min |
| Calibration | 3 min observation block on day d's encoding model, cursor = hand (~60 outward + return trials) | 3 min |
| Fit | adaptive decoder refit (Kalman < 1 s; the GRU in C1–C3 ≈ 1–3 min) | < 1 min |
| Test | ABBA or BAAB, 4 blocks × 24 outward trials (48 per condition), 1 min rest between blocks | 8–14 min |
| **Total** | | **≈ 16–22 min** (C1–C3 ≈ 23–25 min: 6 blocks × 32 trials, plus GRU fit; estimate from P2, decision log a05c028) |

- **Counterbalancing:** ABBA / BAAB alternate across sessions 1–8, in an order fixed by the committed seed.
- **Blinding (CHOICE J-15):** ★ conditions are shown to me only as random codes. The code→condition key is written at schedule time. Its sha256 is committed, and the file itself is sealed (gitignored) until all sessions are done. It is imperfect, since a drifting fixed decoder may feel different, but it stops me from trying harder in one condition. Alternative: unblinded.
- **Calendar** *(Willa 11-11)*: at most two sessions per calendar day, at least 2 h apart (end of one to start of the next); the runner enforces the gap from the session logs and records the calendar date and time of every session. The drift comes from recording days, and J-13's randomized order handles practice. Target: all 11 sessions (C1–C3, 1–8) finished by 2026-11-21. Missing the target delays the sessions; it does not shorten them.
- **Trials per condition (CHOICE J-16):** ★ 48 outward per condition per session.
  - Sizing rationale, to be confirmed by dry-run before the freeze: if log-T has an SD of about 0.4 within a cell, the SE per cell is about 0.06, which resolves about a 15% change in T.
  - The dry-run power check uses the simulated user on day-0 encoding with synthetic drift only, never the real later days (J-0).

### 5.5 Exclusions (fixed in advance)
- **Trial:** a trial with tracking loss over > 10% of its ticks is flagged and excluded.
- **Block:** a block with > 20% of its trials excluded is rerun once at the end of the session, and the first attempt is kept in the log.
- **Session:** a session aborted for any reason (fatigue, interruption, latency gate failure) is logged and redone on a later day with the same recording day and a new seed. Aborted sessions are listed in the report.

---

## 6. Rigor and process
- **Spec freeze:** hypothesis, design, outcomes, exclusions and decision rules are frozen in `docs/specs/experiment-j-v1.md` before session C1, with Willa's OK. Changes after the freeze are dated amendments.
- **Commit before every session:** the session runner refuses to start on a dirty tree, or if HEAD is not a descendant of the freeze commit. It writes HEAD, the spec's sha256 and all fingerprints into the session log. Session outputs are committed after the session.
- **Pilot (step 3):** 2–3 short sessions on day-0 encoding only.
  - The runner's `--pilot` mode computes no outcomes and writes logs to `pilot/`, which the analysis code refuses to read.
  - It checks usability only: frame rate, latency, tracking dropouts, gain, target size, comfort and session length.
  - The pilot fixes J-10's numbers and the tracking-filter and gain parameters, which are then frozen.
- **Decision log** (`docs/decision-log.md`, append only) and a lab notebook, as in motor-decoding.

---

## 7. Decision rules (drafts to freeze)

**Intervals:** bootstrap, 10,000 resamples. Outward trials are resampled within each session × condition cell. Sessions are treated as fixed (there are too few to resample). The CI is 2.5–97.5 percentiles. This interval covers trial noise only, not day-to-day variation in me, and that limit is stated with every result.

**H11a (sessions 1–7; session 8 reported):**
- For each condition, regress the block summary (mean log T per session) on log10(1 + recording day).
  - **Fixed rises:** slope_fixed > 0, with the CI excluding 0.
  - **Adaptive stable:** *(superseded by §11.19: one-sided, the 90% CI's upper bound < +δ)* slope_adaptive's 90% CI lies within ±δ, where δ is the slope that would give a 15% rise in T from day 0 to day 508. *(CHOICE J-17: δ; ★ 15%.)*
  - **Interaction (also required):** slope_fixed − slope_adaptive > 0, with the CI excluding 0.
- **Verdicts:**
  - **Supported:** all three hold.
  - **Not supported:** slope_fixed's CI upper bound < δ, or slope_adaptive's CI lower bound > δ.
  - **Inconclusive:** anything else.
  - **Gate:** if session 8 differs from session 1 by > δ-equivalent in both conditions, learning is large; this is reported with the verdict and does not change it.

**H11b (C1–C3 pooled):**
- Offline rank: by offline R² (mean of C1–C3). Closed-loop rank: by mean log T.
- **Supported:** at least one pair of decoders is in opposite order on the two measures, with both of that pair's differences resolved (95% CI excluding 0).
- **Not supported:** all three pairs are in the same order, with every closed-loop difference resolved.
- **Inconclusive:** anything else.
- **Reported:** Spearman correlation of the two ranks, and bits/s and path efficiency per decoder.

**Rule 13 (motor-decoding):** encoding models are rebuilt with one unit per duplicate pair dropped before pooling (from E's duplicate checks). Re-running sessions on them would double my time, so ★ the without-duplicates line is an **offline** check (§8.4), not a re-run of the closed loop. *(CHOICE J-18.)*

---

## 8. Tests (all in dry-run mode, no webcam)

**Dry-run drivers:**
- **(i) Recorded traces:** monkey M's day-0 cursor velocities, played as "my hand".
- **(ii) Simulated user:** a noisy feedback controller with a 120 ms visual delay that steers the *decoded* cursor to targets, so the whole loop, task and logging run end to end.

### 8.1 Known-answer tests (gates; must pass before the freeze)
1. **Loader:** my read-only NWB loader reproduces motor-decoding's cached day-0 arrays (`data/cache/…20140203…bin_end.npz`, read-only) bit for bit: spikes, velocity, trial ids. It also reproduces E's 75-channel set.
2. **Encoding model reproduces held-out rates (day 0 now; day d after E reports):** on the test block, driven by the recorded velocity. Thresholds (CHOICE J-19, ★ as written; set before any fit is run):
   - Condition-averaged predicted vs real PSTH correlation: median over channels ≥ 0.7.
   - Pseudo-R² > 0 on ≥ 80% of channels.
   - Simulated vs real per-channel mean rate within 10%.
   - Residual noise correlation structure: the top-5 FA eigenvalues within a factor of 2.
   - And a **decoder-level check**: a Wiener decoder trained on real day-0 data and tested on synthetic data from the recorded velocity reaches ≥ 0.8× its real test R².
3. **GLM recovery:** fitting to data simulated from known parameters recovers them (relative error < 5% at 20 min of data).
4. **Perfect decoder:** with v̂ = v (the decoder replaced by an oracle), the cursor equals my hand trace up to the start offset, to 1e-9 cm, over a 10 min recorded trace.
5. **Latency:** encode + spike draw + smoothing + decode + task update ≤ 20 ms per tick, measured over 30,000 ticks for each decoder.
   - Gate: 99.9th percentile ≤ 20 ms with no missed tick, with the camera thread running.
   - Camera-to-tick delay and display latency are reported separately, not gated (the webcam's 33 ms frame period sets a floor).
6. **Causality:** a perturbation of v at tick t changes nothing earlier, end to end.
7. **Determinism:** the same seeds + the same input trace give identical logs.
8. **Task logic:** scripted cursor paths give known acquisition times, holds, timeouts and path efficiencies.
9. **Synthetic drift (test only):** a rotated or scaled encoding model makes the fixed decoder's dry-run T rise and the adaptive's recover. This checks the pipeline can detect the effect H11a tests. It is never used in a real session.

### 8.2 Guards
- **Write guard:** the runner aborts if any path under `~/motor-decoding` would be opened for writing, and the test suite checks that repo's `git status` before and after.
- **Blind guard (J-0):** the loader refuses sessions after day 0 until `E_REPORTED_COMMIT` is set in config to a motor-decoding commit that contains E's results.
- The pilot-directory guard (§6).

### 8.3 Dry-run selection (before the freeze, day 0 only)
The simulated user sets the decoders' hyperparameters (J-5) and confirms the trial counts (J-16).

### 8.4 Offline rule-13 line
The H11b offline R² and the dry-run H11a are recomputed with deduplicated encoding models.

---

## 9. Build plan (step 2, after these choices)
- **Environment:** a new `.venv` in this repo (Python 3.12, mediapipe, opencv, pygame, pynwb, numpy, torch, scikit-learn), with a lockfile.
- **Vendored code:** `vendor/motor_decoding/` holds copies of `decoders/linear.py`, `decoders/rnn.py`, the smoothing and pooling functions, and a `PROVENANCE.md` with the source commit (225f33a) and the sha256 of each file. A test checks the hashes.
- **Modules:** `sim/tracking.py`, `sim/encoding.py`, `sim/decoders.py`, `sim/task.py`, `sim/loop.py`, `sim/logging.py`, `sim/runner.py` (CLI: `--dry-run {recorded,simulated-user} | --pilot | --session <id>`), `analysis/` (written and tested on dry-run logs before the freeze), and `tests/`.
- **Display:** pygame window, fullscreen on the laptop screen.

## 10. Known limits (for the spec)
- **Simulated activity:** the neural activity is generated from a model of monkey M's recordings, not recorded. Closed-loop results are about decoders under this model's noise and drift, not about real neural adaptation.
- **One participant:** me, unblinded to the design, with imperfect blinding to condition.
- **No hold or planning structure** *(Willa 11-11, J-3)*: the synthetic activity is driven by velocity and speed only. It lacks the delay-period, hold and preparatory structure of real M1/PMd activity (e.g. the target information PMd carries before movement, H6), so the simulator favours velocity-based decoders relative to real data, and decoders that exploit that structure on real data (the GRU's target inference, motor-decoding README) cannot exploit it here.
- **Kinematics:** an arm in the air stands in for a monkey's arm. Encoding was fit on cursor velocity with collapsed lead (J-4).
- **Drift:** drift comes from electrode-pooled sorted units on 6 later days. The encoding model captures tuning and rate drift only as far as the GLM can.
- **My adaptation:** I can learn a fixed decoder's quirks across sessions (as BCI users do). This works against H11a and is part of what is measured.
- **Intervals:** they cover trial noise only, with sessions fixed.

---
- **Encoding-model gates (J-19, one round; Willa 11-11):** the day-0 model (fingerprint e0207512cab1c107) fails two of the five known-answer gates. Both are known limits of the simulator.
  - **G1:** condition-averaged PSTHs match the real test block at a median r of 0.31, against a threshold of 0.38 (0.7 × the noise ceiling of 0.55).
  - **G4:** the simulated shared noise over-represents the 4th residual factor by 2.5× (limit 2×). This matters for H11b: decoders differ in how they use correlated noise across channels, so a distorted noise factor can move their closed-loop ranking relative to real data.
  - **G3 passes only under the revised tolerance** set before the rerun (0.10 + the recording's own within-session drift of 0.13). At 0.144 it would fail the original 10% limit.
  - G2 and G5 pass. G5 failed the first run.
- **J's decoders are tuned on simulated-user data** (J-5): J's velocity Kalman scores R² 0.12 on real monkey M day 0, against 0.41 for E's PVA Kalman on the same data. Its absolute offline numbers say little about real recordings. On real day 508 it is also far more sensitive to rate offsets than E's (R² −1.40 vs +0.04; decision log, 2026-11-12 diagnostic).
- **Latency gate, two runs** *(Willa, 2026-11-12)*: run 1 (5228c37) failed with rare 50–70 ms stalls (Wiener 8, Kalman 6 missed ticks) while the Mac was in use; cause unproven. Run 2 (6044deb, instrumented per tick, idle Mac) passed with 0 missed ticks; GC was ruled out (≤ 0.72 ms per tick). Sessions keep per-tick timing on; blocks with > 5 missed ticks are flagged and the analysis adds a sensitivity line without them.
- **Calibration and decoder blocks use different task rules** *(Willa, 2026-11-12)*: calibration (hand mode) has a center hold and return trials; decoder blocks have a fixed 0.5 s delay. Under the fixed-delay rule, reach bins are harder to decode by about 0.065 in R² for the same decoder (0.542 vs 0.477, day 0). This is unexplained.
- **The position term's inputs differ between calibration and decoder blocks** *(Willa, 2026-11-12)*: calibration (center-hold rule) and decoder blocks (fixed-delay rule) have different position-input distributions: 0.17 feature units over reach bins, 0.29 over all bins (max quantile difference of clip(p)/5; day 0, perfect decoder). The test (tests/test_loop.py::test_perfect_decoder_position_term_matches_hand_mode_same_rule) checks that re-anchoring makes hand and decoder modes equivalent under one rule. It does not check equivalence across rules.
- **The position term saturates in failing trials** *(Willa, 2026-11-12)*: the intended position is re-anchored at every recentre, but within a trial the hand can move farther than the cursor (decoder gain, clutching). In failing trials it leaves the encoding model's fitted range (|p| ≤ 7.84 cm, day 0's 99th percentile), and the position term saturates at the edge of that range. Accepted.
- **Online normalization absorbs a little task signal** *(Willa, 2026-11-12)*: the running mean (choice (i): it carries across a decoder's blocks within a session) also absorbs a little task-related signal during sustained one-directional movement. With balanced targets, ~3 s trials and a 60 s time constant, this should be small.
- **Late-day model (H11a; Willa 2026-11-12):** no late-day model qualified under the pre-registered rule (sim/endpoint.py). Day 508 fails G5: a Wiener decoder trained on day 508's own real training block scores R² 0.325 on day 508's held-out test block fed simulated counts vs 0.415 fed the real recording (ratio 0.78, limit 0.80; corrected 2026-11-12, decision log). So the simulated late-day neurons carry slightly less decodable signal than the real ones. Day 463 fails G2 and G3. H11a is therefore **estimation only** (effect and CIs, no verdict), on day 508, decided before any human session.

## 11. Amendments during the build (2026-11-11; all before any pilot or session)

Recorded in `docs/decision-log.md`. Items marked *(Willa)* are decided; the rest are build decisions for review at the freeze.

1. **J-20 clutch** *(Willa)*. A fist (MediaPipe landmarks: mean fingertip-to-wrist distance over wrist-to-middle-MCP distance below a threshold set at the pilot) engages the clutch. While clutched, the intended velocity fed to the encoding model is zero, the decoder keeps running on rest activity, and in hand-control blocks the cursor holds while the hand moves.
   - Acquisition time includes clutch time.
   - Secondary outcomes: clutch count and clutch time per trial, summarized per condition.
   - Known-answer check (`checks/fist_check.py`): labelled clips of open hand and fist, recorded at the pilot. It reports false-clutch and missed-clutch rates. Acceptance threshold set before the freeze; proposed false-clutch ≤ 1% and missed-clutch ≤ 5%.
2. **Intervals** *(Willa)*. These replace §7's trial bootstrap:
   - Block bootstrap: runs of 4 consecutive outward trials within a block (runs never cross blocks), resampled within each session × condition cell.
   - Comparisons across sessions (H11a's slopes, H11b's two sessions) also resample sessions with replacement.
   - H11b's offline R² resamples runs of 4 held-out calibration trials, with the same indices for every decoder.
   - Run lengths 2 and 8 are reported as a descriptive sensitivity check.
   - The S8 − S1 learning check has no sessions to resample, so it uses the within-session bootstrap only.
3. **Hand velocity** (§2.1). Per-tick difference of the position estimate, linearly extrapolated from the last two frames by at most one frame interval. This replaces the zero-order hold; integrating the velocity reproduces the position exactly.
4. **Tracker in a separate process** (§2, §9). OpenCV and pygame both bundle SDL; the process also keeps inference off the 50 Hz loop.
5. **Return trials** (§3). If the center is not re-acquired within 10 s, the cursor is reset to the center (logged).
6. **Fits** (§2.4, §5.3).
   - H11a: the adaptive Kalman is refit on the whole calibration block.
   - H11b: decoders are fit on the first 75%; the GRU trains on the first 60% and early-stops on 60–75%; offline R² is on the last 25%.
7. **Encoding-model grids** (§2.2). L ∈ {1, 3, 5, 10}, extended once to {15, 20}; k ∈ {0..5}, extended once to {6, 7, 8, 10}. Day 0: L = 20, τ = 80 ms, k = 10, ρ = 0.918.
8. **J-5 criterion.** Offline R² on dry-run calibration blocks (`checks/select_hyper.py`), so that the decoders are tuned as an offline pipeline would tune them, which is what H11b tests.
9. **Bits per second** (§4). Σ Fitts ID over successful trials ÷ Σ (onset → trial end) over all outward trials.
10. **Exclusion** (§5.5). Counted on the outward trial's ticks (onset → end).
11. **H11a precedence** (§7). "Not supported" is checked first, then "supported", else "inconclusive".
12. **Simulated user** (§8). The hand is bounded to ±20 cm per axis and clutches near the bound.
13. **Known-answer 3 (GLM recovery)**, revised after the stated criterion failed (pending Willa): rate recovery < 5% at 20 min, 1/√T shrinkage of the parameter error, and parameters < 5% at 80 min.
14. **Known-answer 2 (J-19)**: 4 of 5 gates fail on day 0. Open decision (decision log).
15. **J-7 / J-5** *(Willa)*: the in-loop Kalman (H11a's fixed and adaptive decoders, and H11b's Kalman) is the velocity Kalman; its J-5 selection searches the velocity state only. J-5 run 1 had selected the PVA state; that is superseded. The PVA Kalman is not in the loop.
16. **Aborted sessions** (§5.5) *(Willa)*. The reason is logged before anything is read. Redo seeds = schedule seeds + attempt index. At most 2 redos per session. Every attempt and its reason is reported (decision log).
17. **Power for "adaptive stable"** *(Willa)*. The contrast is across sessions: the OLS slope over S1–S7 of each session's adaptive mean log T on log10(1 + day). Its power is computed from the pilot's blinded within-block SD plus an assumed session-level SD of 0.05 log units, with 0.10 reported for information. If power is ≥ 80% at a feasible count (multiples of 8, within a 30-min session), the smallest such count is used. Otherwise the stability arm becomes descriptive, decided before the freeze. δ is fixed (decision log, pre-registered).
18. **Pilot** (§6): procedure, stop rules and the 3-session cap in `docs/pilot-protocol.md`.
19. **"Adaptive stable" is one-sided** *(Willa)*. It is non-inferiority: the upper bound of slope_A's 90% CI is below +δ, and any improvement passes. slope_A alone is confounded with practice, because S1 (day 0) always comes first. The learning-adjusted comparison is the interaction (slope_F − slope_A on the same resampled sessions), whose rule is unchanged.
20. **Pre-S1 practice** *(Willa)*. Once, after C2 and before S1: 16-trial hand-control blocks until the median acquisition time changes by < 5% between the last two blocks, capped at 6 blocks. No decoder blocks. S1's preflight refuses until it is done.
21. **Endpoint design** *(Willa; adopted by the registered rule)*. S2–S7 = three sessions on day 0 and three on the late day L (508, or the fallback). The encoding models built after E are day 0 and L only. `sim/schedule.py`, `sim/endpoint.py`.
22. **H11a's verdict** *(Willa)*: fixed rises + interaction. The stability arm and the adaptive-rising clause are descriptive.
23. **Estimation-only modes** *(Willa)*, for H11a (power at 0.5·Δ) and H11b (smallest feasible trial count reaching 80%). Chosen before the freeze by `checks/power_decisions.py`; the analysis refuses to unblind without the decision.
24. **Reset after an outward timeout** *(Willa, 2026-11-12)*. A timed-out outward trial resets the cursor to the center at once (untimed), in all conditions and sessions, pilot included; the center hold then starts the next trial. `sim/task.py`.
25. **Online input normalization** *(Willa, 2026-11-12)*. Every decoder, in every condition, receives causal per-channel running-mean-subtracted inputs: an EMA with a 60 s time constant, initialized from its calibration block, updated every tick from its own inputs (x − m_t + m_cal). H11a asks whether refitting helps beyond standard online normalization. `sim/decoders.py`.
26. **Third H11b session, C3** *(Willa, 2026-11-12, pre-freeze; decision log 014641b)*. Same design as C1/C2 (day 0, ABCCBA, 32 trials per block); each decoder is first in exactly one C session. It runs after C2 and before the pre-S1 practice and S1, so there are 11 sessions. H11b's small-sample t interval has df 2. §5.3, §5.4 and §7 were updated to C1–C3 in place the same night.
