# Experiment J: results

**The neural activity in this experiment is simulated.** An encoding model fit to monkey M's recordings (DANDI 000688) turned my tracked hand velocity into synthetic spike counts every 20 ms; a decoder read those counts and moved the cursor. Results are about decoders under this model's noise and drift, not about recorded neural activity. I (Willa) am the only participant; testing anyone else needs ethics approval.

Intervals: block bootstrap (runs of 4 consecutive outward trials, sessions resampled), percentile CIs. H11a's slopes and H11b's comparisons also resample sessions; the S8 − S1 learning check resamples trials only. H11b's bootstrap CIs are conditional on its two sessions (within-session uncertainty only). Beside them (pre-freeze amendment b18d37b), small-sample t intervals on the session-level estimates, with their df: H11a df 5, H11b df 2. No interval generalizes beyond me.

- git HEAD `fe0201c80d`; tree clean; freeze commit `c980ef2862`; analysis changed since freeze: False

## Sessions

- complete: C1, C2, C3, S1, S2, S3, S4, S5, S6, S7, S8
- missing: none
- aborted (listed, not analyzed): none
- unknown directories: none

Every attempt (§5.5; at most 2 redos, seeds = schedule seeds + attempt index):

- C2: attempt 0 aborted (A2 calibration-quality rule: 13 of 60 calibration trials excluded (21.7% > 10%) (applied after the session completed; amendment logged after its blinded usability, no outcome seen)); attempt 1 complete
- S2: attempt 0 aborted (automatic: SessionAborted: block 04_block_CQ: quit key (Esc, window closed or SIGTERM)); attempt 1 complete

## Integrity

- sealed key matches its hash: True
- no problems found
- pre-S1 practice (hand control): 5 blocks, converged: last two medians 0.810 -> 0.800 s (1.2% < 5%)
- block reruns (§5.5): {'C1': ['NE'], 'S2': ['TT'], 'S3': ['VK', 'VN', 'VN']}

- excluded outward trials (tracking lost > 10%) in analyzed blocks: 46 of 1344
- first attempts replaced by a rerun: 5 blocks, 31 excluded trials in them
- missed ticks (started > 20 ms late) per analyzed block: C1/03_block_OJ 0, C1/04_block_HP 0, C1/05_block_NE 0, C1/06_block_NE_rerun 0, C1/07_block_HP 0, C1/08_block_OJ 0, C2/03_block_AY 0, C2/04_block_GW 0, C2/05_block_UA 0, C2/06_block_UA 0, C2/07_block_GW 0, C2/08_block_AY 0, C3/03_block_ZF 0, C3/04_block_WC 0, C3/05_block_RE 0, C3/06_block_RE 0, C3/07_block_WC 0, C3/08_block_ZF 0, S1/03_block_QQ 0, S1/04_block_WV 0, S1/05_block_WV 0, S1/06_block_QQ 0, S2/03_block_TT 0, S2/04_block_CQ 0, S2/05_block_CQ 0, S2/06_block_TT_rerun 0, S3/03_block_VK_rerun 0, S3/04_block_VN_rerun 0, S3/05_block_VN_rerun 0, S3/06_block_VK 0, S4/03_block_IC 0, S4/04_block_RS 0, S4/05_block_RS 0, S4/06_block_IC 0, S5/03_block_YR 0, S5/04_block_PL 0, S5/05_block_PL 0, S5/06_block_YR 0, S6/03_block_ZQ 0, S6/04_block_MF 0, S6/05_block_MF 0, S6/06_block_ZQ 0, S7/03_block_CD 0, S7/04_block_PB 0, S7/05_block_PB 0, S7/06_block_CD 0, S8/03_block_ZL 0, S8/04_block_KW 0, S8/05_block_KW 0, S8/06_block_ZL 0
- blocks flagged for timing (> 5 missed ticks): none

## H11a: drift (sessions 1–7)

**Estimation only** (pre-freeze decision, checks/power_decisions.json): estimates and CIs, no verdict.

| | slope (log T per log10(1+day)) | bootstrap CI | t 95% CI (df 5) | T ratio day 0 → 508 |
|---|---|---|---|---|
| fixed | 0.503 | 95% [0.461, 0.543] | [0.480, 0.526] | 3.90 |
| adaptive | 0.354 | 90% [0.289, 0.419] | [0.275, 0.433] | 2.61 |
| fixed − adaptive | 0.149 | 95% [0.071, 0.230] | [0.082, 0.217] | |

t intervals (pre-freeze amendment b18d37b; reported, no verdict uses them): OLS of the S1–S7 session-level cell means on log10(1 + day), SE from the residual variance, df = 7 sessions − 2 = 5.

Contrast (across sessions, not paired): slope over S1–S7 of each session's mean log T in a condition on log10(1 + recording day), OLS; CIs resample sessions, then runs of 4 trials.

Margin δ = 0.0516. Fixed rises (95% CI > 0): True; interaction (95% CI of fixed − adaptive > 0): True.

Descriptive, outside the verdict: adaptive stable (non-inferiority: 90% CI upper bound < +δ): False; adaptive rises beyond δ (95% CI lower bound > δ): True.

**Practice confound.** S1 (day 0) is always the first H11a session, so session order correlates with recording day, and my practice gains push both slopes down. The adaptive slope alone is therefore confounded with practice and biased toward passing the stability test. The learning-adjusted comparison is the interaction (fixed − adaptive slope, on the same resampled sessions), where practice common to both conditions cancels.

Learning check (S8 − S1, mean log T; reported, does not change the verdict):

- fixed: -0.086 95% [-0.263, 0.095]; exceeds the 15% margin: False
- adaptive: -0.044 95% [-0.212, 0.133]; exceeds the 15% margin: False

Timing sensitivity (blocks with > 5 missed ticks excluded; primary includes them): no flagged block, identical to the primary.

## H11b: offline R² vs closed loop (C1–C3)

**Estimation only** (pre-freeze decision, checks/power_decisions.json): estimates and CIs, no verdict.

| decoder | offline R² | closed-loop −mean log T | rank offline | rank closed | bits/s | path eff. |
|---|---|---|---|---|---|---|
| GRU | 0.413 | -0.961 | 2 | 3 | 0.449 | 0.503 |
| Kalman | 0.287 | -0.896 | 3 | 2 | 0.508 | 0.508 |
| Wiener | 0.470 | -0.797 | 1 | 1 | 0.542 | 0.511 |

Spearman correlation of the ranks: 0.50

Bootstrap 95% CIs: bootstrap CIs are conditional on the C sessions (C1-C3): within-session uncertainty only (three sessions are not a sample of sessions). t 95% CIs (pre-freeze amendment b18d37b; reported, no verdict uses them): mean of the per-session differences ± t · sd/√n, df = 3 sessions − 1 = 2.

| pair | offline diff | bootstrap 95% CI (conditional on C1–C3) | t 95% CI | closed diff | bootstrap 95% CI (conditional on C1–C3) | t 95% CI | opposite order |
|---|---|---|---|---|---|---|---|
| GRU − Kalman | 0.126 | [0.055, 0.229] | [-0.077, 0.328] | -0.065 | [-0.290, 0.181] | [-0.572, 0.443] | True |
| GRU − Wiener | -0.057 | [-0.105, -0.016] | [-0.107, -0.007] | -0.163 | [-0.439, 0.160] | [-0.878, 0.551] | False |
| Kalman − Wiener | -0.183 | [-0.264, -0.120] | [-0.341, -0.024] | -0.099 | [-0.242, 0.041] | [-0.315, 0.118] | False |

Timing sensitivity (blocks with > 5 missed ticks excluded; primary includes them): no flagged block, identical to the primary.

## Secondary outcomes (mean over sessions)

| group | condition | success | path eff. | bits/s | clutches / trial | clutch s / trial |
|---|---|---|---|---|---|---|
| S1–S7 | fixed | 0.601 | 0.507 | 0.329 | 1.509 | 0.625 |
| S1–S7 | adaptive | 0.782 | 0.442 | 0.383 | 0.830 | 0.250 |
| S8 | fixed | 1.000 | 0.550 | 0.628 | 0.064 | 0.044 |
| S8 | adaptive | 1.000 | 0.566 | 0.618 | 0.022 | 0.013 |
| C1–C3 | Wiener | 0.941 | 0.511 | 0.542 | 0.325 | 0.194 |
| C1–C3 | Kalman | 0.947 | 0.508 | 0.508 | 0.147 | 0.100 |
| C1–C3 | GRU | 0.903 | 0.503 | 0.449 | 0.583 | 0.364 |

Acquisition time includes clutch time (J-20). Per-session values are in analysis.json.

