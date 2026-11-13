# Precision note (PLANNING, not results)

**This is a planning calculation, made before any real session. It contains no outcome.** It uses only blinded pilot information: P2's pooled within-block SD of log acquisition time, with block means removed, so no condition difference enters. It also uses the final trial counts. The neural activity in Experiment J is simulated, and I am the only participant. Written 2026-11-12 at 53d2c86, analytically (no simulation).

## Inputs and assumptions
- **Within-block trial SD** σ_w = 0.598 log units (P2 blinded pooled SD, dof 91; `pilot/P2/main-20261112-202034/usability.json`). It includes failures at the 10 s timeout, as the analysis does.
- **Session SD** σ_s = 0.05 log units (the registered assumption, as in the power decisions). It is a level drawn independently per session × condition (H11a) or per session × decoder (H11b). This is conservative: a session effect shared by all conditions would cancel in the differences below.
- **Trials:** independent and normal around their cell level. Block-to-block variation within a session × condition beyond σ_w is folded into σ_s.
- **Final counts** (`config.TRIALS_PER_BLOCK`): H11a 24 per block, 2 blocks per condition per session, so 48 trials per cell. H11b 32 per block, 2 blocks per decoder per session, so 64 trials per cell.
- **Design:** H11a slopes use S1–S7 (S8 is the learning check). S1 plus three of S2–S7 are on day 0, and three are on day 508, so x = log10(1 + day) takes the value 0 four times and L = log10 509 = 2.707 three times. H11b uses C1, C2 and C3, all on day 0 (C3 added before the freeze, 2026-11-12; decision log 014641b).
- **Intervals:** normal-approximation 95% half-widths, 1.96 × SE. The registered analysis uses a percentile block bootstrap (runs of 4, sessions resampled); see the caveats.

## H11a: interaction slope difference (slope_fixed − slope_adaptive, log T per log10 day)
Each cell mean has Var(y) = σ_s² + σ_w²/48 = 0.0025 + 0.00745 = 0.00995. With Sxx = Σ(x − x̄)² = (4·3/7)·L² = 12.56,

- Var(slope_c) = Var(y)/Sxx, so a single slope has SE 0.028 and **half-width 0.055**;
- Var(difference) = 2·Var(y)/Sxx, so the difference has SE 0.040 and **half-width ≈ 0.078 log T per log10 day**.

In day-0-to-day-508 terms (× L), that is ±0.21 log units, a factor of about 1.24 in the ratio of the two conditions' T changes. For scale, the registered margin δ = ln(1.15)/L is 0.052 per log10 day, so the interaction's expected half-width is about 1.5 δ. With a t multiplier on 5 df (7 sessions, 2 slope parameters), the half-width is 0.102.

## H11b: pairwise decoder differences in closed-loop log T (mean over C1–C3)
Each session × decoder mean has Var = σ_s² + σ_w²/64 = 0.0025 + 0.00559 = 0.00809. One pair's difference, averaged over 3 sessions, has Var = 2·0.00809/3, so SE is 0.073 and the **half-width is ≈ 0.14 log units** (about ×1.15 in T). With 2 sessions it was 0.18.

| per block | 16 | 24 | **32** | 40 | ∞ (session SD only) |
|---|---|---|---|---|---|
| half-width, 3 sessions (log T) | 0.187 | 0.160 | **0.144** | 0.134 | 0.080 |
| half-width, 2 sessions (before C3) | 0.229 | 0.195 | 0.176 | 0.164 | 0.098 |

Going from 16 to 32 trials per block narrows the half-width by about 23%. The session-level term sets a floor (0.080 with 3 sessions) that no trial count removes.

## Caveats (read before quoting these numbers)
- **Few sessions.** H11b's interval rests on 3 sessions and H11a's on 7. A percentile bootstrap that resamples 3 sessions with replacement is crude: 1 in 9 of its resamples draws the same session three times. It is expected to give *narrower* intervals than an honest small-sample interval; a t interval on 2 df multiplies the SE by 4.30 (on 1 df, with 2 sessions, it was 12.7). The normal-approximation figures above are therefore optimistic about how precisely session-to-session variation is known, and they lean on the assumed σ_s = 0.05.
  - **Addressed by the pre-freeze amendment** (decision log b18d37b; analysis/final.py, d6cc15f). The report labels H11b's bootstrap intervals as conditional on the C sessions, C1–C3 (within-session uncertainty only). Beside them it gives a t interval on the session-level differences. **With C3 (decision log 014641b) it has df 2:** under the assumptions above, its expected half-width is about **0.28 log units** (t₀.₉₇₅,₂ = 4.30 × E[s]/√3, with E[s] = 0.886 × 0.127), about ×1.32 in T. With 2 sessions (df 1) it would have been about 0.91. For H11a, the report gives a t interval on the S1–S7 session-level slopes (df 5) beside the bootstrap; its expected half-width for the difference is about 0.10 (as above).
- **Autocorrelation.** Trials within a block may be positively correlated (fatigue, adaptation). The registered runs-of-4 bootstrap partly absorbs this; the i.i.d. formula does not, so real intervals may be wider.
- **σ_s is assumed, not measured.** The pilot gives no estimate of it. At σ_s = 0.10, the H11b half-width at 32 (3 sessions) is 0.20 and the H11a difference half-width is 0.10.
- **σ_w comes from one pilot session's Kalman blocks.** The Wiener, GRU and day-508 blocks may vary more or less.
- These are expected widths for planning the write-up's precision claims. They are not results and will be replaced by the registered analysis's intervals.
