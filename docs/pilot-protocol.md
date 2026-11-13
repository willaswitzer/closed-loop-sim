# Experiment J: pilot protocol (step 3), DRAFT for Willa's review

*Written 2026-11-11, before any pilot. The neural activity in the pilot, as in the sessions, is simulated: an encoding model of monkey M's day-0 recording, driven by my tracked hand. I (Willa) am the only participant.*

The pilot checks usability only: frame rate, latency, tracking dropouts, gain, target size, the fist clutch, comfort and session length. It sets the parameters marked PILOT in `sim/config.py` and nothing else. It never computes or shows a closed-loop outcome (acquisition time, success, path efficiency or bits/s of any decoder block). Its logs go to `pilot/`, which the analysis code refuses to read (`sim/guards.py`). Day 0 only.

## 0. Preconditions (all before pilot session 1)

1. After E: the day-0 encoding model is rebuilt, the J-19 gates are re-checked once, J-5 selection is rerun and the power check is run. All are committed, and any failing gate is recorded as a known limit.
2. **Willa's OK to start the pilot.**
3. The tree is clean, and HEAD contains the final model and `HYPER`.
4. **Latency gate** (`checks/latency_gate.py`), right before pilot session 1, on a quiet machine:
   - `sim/quiet.py` (rule amended 2026-11-12, pre-registered before any gate result), checked before and after the run. Over a 10 s window, excluding the simulator's own processes:
     - no other process above 20% CPU, and no python or docker process;
     - system idle ≥ 70%.
     - Load averages are recorded, not used to decide. Session preflights use the same check;
   - commit `checks/latency_gate.json`.
   - If the gate fails, stop here and report.
5. The runner changes listed in §6 are made and tested (done 2026-11-11).

## 1. Parameters the pilot sets (and only these)

| Parameter | Now (placeholder) | Set by |
|---|---|---|
| `TRACKING.gain_cm_per_unit` | 30 | my comfortable reach covers monkey M's target distance (7.8 cm) |
| `TASK.target_radius_cm` = `center_radius_cm` | 1.5 | hand control: success ≥ 95%, median acquisition time 0.8–1.3 s (design §3: "about 100% at about 1 s") |
| `TRACKING.one_euro_min_cutoff`, `one_euro_beta` | 1.0, 0.05 | rest jitter vs lag (below) |
| `TRACKING.fist_ratio` | 1.3 | the fist check's tuning clips (step 2) |

Not changed by the pilot:
- holds (300 / 500 ms) and the 10 s timeout;
- trial counts (J-16) and the block structure;
- decoders and their settings.

If a usability problem seems to need one of these changed, I stop and ask Willa.

## 2. Session steps

Each pilot session lasts about 35–40 min. Pilot sessions are at least 2 h apart, the same calendar rule as real sessions. There are at most 3 pilot sessions (design §6: 2–3).

**Step 1. Setup (≈ 5 min)**
- Room and posture:
  - front lighting, no window behind me;
  - camera at the top of the screen;
  - seated, elbow resting on the desk, sleeve up, hand 40–60 cm from the camera.
- Run `python -m sim.runner camera-check --seconds 30`. It needs:
  - frame rate ≥ 25 fps;
  - tracking lost on < 1% of ticks;
  - cursor jitter with the hand held still for 10 s: SD ≤ 0.1 cm.
- Fix the setup if any of these fails, then rerun the check (at most 3 tries).
- In the lab notebook, record the lighting, the camera position and the three numbers.

**Step 2. Fist check (pilot session 1 only; ≈ 6 min; J-20)**
- Clip sets. Each has an open-hand clip and a fist clip of 20 s each: hold still for the first 5 s, then make reaching movements across the workspace.
  - Tuning set: one pair of clips.
  - Acceptance set: a second pair, recorded after the tuning set.
- Threshold, set from the tuning set only: halfway between the 99th percentile of the fist frames' ratio and the 1st percentile of the open frames' ratio. Commit it to `sim/config.py`.
- Evaluate on the acceptance set only, with the threshold fixed:
  - false-clutch ≤ 1%;
  - missed-clutch ≤ 5%.
  - Commit `checks/fist_check.json`. Clips stay in `data/clips/` (gitignored).
- If it fails:
  - One retry: adjust lighting and hand pose (not the threshold rule), then record both sets again.
  - If the retry also fails, stop the pilot and report. Whether the clutch stays, changes or becomes a known limit is Willa's call.

**Step 3. Practice and tuning, hand control (≈ 6–8 min)**
- Run `python -m sim.runner pilot --session P<n> --stage tune [--gain G --radius R --min-cutoff C --beta B --fist-ratio F]` once per tuning block.
- Each run does the latency self-test (500 ticks), then one 16-trial hand-control block. The runner refuses a 5th tuning block in a pilot session.
- After each block it prints only usability numbers, plus hand-control success and median acquisition time (hand blocks only).
- Tuning rules:
  - Change one parameter at a time, at most 4 tuning blocks per session.
  - Gain first: can I reach all 8 targets with the elbow resting and the hand inside the camera view?
  - Then the filter: is there visible jitter at rest, or lag I notice on fast moves?
  - Then the target radius.
- I practise the clutch here:
  - make a fist, re-centre the hand, open it;
  - the cursor must stay still while clutched.

Steps 4–6 are one command, `python -m sim.runner pilot --session P<n> --stage main [same flags as the last tuning block]`. It records whether the parameters equal those of the session's last tuning block, and refuses to run without a tuning block or twice in one pilot session.

**Step 4. Calibration (≈ 3 min)**
- 60 outward trials, hand control, on day 0's encoding model, exactly as in a session.

**Step 5. Fit (< 3 min)**
- The Kalman is refit on the whole calibration block (the "adaptive" decoder).
- Timing only: the three H11b decoders (Wiener, Kalman, GRU) are fit as in C1–C3, to measure the GRU's fit time.
  - Not deployed.
  - Their offline R² is not printed (it is a day-0 H11b quantity).

**Step 6. Closed-loop rehearsal (≈ 13 min)**
- 4 blocks × 24 trials, in ABBA order, using two random codes:
  - pilot session 1: both codes are this session's Kalman (as in S1), and it is stored as the pilot's fixed decoder in `pilot/fixed_decoder.pkl`;
  - later pilot sessions: one code is that stored decoder, the other this session's refit.
- 60 s enforced rest between blocks. I may extend a rest to 3 min when arm fatigue is ≥ 6/10; extensions are logged.
- **Instructions.** Frozen with the spec, read out the same way, and shown on screen (`config.INSTRUCTIONS`) at every session, practice block and pilot block:
  - Clutch rule: "Clutch when your hand nears the edge of your comfortable range or of the camera view; otherwise keep steering. Acquisition time includes clutch time."
  - Movement (Willa 2026-11-12): "Make smooth, moderate-speed reaches; don't flick."
- Shown after each block: tracking loss and latency only (safety). Missed ticks (> 20 ms late) are recorded per block; a block with more than 5 is flagged (Willa 2026-11-12; in sessions the analysis adds a sensitivity line without flagged blocks).
- Shown after all four blocks, pooled without condition labels: seconds per trial, clutch fraction and the blinded variance estimate (below).
  - Never shown, per block or per code: success, acquisition time, path efficiency or bits/s. Block durations and clutch fractions are pooled too, since per code they would be performance proxies.
  - The H11b decoders are not run in closed loop at the pilot. Their day-0 closed-loop ranking is what C1–C3 test (C3 added 2026-11-12, decision log 014641b).

**Blinded variance estimate (Willa 2026-11-11).** The pilot computes the pooled within-block SD of log acquisition time over the four coded blocks: each block's log times minus that block's own mean, pooled as √(Σ squared deviations / (N − 4)). Failures count at the timeout, and trials with > 10% tracking loss are left out, as in the analysis. Block means drop out, so no condition difference enters, and no per-condition outcome is printed or saved. The SD is saved in `usability.json` with its degrees of freedom.
- Before the spec freeze, the power check is rerun with this SD (`python checks/power.py --stability <the main stage's usability.json>`). It uses the SD from the pilot session that meets the "done" criteria; if more than one pilot session ran with the final parameters, their SDs are pooled by degrees of freedom.
- The same SD also feeds the pre-freeze power decisions (`checks/power_decisions.py`): H11a's at 0.5·Δ, and H11b's trial count. Either may make its hypothesis estimation only.
- The power decision uses this SD plus an assumed between-session SD of 0.05 log units, because "adaptive stable" is an across-session slope. The rule and the remedy are pre-registered in the decision log (2026-11-11, revision). The ±0.052 margin is fixed.

**Step 7. After the session (≈ 3 min)**
In the lab notebook, record:
- arm fatigue (0–10), eye strain (0–10) and perceived lag (0–10);
- tracking glitches, accidental clutches and missed clutches I noticed;
- whether the length was acceptable;
- any instruction that was unclear.

## 3. What gets recorded

| What | Where | Committed |
|---|---|---|
| Per-tick block logs (same format as sessions) | `pilot/<timestamp>/` | yes (hand traces only, no video) |
| Parameters used, latency self-test, per-block usability | `pilot/<timestamp>/usability.json` | yes |
| Fist-check rates and threshold | `checks/fist_check.json` | yes |
| Fist clips | `data/clips/` | **no** (gitignored) |
| Latency gate with quiet checks | `checks/latency_gate.json` | yes |
| Setup notes, questionnaire, each parameter change and why | `docs/lab-notebook.md` | yes |
| Final PILOT parameters | `sim/config.py` (PILOT markers replaced by "set at pilot, <date>") | yes, in one commit with a decision-log entry |

## 4. Stop criteria

**Stop the session now** if any of these happens; it is logged, and fixed before the next pilot session:
- pain, discomfort, or arm fatigue ≥ 8/10;
- the quiet check or the latency self-test fails;
- frame rate < 20 fps for > 5 s, or tracking lost on > 10% of a block's ticks (fix the setup, restart that block once; stop on a second failure);
- the simulator crashes or freezes.

**The pilot is done** when one pilot session meets all of these with the parameters unchanged throughout:
- the latency gate (§0) and the fist check passed;
- the latency self-test passed;
- tracking lost on ≤ 2% of ticks in every block, and no block has > 20% of its trials excluded;
- hand control: success ≥ 95%, median acquisition time 0.8–1.3 s;
- encoder speed-clip saturation ≤ 2% of ticks in every hand block (ticks whose hand speed exceeds the encoding model's speed clip; Willa 2026-11-12), reported per block;
  - *Definition correction (Willa 2026-11-12, after P2 tuning block 1):* counted over the ticks driving the encoder (not clutched), the target's stated purpose (encoder saturation); clutched ticks give the encoder zero intended velocity. The all-ticks fraction is still reported beside it.
- H11a-structure length (practice through the last block) ≤ 25 min, and an estimated C-session length ≤ 30 min (6 × 16 trials + the measured GRU fit time);
- arm fatigue ≤ 5/10 at the end;
- no accidental clutch noticed in the closed-loop blocks.

The parameters are then committed (§3) and the spec freeze waits for Willa's OK.

**Pilot 3 (Willa 2026-11-11).** If pilot session 3 still does not meet every "done" criterion, the pilot stops. I report which criteria failed, with their numbers, and make no further tuning change (of any parameter, pilot or not) and run no 4th pilot session without Willa's OK.

## 5. What the pilot does not do

- It reads no recording day after day 0 (J-0).
- It does not compute closed-loop outcomes, compare decoders, or look at fixed vs adaptive performance.
- It does not generate the session schedule. That happens at the freeze, after the pilot.

## 6. Runner changes (made 2026-11-11, before any pilot)

1. `--stage tune|main`, `--session P1–P3` (no 4th pilot session), at most 4 tuning blocks; the main stage runs 4 coded ABBA blocks with 60 s rests (rest lengths logged) and the pilot fixed-decoder store `pilot/fixed_decoder.pkl` (`sim/pilot.py`).
2. Usability: hand-control success and median acquisition time for hand blocks only (the function refuses decoder blocks); rest jitter in `camera-check`; pooled closed-loop numbers and the blinded SD.
3. Fist clutch: `--fist-ratio`, passed to the tracker process; `checks/fist_check.py` with `--set tune|accept`, a `threshold` command implementing step 2's rule, and an `evaluate` that refuses unless the committed threshold equals the tuning set's.
4. Fit timing of the three H11b decoders (not deployed, no R² computed).
5. Fixed on the way: `--min-cutoff` and `--beta` never reached the one-euro filter (the filter was built with the defaults before the flags were applied). The filter is now built with the pilot's parameters.
6. Aborted sessions (§5.5) for real sessions: `sim/attempts.py`, `python -m sim.runner abort`; see the decision log.

## 7. Pre-S1 practice (Willa 2026-11-11; not part of the pilot, recorded here with it)

Once, after C3 and right before S1 (`python -m sim.runner practice`):
- **Blocks:** 16-trial hand-control blocks (cursor = hand) on day 0's encoding model. **No decoder blocks.**
- **Stop rule:** stop when the median acquisition time (failures at the timeout) changes by less than 5% between the last two blocks, |m_k − m_k−1| / m_k−1 < 0.05, or after 6 blocks, whichever comes first.
- **Shown after each block:** that block's hand-control median only.
- **Logs:** go to `sessions/_practice/`. The analysis lists the practice (blocks and stop reason) and never analyzes it.
- **Enforced:** S1's preflight refuses until `practice.json` records the practice as done. It runs once; a stopped run is restarted from block 1, and its earlier logs are kept in `stopped-<time>/`.
- **Why:** S1 (day 0) is always the first H11a session, so my practice gains are confounded with recording day in slope_A. Practising to a plateau beforehand shrinks that confound. The interaction removes the part common to both conditions.

## 8. Pre-freeze usability changes (Willa 2026-11-12, after P2 tuning block 1)
- **Setup reference.** P1's fist-check accept-open clip (`data/clips/accept-open-20261112-171414.mp4`, same sitting as P1's tuning blocks) gives the reference: the median image position of the tracked landmark (5) and the median hand scale over the whole clip, built by `python -m sim.reference build` into `pilot/reference_P1.json` (clip sha256 recorded). P1 tuning block 3's own image position cannot be rebuilt: blocks logged the hand only relative to the setup origin, which was not logged.
- **Hand-position screen.** The camera check, every setup and the screen before every block (tuning, calibration, decoder blocks, practice, sessions) show the live camera preview with the reference marker and "hand at reference: yes/no". The hand is at the reference within 0.05 image widths (32 px of 640; 2.5 cm of hand movement at gain 50). On the setup and pre-block screens SPACE is accepted only at the reference. *Distance check (Willa 2026-11-12, after P2):* the hand scale must also be within 0.85–1.15 of the reference's held-still hand scale (the screens ask for a still hand), shown as "move closer" / "move farther"; the whole-clip ratio is logged beside it. The preview is switched off before the block starts, and a block refuses to start while it is on.
- **Logged in every block:** the setup origin (image units), the setup check against the reference and its hand scale; that block's pre-block check; and per tick the hand scale (wrist to index-finger knuckle, image-width units; NaN without a camera hand). Each hand block reports its median hand scale.

