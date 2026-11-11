# Experiment J: pilot protocol (step 3), DRAFT for Willa's review

*Written 2026-11-11, before any pilot. The neural activity in the pilot, as in the sessions, is simulated: an encoding model of monkey M's day-0 recording, driven by my tracked hand. I (Willa) am the only participant.*

The pilot checks usability only: frame rate, latency, tracking dropouts, gain, target size, the fist clutch, comfort and session length. It sets the parameters marked PILOT in `sim/config.py` and nothing else. It never computes or shows a closed-loop outcome (acquisition time, success, path efficiency or bits/s of any decoder block). Its logs go to `pilot/`, which the analysis code refuses to read (`sim/guards.py`). Day 0 only.

## 0. Preconditions (all before pilot session 1)

1. After E: the day-0 encoding model is rebuilt, the J-19 gates are re-checked once, J-5 selection is rerun and the power check is run. All are committed, and any failing gate is recorded as a known limit.
2. **Willa's OK to start the pilot.**
3. The tree is clean, and HEAD contains the final model and `HYPER`.
4. **Latency gate** (`checks/latency_gate.py`), right before pilot session 1, on a quiet machine:
   - `sim/quiet.py`: load < 1, no other heavy Python process, checked before and after the run;
   - commit `checks/latency_gate.json`.
   - If the gate fails, stop here and report.
5. The runner changes listed in §6 are made and tested.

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
- Run `python -m sim.runner pilot [--gain G --radius R --min-cutoff C --beta B]`.
- It does the latency self-test (500 ticks), then 16-trial hand-control blocks.
- After each block it prints only usability numbers, plus hand-control success and median acquisition time (hand blocks only).
- Tuning rules:
  - Change one parameter at a time, at most 4 tuning blocks per session.
  - Gain first: can I reach all 8 targets with the elbow resting and the hand inside the camera view?
  - Then the filter: is there visible jitter at rest, or lag I notice on fast moves?
  - Then the target radius.
- I practise the clutch here:
  - make a fist, re-centre the hand, open it;
  - the cursor must stay still while clutched.

**Step 4. Calibration (≈ 3 min)**
- 60 outward trials, hand control, on day 0's encoding model, exactly as in a session.

**Step 5. Fit (< 3 min)**
- The Kalman is refit on the whole calibration block (the "adaptive" decoder).
- Timing only: the three H11b decoders (Wiener, Kalman, GRU) are fit as in C1/C2, to measure the GRU's fit time.
  - Not deployed.
  - Their offline R² is not printed (it is a day-0 H11b quantity).

**Step 6. Closed-loop rehearsal (≈ 13 min)**
- 4 blocks × 24 trials, in ABBA order, using two random codes:
  - pilot session 1: both codes are this session's Kalman (as in S1), and it is stored as the pilot's fixed decoder in `pilot/fixed_decoder.pkl`;
  - later pilot sessions: one code is that stored decoder, the other this session's refit.
- 60 s enforced rest between blocks. I may extend a rest to 3 min when arm fatigue is ≥ 6/10; extensions are logged.
- **Clutch rule.** This instruction is frozen with the spec and read out the same way at every session: "Clutch when your hand nears the edge of your comfortable range or of the camera view; otherwise keep steering. Acquisition time includes clutch time."
- Shown after each block: block duration, tracking loss, clutch fraction, latency.
  - Never shown: success, acquisition time or path efficiency.
  - The H11b decoders are not run in closed loop at the pilot. Their day-0 closed-loop ranking is what C1/C2 test.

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
- H11a-structure length (practice through the last block) ≤ 25 min, and an estimated C-session length ≤ 30 min (6 × 16 trials + the measured GRU fit time);
- arm fatigue ≤ 5/10 at the end;
- no accidental clutch noticed in the closed-loop blocks.

The parameters are then committed (§3) and the spec freeze waits for Willa's OK.

**Cap.** If the "done" criteria are not met after 3 pilot sessions, I stop and report the usability numbers to Willa. There is no 4th pilot session and no change to a non-pilot parameter without her OK.

## 5. What the pilot does not do

- It reads no recording day after day 0 (J-0).
- It does not compute closed-loop outcomes, compare decoders, or look at fixed vs adaptive performance.
- It does not generate the session schedule. That happens at the freeze, after the pilot.

## 6. Runner changes needed before the pilot (not yet made)

The pilot command today runs practice, calibration and one 24-trial Kalman block, with no rests. To match this protocol:
1. Closed loop: 4 coded ABBA blocks with 60 s rests, plus the pilot fixed-decoder store and load in `pilot/fixed_decoder.pkl`.
2. Usability: hand-control success and median acquisition time for hand blocks only, and rest jitter in `camera-check`.
3. Fist clutch:
   - a `--fist-ratio` flag;
   - `checks/fist_check.py` split into tuning and acceptance sets, with the threshold rule of step 2.
4. Fit timing of the three H11b decoders (not deployed, R² not printed).
5. Unrelated to the pilot but found while writing the analysis: §5.5 says an aborted session is redone with a new seed. The runner cannot do this yet. A crash leaves `sessions/<name>/` without a complete `session.json`, and the redo's `mkdir(exist_ok=False)` fails.
   - Proposal: move the attempt to `sessions/_aborted/<name>-<start>/` and derive a new seed from the schedule's.
   - `analysis/final.py` already lists such directories as aborted or unknown and does not analyze them.
