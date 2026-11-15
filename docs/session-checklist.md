# Session checklist (pilot and real sessions)

Follow in order before every pilot session (P1–P3) and every real session (C1, C2, C3, practice, S1–S8). Section numbers refer to `docs/pilot-protocol.md` (§) and `docs/design-v0.md` (design §). The neural activity is simulated; I am the only participant.

## 1. Room and body (≈ 3 min) — § 2 step 1
- [ ] Front light on; no window or lamp behind me (no backlight).
- [ ] Camera at the top of the screen, **in the same position as last time** (note it in the lab notebook if it moved).
- [ ] Seated, elbow resting on the desk support, sleeve up, hand 40–60 cm from the camera.
- [ ] **Quit the Claude desktop app** and turn on **Do Not Disturb / Focus** (pre-registered 2026-11-12, decision log 175ae62: the app auto-updated and relaunched itself frontmost during gate run 3). The gate, session and practice print and record a warning if it is running.
- [ ] Arm comfortable; no pain. Fatigue ≥ 8/10 or any pain means no session (§ 4).

## 2. Quiet machine (≈ 2 min) — § 0.4, `sim/quiet.py`
- [ ] Quit **Chrome**, **Docker** (Docker Desktop and any build), and sync-heavy apps (Dropbox, Google Drive, OneDrive, iCloud uploads, Photos import, Time Machine if a backup is running).
- [ ] Tell the motor-decoding session (paste): *"Pausing for a closed-loop session (~60 min). Please start no training, scoring, Docker or pytest runs until I say it's done; nothing in motor-decoding needs to change."*
- [ ] Rule (pre-registered 2026-11-12): over 10 s, outside the simulator's own processes, no process above 20% CPU (WindowServer exempt), **no python or docker process at all, even idle**, and system idle ≥ 70%. Load averages are recorded, not used.
- The pilot and session commands both run this check before anything starts and refuse if it fails; the result is recorded (`usability.json` / `session.json`). To look before starting: `.venv/bin/python -m sim.quiet`.

## 3. Start — exact commands (from `~/closed-loop-sim`, clean tree)
- [ ] `git status --short` prints nothing (sessions refuse a dirty tree).
- Pilot session *n*: setup (§ 2 steps 1–2), then tuning blocks, then the main stage (§ 2 steps 3–6):
  - `.venv/bin/python -m sim.runner camera-check --seconds 30` (live preview; needs ≥ 25 fps, tracking lost < 1%, rest jitter ≤ 0.1 cm)
  - P1 only, fist check (§ 2 step 2): `.venv/bin/python checks/fist_check.py record --set tune --label open --seconds 20`, the same with `--label fist`, then `threshold`, then the `accept` set and `evaluate`
  - `.venv/bin/python -m sim.runner pilot --session P<n> --stage tune [--gain G --radius R --min-cutoff C --beta B --fist-ratio F]` (at most 4)
  - `.venv/bin/python -m sim.runner pilot --session P<n> --stage main [same flags as the last tuning block]`
- Pre-S1 practice (§ 7, once, after C3): `.venv/bin/python -m sim.runner practice` (runs the A3 camera check first; refuses before writing anything if it fails)
- Real session: `.venv/bin/python -m sim.runner session --expect <C1|C2|C3|S1…S8>`

## 4. Preflight — what it checks, and what to do if it refuses (`sim/runner.py` docstring)
| Refusal | Do |
|---|---|
| Spec not frozen / HEAD not from the freeze / dirty tree | Stop. Commit or ask; never edit to get past it. |
| Schedule missing or sealed-key hash mismatch | Stop and report. |
| Not the next scheduled session (`--expect` mismatch) | Check `schedule/schedule.json`; run the right one. |
| Calendar: > 2 sessions today or < 2 h since the last ended | Wait; never override. |
| Blind guard / encoding model not in the manifest | Stop and report. |
| Machine not quiet | Read the printed `heavy` / `python_or_docker` list; quit those apps (§ 2 above); rerun. |
| Tracker failed to start | Check macOS camera permission for Terminal and that no other app holds the camera; rerun. |
| Camera check failed (amendment A3: 10 s with the hand on the marker; needs ≥ 25 fps and tracking lost < 1%) | Fix lighting and framing (lamp on, hand 40–60 cm away, nothing bright behind it); rerun. Nothing was recorded, so it is not an attempt. |
| Latency self-test failed (shows "Timing self-test, about 15 s"; Esc stops) | Stop (§ 4); report the numbers. |
| Leftover attempt directory | `.venv/bin/python -m sim.runner abort --session <S> --reason "<typed reason>"`, commit, then rerun. |

## 5. Instructions — read aloud, identically, every session (`config.INSTRUCTIONS`; § 2 step 6)
> Clutch when your hand nears the edge of your comfortable range or of the camera view; otherwise keep steering. Acquisition time includes clutch time.
> Make smooth, moderate-speed reaches; don't flick.

The same text is shown on the start screen of every session, practice block and pilot block.

## 6. During the session — breaks and stopping
- Rests: 60 s enforced between blocks (design § 5.4; § 2 step 6), then "Press SPACE to start the next block". At the pilot I may wait up to 3 min before pressing SPACE when arm fatigue ≥ 6/10; rest lengths are logged (§ 6.1).
- **Abort for discomfort (pain, fatigue ≥ 8/10) or any stop criterion (§ 4): press Esc** (or close the window). It works on every screen, including the timing self-test.
  - Real session: the attempt is aborted automatically. Its reason goes to `abort.json` and it moves to `sessions/_aborted/`. Commit it. At most 2 redos per session, run on a later slot (calendar rule).
  - **Amendment A2:** if more than 10% of the calibration trials are excluded (tracking lost on > 10% of a trial's ticks), the attempt aborts by itself right after calibration, with the reason in `abort.json`. Commit it; the redo is the next session.
  - Pilot: the session stops with the reason; the block log is saved.
  - If the tracker dies mid-block, the block aborts by itself with "tracker process died: …" (never a decoder failure).
- No outcome is shown, and I don't look for one (no logs, no plots).

## 7. Afterwards (≈ 5 min)
- [ ] Lab notebook (`docs/lab-notebook.md`; § 2 step 7): arm fatigue, eye strain and perceived lag (0–10); tracking glitches; accidental or missed clutches; whether the length was OK; any unclear instruction; room and camera notes.
- [ ] Commit: the session (`sessions/<S>/`, or `pilot/P<n>/`) plus the notebook entry, in one commit. **After S1, also `sessions/fixed_decoder.pkl`** (S2–S8 load it; the runner prints the exact paths).
- [ ] Tell the motor-decoding session it may resume.
- [ ] Paste to Willa's reviewer (blinded; **no outcomes**):
  - session name, attempt index, commit hash;
  - preflight: quiet check (idle, any flagged process) and latency self-test numbers;
  - per block: completed yes/no, tracking-lost fraction, missed ticks (> 20 ms late) and timing flag (> 5), and pilot hand blocks' speed-clip saturation vs the 2% target;
  - any abort and its reason;
  - the notebook answers above.
