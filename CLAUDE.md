# closed-loop-sim (Experiment J) — working rules for Claude

Read first: `README.md`, `docs/design-v0.md` (and its §11 amendments), the latest entries of `docs/decision-log.md` (append only) and `docs/lab-notebook.md`.

## Standing rules (Willa)
- **~/motor-decoding is read-only.** Never write there; another session runs experiments in it. Read its data and frozen specs only (`sim/guards.py` enforces this in our processes).
- **J-0:** no monkey M recording day after day 0 is read until E's monkey-M verdicts are committed in motor-decoding and Willa sets `E_REPORTED_COMMIT`.
- **Stopping processes (2026-11-11):** never stop processes with `pkill`/`pgrep` (or any name pattern). Every background job (watchers, runs) writes its PID to `scratch/pids/<name>.pid` when it starts (`tools/bg.sh start <name> <cmd...>`). Stopping one means `kill` on that PID after checking it still belongs to the expected command (`ps -p PID -o command=`); `tools/bg.sh stop <name> <expected substring>` does both and refuses on a mismatch. Why: a loose `pkill -f` pattern today could have killed motor-decoding's E training run.
- **Runs:** results come from committed code on a clean tree: commit the script, run, commit the outputs. No repo writes during a run; stage drafts in the session scratchpad.
- **Quiet machine:** the latency gate and real sessions run only when `sim/quiet.py` passes (load < 1, no other heavy Python process); it is recorded in their outputs.
- **Wait for Willa's OK before:** freezing the spec or changing a frozen one; changing a gate or criterion after seeing its result; deleting anything; reading later recording days; the pilot.
- Commit before every session; the runner refuses a dirty tree.
- The neural activity is simulated; every write-up says so.
