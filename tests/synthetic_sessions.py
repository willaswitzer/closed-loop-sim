"""SYNTHETIC session directories for testing analysis/final.py (never used for a result).

Writes a schedule (sim/schedule.py, with its sealed key) and, per session, block logs in
sim/logio's format whose outward-trial acquisition times follow a known model:
  H11a: log T = mu + slope[cond] * log10(1 + day) + session_sd * N(0,1) + trial_sd * N(0,1)
  H11b: log T = mu + closed[decoder] + noise; offline predictions with R² = offline[decoder]
Cursor paths are straight lines to the target, so path efficiency and Fitts ID are defined.
No encoding model, decoder or webcam is involved (light: a few MB, under a second per session).
"""
import json
from pathlib import Path

import numpy as np

from sim import attempts, schedule

DT = 0.02
HOLD_TICKS = 25
RETURN_TICKS = 15
TIMEOUT_S = 10.0
TARGETS = [(7.8 * np.cos(a), 7.8 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
TASK = {"target_radius_cm": 1.5, "center_radius_cm": 1.5, "timeout_s": TIMEOUT_S}


def write_block(path, code, log_t, rng, block_index, lost_trials=(), clutch_p=0.0, rerun_of=None, completed=True,
                late_ticks=0):
    """One closed-loop block: outward trials with the given log acquisition times."""
    cursor, tracked, clutched, trials = [np.zeros(2)], [True], [False], []
    for i, lt in enumerate(log_t):
        t_s = float(np.exp(lt))
        tid = i % 8
        tgt = np.array(TARGETS[tid])
        on = len(cursor)
        success = t_s < TIMEOUT_S
        n_move = max(1, int(round(t_s / DT))) if success else int(TIMEOUT_S / DT)
        stop = tgt * (1 - 1.4 / 7.8) if success else np.zeros(2)       # inside the target edge
        for k in range(1, n_move + 1):
            cursor.append(stop * k / n_move if success else np.zeros(2))
        acq = on + n_move                                              # first hold tick
        for _ in range(HOLD_TICKS if success else 0):
            cursor.append(stop)
        end = len(cursor) - 1
        n = end - on + 1
        tr = np.ones(n, bool)
        if i in lost_trials:
            tr[: n // 4] = False                                       # 25% lost: excluded
        tracked.extend(tr)
        cl = rng.random(n) < clutch_p
        clutched.extend(cl)
        trials.append({"index": i, "target_id": tid, "target_xy": tgt.tolist(), "onset_tick": on,
                       "onset_cursor": [0.0, 0.0], "entry_ticks": [acq] if success else [],
                       "success": bool(success), "end_tick": end, "acquire_tick": acq if success else -1})
        for k in range(1, RETURN_TICKS + 1):                           # return trial (not analyzed)
            cursor.append(stop * (1 - k / RETURN_TICKS))
            tracked.append(True)
            clutched.append(False)
    meta = {"mode": "decoder", "code": code, "block_index": block_index, "task_params": TASK,
            "completed": completed, "n_trials": len(log_t), "git_dirty": []}
    if rerun_of:
        meta["rerun_of"] = rerun_of
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps({"meta": meta, "trials": trials, "events": []}))
    late = np.zeros(len(cursor))
    late[10:10 + late_ticks] = 0.030                                   # ticks started 30 ms late
    np.savez_compressed(path.with_suffix(".npz"), cursor=np.array(cursor), tracked=np.array(tracked, bool),
                        clutched=np.array(clutched, bool), late_s=late)


def offline_npz(path, r2, rng, n_trials=15, bins_per_trial=40):
    y = rng.normal(0, 8, (n_trials * bins_per_trial, 2))
    out = {"y_true": y.astype(np.float32), "trial_of_bin": np.repeat(np.arange(45, 45 + n_trials), bins_per_trial)}
    for d, r in r2.items():
        out[f"y_pred_{d}"] = (y + rng.normal(0, 8 * np.sqrt(1 - r), y.shape)).astype(np.float32)
    np.savez_compressed(path, **out)


def make(root, seed=0, slope=None, closed=None, offline=None, mu=0.3, trial_sd=0.3, session_sd=0.0,
         clutch_p=None, skip=(), abort=(), tamper_fixed=None, rerun=None, aborted=None):
    """Synthetic sessions under root/sessions and a schedule under root/schedule.
    slope: {"fixed", "adaptive"} -> log T slope per log10(1 + day); closed: {decoder: log T offset};
    offline: {decoder: R²}; clutch_p: {condition: per-tick clutch probability};
    skip: sessions not written; abort: sessions written without an end;
    tamper_fixed: a session whose fixed-decoder fingerprint differs from S1's;
    rerun: (session, block_index) whose first attempt has > 20% excluded trials and is rerun;
    aborted: {session: [reason, ...]} earlier attempts aborted via sim/attempts.record_abort (each
    holds an unreadable block log, so a test fails if the analysis opens it)."""
    root = Path(root)
    slope = slope or {"fixed": 0.0, "adaptive": 0.0}
    closed = closed or {"Wiener": 0.0, "Kalman": 0.0, "GRU": 0.0}
    offline = offline or {"Wiener": 0.5, "Kalman": 0.5, "GRU": 0.5}
    clutch_p = clutch_p or {}
    rng = np.random.default_rng(seed)
    sched_dir = root / "schedule"
    sched = schedule.write(sched_dir, seed=seed)
    key = json.loads((sched_dir / "key-sealed.json").read_text())["key"]
    for j, e in enumerate(sched["sessions"]):
        name = e["session"]
        if name in skip:
            continue
        prior = (aborted or {}).get(name, [])
        for a_i, reason in enumerate(prior):
            d = root / "sessions" / name
            d.mkdir(parents=True)
            (d / "03_block_XX.json").write_text("{not json: an aborted attempt's log must never be read")
            attempts.record_abort(root / "sessions", name, a_i, reason)
        sdir = root / "sessions" / name
        sdir.mkdir(parents=True)
        n = sched["trials"]["h11a_block" if e["kind"] == "h11a" else "h11b_block"]
        sess_eff = session_sd * rng.normal()
        blocks = []
        for i, code in enumerate(e["blocks"]):
            cond = key[name][code]
            base = mu + sess_eff + (slope[cond] * np.log10(1 + e["day"]) if e["kind"] == "h11a" else closed[cond])
            lt = base + trial_sd * rng.normal(size=n)
            label = f"{i + 3:02d}_block_{code}"
            first_bad = rerun == (name, i)
            write_block(sdir / label, code, lt, rng, i, lost_trials=range(n // 2) if first_bad else (),
                        clutch_p=clutch_p.get(cond, 0.0))
            blocks.append({"label": label, "code": code, "block_index": i})
            if first_bad:
                lt2 = base + trial_sd * rng.normal(size=n)
                write_block(sdir / f"{label}_rerun", code, lt2, rng, i, clutch_p=clutch_p.get(cond, 0.0),
                            rerun_of=label)
        rec = {"session": name, "day": e["day"], "kind": e["kind"], "start": f"2026-11-{12 + j // 2:02d}T{10 + 3 * (j % 2):02d}:00:00",
               "git_head": "synthetic", "git_dirty": [], "attempt": len(prior), "encoding_fingerprint": f"enc-day{e['day']}", "blocks": blocks}
        if e["kind"] == "h11a":
            rec["fixed_fingerprint"] = "fixed-S1" if name != tamper_fixed else "something-else"
            rec["adaptive_fingerprint"] = "fixed-S1" if name == "S1" else f"adaptive-{name}"
        else:
            offline_npz(sdir / "02_offline.npz", offline, rng)
        if name not in abort:
            rec["end"] = rec["start"][:14] + "25:00"
        (sdir / "session.json").write_text(json.dumps(rec))
    return root / "sessions", sched_dir
