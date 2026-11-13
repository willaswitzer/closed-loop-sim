"""The pilot (step 3; docs/pilot-protocol.md). Day 0 only; logs to pilot/ (the analysis refuses it).

    python -m sim.runner pilot --session P1 --stage tune [--gain G --radius R --min-cutoff C --beta B --fist-ratio F]
    python -m sim.runner pilot --session P1 --stage main [same flags]

tune  one 16-trial hand-control block (at most MAX_TUNING_BLOCKS per pilot session). Printed:
      usability, and hand-control success and median acquisition time (hand blocks only).
main  60-trial calibration (hand control) -> the Kalman refit, plus TIMED fits of the three
      H11b decoders (not deployed; no R² computed) -> 4 closed-loop blocks x 24 trials in ABBA
      order under two random codes, 60 s rests (extensions logged). Pilot session 1 stores its
      Kalman as the pilot's fixed decoder (pilot/fixed_decoder.pkl; both codes are that decoder);
      later pilot sessions run it against their own refit.
      Closed-loop blocks: per block only safety numbers (tracking loss, latency); pooled over
      the four blocks, without condition labels: the within-block SD of log acquisition time
      (the blinded variance estimate for the power check), seconds per trial and clutch fraction.
      No success, acquisition time, path efficiency or bits/s of any decoder block is shown or saved.
"""
import json
import pickle
import secrets
import string
import time
from datetime import datetime

import numpy as np

from . import build_encoding, config, data, guards, logio
from .loop import Block, RealClock

PILOT = config.ROOT / "pilot"
SESSIONS = ("P1", "P2", "P3")          # at most 3 pilot sessions (design §6, Willa 11-11)
MAX_TUNING_BLOCKS = 4
TUNE_TRIALS, CAL_TRIALS, CL_TRIALS, CL_BLOCKS = 16, 60, 24, 4
REST_S = 60
JITTER_HOLD_S, JITTER_SETTLE_S = 10.0, 0.5
EXCLUDE_TRACKING_FRAC = 0.10


# ---------------------------------------------------------------- pure helpers (tested)
def trial_log_times(trials, tracked, timeout_s, dt=config.BIN):
    """Log acquisition times of outward trials (failures at the timeout; trials with tracking
    lost on > 10% of their ticks left out), in trial order."""
    tracked = np.asarray(tracked, bool)
    out = []
    for t in trials:
        if t.end_tick < t.onset_tick:
            continue
        if 1 - tracked[t.onset_tick:t.end_tick + 1].mean() > EXCLUDE_TRACKING_FRAC:
            continue
        out.append(np.log(max((t.acquire_tick - t.onset_tick) * dt, dt) if t.success else timeout_s))
    return np.array(out)


def pooled_within_block_sd(blocks):
    """sqrt(sum over blocks of squared deviations from the block's own mean / (N - n_blocks)).
    Block means drop out, so no condition difference enters (blinded)."""
    blocks = [np.asarray(b, float) for b in blocks if len(b) > 1]
    dof = sum(len(b) for b in blocks) - len(blocks)
    if dof <= 0:
        return {"sd": None, "dof": 0, "n_blocks": len(blocks)}
    ss = sum(((b - b.mean()) ** 2).sum() for b in blocks)
    return {"sd": float(np.sqrt(ss / dof)), "dof": int(dof), "n_blocks": len(blocks)}


def hand_control_summary(mode, trials, timeout_s, dt=config.BIN):
    """Success and median acquisition time: HAND-CONTROL blocks only (sets the target radius)."""
    if mode != "hand":
        raise PermissionError("hand_control_summary is for hand-control blocks only (no decoder outcomes at the pilot)")
    if not trials:
        return {"n": 0}
    t = [(x.acquire_tick - x.onset_tick) * dt if x.success else timeout_s for x in trials]
    return {"n": len(trials), "success_rate": float(np.mean([x.success for x in trials])),
            "median_acq_time_s": float(np.median(t))}


def jitter_sd(positions, dt=config.BIN, settle_s=JITTER_SETTLE_S):
    """Cursor jitter with the hand held still: sqrt of the mean per-axis variance (cm)."""
    p = np.asarray(positions, float)[int(settle_s / dt):]
    return float(np.sqrt(p.var(0).mean())) if len(p) > 1 else None


def abba_codes(rng=None):
    letters = string.ascii_uppercase
    pick = (lambda: "".join(secrets.choice(letters) for _ in range(2))) if rng is None else \
        (lambda: "".join(rng.choice(list(letters), 2)))
    a = pick()
    b = pick()
    while b == a:
        b = pick()
    return [a, b, b, a], {a: "stored", b: "refit"}


def tuning_count(sdir):
    return len(list(sdir.glob("tune-*"))) if sdir.exists() else 0


def speed_clip_fracs(hand_vel, clutched, speed_clip):
    """Ticks whose hand speed exceeds the encoder's speed clip: over ticks driving the encoder (not
    clutched; the target's definition since Willa 2026-11-12, decision log) and over all ticks (the
    earlier definition, still reported). None where there are no such ticks."""
    sp = np.hypot(*np.asarray(hand_vel, float).reshape(-1, 2).T)
    over = sp > speed_clip
    driving = ~np.asarray(clutched, bool)
    out = {"speed_clipped_frac": None, "speed_clipped_frac_driving": None, "driving_ticks": int(driving.sum())}
    if len(sp):
        out["speed_clipped_frac"] = float(over.mean())
    if driving.any():
        out["speed_clipped_frac_driving"] = float(over[driving].mean())
    return out


def hand_scale_median(A):
    """Median per-tick hand scale over tracked ticks (Willa 2026-11-12); None if none was logged."""
    if "hand_scale" not in A:
        return None
    s = np.asarray(A["hand_scale"], float)[np.asarray(A["tracked"], bool)]
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return None
    return float(np.median(s))


def _safety(b, enc):
    A = b.arrays()
    return {"tracking_lost_frac": float(1 - A["tracked"].mean()),
            "compute_ms_p999": float(np.percentile(A["compute_ms"], 99.9)),
            "late_ms_max": float(1e3 * A["late_s"].max()),
            "render_ms_p99": float(np.percentile(A["render_ms"], 99)),
            "cam_age_ms_median": float(1e3 * np.median(A["cam_age_s"])),
            **speed_clip_fracs(A["hand_vel"], A["clutched"], enc.speed_clip),
            "hand_scale_median": hand_scale_median(A),
            "encoder_guard": b.meta.get("encoder_guard")}   # Willa 2026-11-12 (decision log f77e6b3)


def _hand_block_usability(b, enc):
    A = b.arrays()
    s = _safety(b, enc)
    return {**s, "minutes": len(A["tick"]) * config.BIN / 60,
            "clutched_frac": float(A["clutched"].mean()),
            # Willa 2026-11-12: pilot usability target, reported per hand block; 2026-11-12: judged on
            # the ticks driving the encoder (not clutched), the all-ticks fraction reported beside it
            "speed_clip_target": {"limit": config.SPEED_CLIP_TARGET, "on": "ticks driving the encoder (not clutched)",
                                  "met": (s["speed_clipped_frac_driving"] is not None
                                          and s["speed_clipped_frac_driving"] <= config.SPEED_CLIP_TARGET),
                                  "all_ticks_frac": s["speed_clipped_frac"]},
            "hand_control": hand_control_summary(b.mode, b.task.trials, b.task.p["timeout_s"])}


# ---------------------------------------------------------------- the command
def params_from_args(a):
    tr, P = dict(config.TRACKING), dict(config.TASK)
    if a.gain is not None:
        tr["gain_cm_per_unit"] = a.gain
    if a.radius is not None:
        P["target_radius_cm"] = P["center_radius_cm"] = a.radius
    if a.min_cutoff is not None:
        tr["one_euro_min_cutoff"] = a.min_cutoff
    if a.beta is not None:
        tr["one_euro_beta"] = a.beta
    if a.fist_ratio is not None:
        tr["fist_ratio"] = a.fist_ratio
    return tr, P


def cmd_pilot(a):
    from .decoders import fit
    from .display import Renderer
    from .runner import latency_selftest, pre_block, rest, setup_camera
    from .tracking import Tracker
    guards.check_day(0)
    tr, P = params_from_args(a)
    enc = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P["target_distance_cm"] = dist
    sdir = PILOT / a.session
    n_tune = tuning_count(sdir)
    if a.stage == "tune" and n_tune >= MAX_TUNING_BLOCKS:
        raise SystemExit(f"{a.session}: {n_tune} tuning blocks already (at most {MAX_TUNING_BLOCKS})")
    if a.stage == "main":
        if n_tune == 0:
            raise SystemExit(f"{a.session}: run at least one tuning (practice) block first")
        if list(sdir.glob("main-*")):
            raise SystemExit(f"{a.session}: the main stage has already run")
    from . import quiet                              # Willa 2026-11-12: same preflight rule as sessions
    q = quiet.check()
    if not q["quiet"]:
        raise SystemExit(f"machine not quiet; close other heavy processes first: {q}")
    out = sdir / f"{a.stage}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    rec = {"pilot_session": a.session, "stage": a.stage, "start": datetime.now().isoformat(timespec="seconds"),
           "tracking": tr, "task": P, "git_head": logio.git_state()[0], "quiet_check": q}
    if a.stage == "main":
        last = sorted(sdir.glob("tune-*/usability.json"))[-1]
        prev = json.loads(last.read_text())
        rec["params_same_as_last_tune"] = prev["tracking"] == tr and prev["task"] == P
    # Willa 2026-11-12: preview tracker, switched on only on the hand-position screens
    tracker = Tracker("camera", a.camera, fist_threshold=tr["fist_ratio"], preview=True, preview_on=False).start()
    r = Renderer(P["workspace_half_cm"], fullscreen=not a.window)
    try:
        hand = setup_camera(r, tracker, tr)
        rec["setup"] = hand.setup                    # Willa 2026-11-12: origin and the reference check
        rec["latency_selftest"] = latency_selftest(enc, hand, targets, P, renderer=r)
        if not rec["latency_selftest"]["pass"]:
            raise SystemExit(f"latency self-test failed (stop criterion): {rec['latency_selftest']}")

        def block(label, mode, n, seed, decoder=None):
            if r.message(f"Pilot {a.session}: {label} ({n} trials)\n\n" + "\n".join(config.INSTRUCTIONS)
                         + "\n\nPress SPACE") == "quit":
                raise SystemExit("stopped at the pilot")
            pre_block(r, tracker, hand, label)              # Willa 2026-11-12
            b = Block(mode, enc, seed, hand, targets, P, n, seed, decoder=decoder, clock=RealClock(), renderer=r,
                      meta={"pilot": True, "label": label}).run()
            logio.save_block(b, out, label, {"pilot_params": {"tracking": tr}})
            if b.meta.get("aborted"):
                raise SystemExit(f"block {label} stopped: {b.meta['aborted']}")
            return b

        if a.stage == "tune":
            b = block("tune", "hand", TUNE_TRIALS, 1000 + n_tune)
            rec["block"] = _hand_block_usability(b, enc)
        else:
            cal = block("calibration", "hand", CAL_TRIALS, 2000)
            rec["calibration"] = _hand_block_usability(cal, enc)
            rec["fit_seconds"], dec = _fits(cal, fit)
            store = PILOT / "fixed_decoder.pkl"
            if not store.exists():
                with open(store, "wb") as f:
                    pickle.dump({"model": dec.model, "keep": dec.keep, "cal_mean": dec.cal_mean, "fingerprint": dec.fingerprint(),
                                 "pilot_session": a.session}, f)
            from .decoders import ONLINE
            with open(store, "rb") as f:
                st = pickle.load(f)
            stored = ONLINE["Kalman"](st["model"], st["keep"], st["cal_mean"])
            order, key = abba_codes()
            (out / "key.json").write_text(json.dumps(key))          # not printed
            pool = {"stored": stored, "refit": dec}
            rest_fn, blocks, rests = rest(r), [], []
            for i, code in enumerate(order):
                if i:
                    t0 = time.time()
                    rest_fn(REST_S)
                    rests.append(round(time.time() - t0, 1))
                r.status = code
                blocks.append(block(f"{i + 3:02d}_block_{code}", "decoder", CL_TRIALS, 3000 + i, pool[key[code]]))
            rec["closed_loop_safety"] = [{"code": c, **_safety(b, enc)} for c, b in zip(order, blocks)]
            n_tr = sum(len(b.task.trials) for b in blocks)
            ticks = sum(b.meta["n_ticks"] for b in blocks)
            rec["closed_loop_pooled"] = {
                "blinded_log_t_sd": pooled_within_block_sd(
                    [trial_log_times(b.task.trials, b.rows["tracked"], P["timeout_s"]) for b in blocks]),
                "seconds_per_trial": ticks * config.BIN / max(n_tr, 1),
                "clutched_frac": float(np.mean(np.concatenate([np.asarray(b.rows["clutched"], bool) for b in blocks]))),
                "rest_seconds": rests}
        rec["end"] = datetime.now().isoformat(timespec="seconds")
        (out / "usability.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec, indent=1))
    finally:
        tracker.stop()
        r.close()


def _fits(cal, fit):
    """The adaptive Kalman (whole block) and timed H11b fits (75% / GRU 60% + early stop); no R²."""
    from .decoders import HYPER
    A = cal.arrays()
    X, y, pos = A["smoothed"].astype(np.float32), A["hand_vel"].astype(np.float32), A["hand_pos"]
    cl = A["clutched"].astype(bool)
    T = len(X)
    secs = {}
    t0 = time.time()
    dec = fit("Kalman", X, y, pos, np.ones(T, bool), clutched=cl)
    secs["adaptive_Kalman"] = time.time() - t0
    n_fit = int(0.75 * T)
    n_val = int(0.2 * n_fit)
    idx = np.arange(T)
    for kind in HYPER:
        t0 = time.time()
        if kind == "GRU":
            fit("GRU", X, y, pos, idx < n_fit - n_val, (idx >= n_fit - n_val) & (idx < n_fit),
                hyper=dict(HYPER["GRU"], seed=1), clutched=cl)
        else:
            fit(kind, X, y, pos, idx < n_fit, clutched=cl)
        secs[f"h11b_{kind}"] = time.time() - t0
    return {k: round(v, 2) for k, v in secs.items()}, dec
