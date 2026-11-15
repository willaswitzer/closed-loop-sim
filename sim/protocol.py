"""One session (design §5.4), the same code for real sessions and dry runs.

  practice     16 outward trials, hand control (cursor = hand), not analyzed
  calibration  60 outward trials, hand control, on the day's encoding model: the decoders'
               training data (observation block)
  fit          h11a: the adaptive Kalman is refit on the whole calibration block; S1's fit is
               also stored as the fixed decoder, which S2-S8 load unchanged.
               h11b: Wiener, Kalman and GRU are fit on the first 75% of the calibration
               block (the GRU early-stops on the last fifth of that 75%); their offline R²
               on the last 25% is recorded; the deployed decoder is that same model.
  blocks       closed-loop blocks in the schedule's code order, rest between blocks
Logs carry the block CODE only, never the condition (J-15).
"""
import hashlib
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import attempts, config, decoders, logio
from .loop import Block

H11A_DECODER = "Kalman"      # J-7
FIT_FRACTION = 0.75          # J-14
GRU_VAL_FRACTION = 0.2       # of the fit part
REST_S = 60
RERUN_EXCLUDED_FRAC = 0.20
# Amendment A2 (post-freeze, Willa 2026-11-14; decision log 1522338): calibration-quality rule
CAL_EXCLUDED_FRAC = 0.10
# Amendment A1 (post-freeze, Willa 2026-11-13; decision log): decoder identities leave the logs
IDENTITY_KEYS = ("decoder", "decoder_fingerprint")
IDENTITY_SIDECAR = "decoder-identity-sealed.json"     # gitignored; its sha256 goes into session.json


class SessionAborted(RuntimeError):
    """A block ended without finishing (quit key): the session attempt is aborted (§5.5)."""


class CalibrationQualityAbort(SessionAborted):
    """Amendment A2: more than CAL_EXCLUDED_FRAC of the calibration trials excluded."""


def excluded_fraction(block):
    """Fraction of the block's outward trials with tracking lost on > 10% of their ticks
    (the exclusion rule only; no outcome is computed)."""
    tracked = np.asarray(block.rows["tracked"], bool)
    trials = block.task.trials
    if not trials:
        return 0.0
    return _excluded(tracked, [(t.onset_tick, t.end_tick) for t in trials])[1]


def _excluded(tracked, spans):
    """(excluded count, fraction) of trials (onset_tick, end_tick) with tracking lost on > 10% of their ticks."""
    if not spans:
        return 0, 0.0
    bad = int(sum(1 - tracked[a:b + 1].mean() > 0.10 for a, b in spans))
    return bad, bad / len(spans)


def calibration_quality(tracked, spans):
    """Amendment A2: the calibration block's exclusion count against CAL_EXCLUDED_FRAC (tracking only)."""
    bad, frac = _excluded(np.asarray(tracked, bool), spans)
    return {"rule": "A2 (decision log 1522338): session aborted if > 10% of calibration trials are excluded "
                    "(tracking lost on > 10% of a trial's ticks)",
            "excluded": bad, "n_trials": len(spans), "excluded_frac": frac,
            "threshold": CAL_EXCLUDED_FRAC, "pass": frac <= CAL_EXCLUDED_FRAC}


def calibration_quality_from_log(session_dir):
    """A2 from a saved session: reads only 01_calibration's trial spans and per-tick `tracked`."""
    d = Path(session_dir)
    trials = json.loads((d / "01_calibration.json").read_text())["trials"]
    with np.load(d / "01_calibration.npz") as z:
        tracked = z["tracked"].astype(bool)
    return calibration_quality(tracked, [(t["onset_tick"], t["end_tick"]) for t in trials])


def a2_reason(q):
    return (f"A2 calibration-quality rule: {q['excluded']} of {q['n_trials']} calibration trials excluded "
            f"({100 * q['excluded_frac']:.1f}% > {100 * q['threshold']:.0f}%)")


class Env:
    """What differs between a real session and a dry run."""

    def __init__(self, encoding_for_day, hand_factory, out_dir, fixed_store, resolve,
                 targets, task_params, clock_factory, renderer=None, rest=None, log=print, pre_block=None):
        self.encoding_for_day = encoding_for_day      # day -> EncodingModel
        self.hand_factory = hand_factory              # (session, block_name) -> hand source
        self.out_dir = Path(out_dir)
        self.fixed_store = Path(fixed_store)          # where S1 stores the fixed decoder
        self.resolve = resolve                        # (session, code) -> condition / decoder
        self.targets, self.task_params = targets, task_params
        self.clock_factory = clock_factory
        self.renderer = renderer
        self.rest = rest or (lambda s: None)
        self.log = log
        self.pre_block = pre_block                    # label -> None: the hand-position screen (Willa 2026-11-12)


def _calibration_trial_labels(block):
    """Per tick: the index of the outward trial in progress or last started (-1 before the first)."""
    lab = np.full(len(block.rows["tick"]), -1, dtype=np.int32)
    for t, e, info in block.task.events:
        if e == "target_on" and t + 1 < len(lab):
            lab[t + 1:] = info["trial"]
    return lab


def run_session(entry, trials, env, attempt=0):
    """attempt: 0 for the first try; a redo after an abort uses the schedule's seeds + attempt."""
    name, day, kind = entry["session"], entry["day"], entry["kind"]
    seeds = attempts.seeds_for_attempt(entry["seeds"], attempt)
    out = env.out_dir / name
    out.mkdir(parents=True, exist_ok=False)
    enc = env.encoding_for_day(day)
    rec = {"session": name, "day": day, "kind": kind, "start": datetime.now().isoformat(timespec="seconds"),
           "attempt": int(attempt), "seeds": seeds, "encoding_fingerprint": enc.fingerprint(), "blocks": []}
    t0 = time.monotonic()                          # Willa 2026-11-12: actual session length recorded
    rest_s = [0.0]

    def timed_rest():
        r0 = time.monotonic()
        env.rest(REST_S)
        rest_s[0] += time.monotonic() - r0
    head, dirty = logio.git_state()
    rec["git_head"], rec["git_dirty"] = head, dirty
    identity = {"session": name, "note": "sealed until unblinding (amendment A1)", "blocks": {}}

    def write_identity():
        (out / IDENTITY_SIDECAR).write_text(json.dumps(identity, indent=1, sort_keys=True))

    def run_block(label, mode, n, enc_seed, task_seed, decoder=None, extra=None):
        if env.renderer is not None:
            env.renderer.status = extra.get("code", "") if extra else label
        if env.pre_block is not None:
            env.pre_block(label)
        b = Block(mode, enc, enc_seed, env.hand_factory(name, label), env.targets, env.task_params, n,
                  task_seed, decoder=decoder, clock=env.clock_factory(), renderer=env.renderer,
                  meta={"session": name, "day": day, "label": label})
        b.run()
        identity["blocks"][label] = {k: b.meta.pop(k) for k in IDENTITY_KEYS if k in b.meta}
        write_identity()                           # before the block log, so no block is saved without it
        logio.save_block(b, out, label, extra)
        rec["blocks"].append({"label": label, **(extra or {}), "completed": b.meta["completed"],
                              "n_ticks": b.meta["n_ticks"],
                              "compute_ms_p999": float(np.percentile(b.rows["compute_ms"], 99.9)) if b.rows["compute_ms"] else None,
                              "late_ms_max": float(1e3 * max(b.rows["late_s"])) if b.rows["late_s"] else None,
                              # Willa 2026-11-12: missed ticks per block; > 5 is flagged
                              "missed_ticks": int((1e3 * np.asarray(b.rows["late_s"]) > config.LATENCY_GATE_MS).sum()),
                              "timing_flagged": bool((1e3 * np.asarray(b.rows["late_s"]) > config.LATENCY_GATE_MS).sum()
                                                     > config.TIMING_FLAG_MISSED_TICKS),
                              # Willa 2026-11-12 (decision log f77e6b3): encoder guard counters
                              "encoder_guard": b.meta.get("encoder_guard")})
        if b.meta.get("aborted"):
            raise SessionAborted(f"block {label}: {b.meta['aborted']}")
        return b

    env.log(f"[{name}] practice")
    run_block("00_practice", "hand", trials["practice"], seeds["practice"], seeds["tasks"][0])
    env.log(f"[{name}] calibration")
    cal = run_block("01_calibration", "hand", trials["calibration"], seeds["calibration"], seeds["tasks"][1])
    q = calibration_quality(cal.rows["tracked"], [(t.onset_tick, t.end_tick) for t in cal.task.trials])
    if not q["pass"]:                              # A2: before any decoder is fit
        env.log(f"[{name}] {a2_reason(q)}: attempt aborted")
        raise CalibrationQualityAbort(a2_reason(q))
    rec["calibration_quality"] = q
    A = cal.arrays()
    X, y, pos = A["smoothed"].astype(np.float32), A["hand_vel"].astype(np.float32), A["hand_pos"]
    cl = A["clutched"].astype(bool)
    T = len(X)

    env.log(f"[{name}] fit")
    if kind == "h11a":
        adaptive = decoders.fit(H11A_DECODER, X, y, pos, np.ones(T, bool), clutched=cl)
        if name == "S1":
            if env.fixed_store.exists():
                raise FileExistsError(f"{env.fixed_store} exists: the fixed decoder is calibrated once, in S1")
            with open(env.fixed_store, "wb") as f:
                pickle.dump({"model": adaptive.model, "keep": adaptive.keep, "cal_mean": adaptive.cal_mean,
                             "fingerprint": adaptive.fingerprint(),
                             "session": name}, f)
        with open(env.fixed_store, "rb") as f:
            st = pickle.load(f)
        fixed = decoders.ONLINE[H11A_DECODER](st["model"], st["keep"], st["cal_mean"])   # fresh EMA per session
        assert fixed.fingerprint() == st["fingerprint"]
        pool = {"fixed": fixed, "adaptive": adaptive}
        rec["fixed_fingerprint"], rec["adaptive_fingerprint"] = fixed.fingerprint(), adaptive.fingerprint()
    else:
        n_fit = int(FIT_FRACTION * T)
        fit_mask = np.zeros(T, bool)
        fit_mask[:n_fit] = True
        n_val = int(GRU_VAL_FRACTION * n_fit)
        gru_train = np.zeros(T, bool)
        gru_train[:n_fit - n_val] = True
        gru_val = np.zeros(T, bool)
        gru_val[n_fit - n_val:n_fit] = True
        held = ~fit_mask
        labels = _calibration_trial_labels(cal)
        pool, off = {}, {"y_true": y[held], "trial_of_bin": labels[held]}
        for kind_d in decoders.HYPER:
            if kind_d == "GRU":
                h = dict(decoders.HYPER["GRU"], seed=int(seeds["fit"] % 1000) + 1)
                d = decoders.fit("GRU", X, y, pos, gru_train, gru_val, hyper=h, clutched=cl)
            else:
                d = decoders.fit(kind_d, X, y, pos, fit_mask, clutched=cl)
            pred = decoders.batch_predict(d, X)[held]
            off[f"y_pred_{kind_d}"] = pred
            identity.setdefault("decoder_fingerprints", {})[kind_d] = d.fingerprint()
            pool[kind_d] = d
        np.savez_compressed(out / "02_offline.npz", **off)
        write_identity()

    n = trials["h11a_block"] if kind == "h11a" else trials["h11b_block"]
    reruns = []
    for i, code in enumerate(entry["blocks"]):
        if i:
            timed_rest()
        cond = env.resolve(name, code)
        env.log(f"[{name}] block {i + 1}/{len(entry['blocks'])}: {code}")
        label = f"{i + 3:02d}_block_{code}"
        b = run_block(label, "decoder", n, seeds["blocks"][i], seeds["tasks"][2 + i],
                      decoder=pool[cond], extra={"code": code, "block_index": i})
        if excluded_fraction(b) > RERUN_EXCLUDED_FRAC:
            reruns.append((i, code, label, cond))
    # design §5.5: a block with > 20% of its trials excluded is rerun once, at the end
    for i, code, label, cond in reruns:
        timed_rest()
        env.log(f"[{name}] rerun of block {i + 1}: {code}")
        run_block(f"{label}_rerun", "decoder", n, seeds["blocks"][i] + 1, seeds["tasks"][2 + i] + 1,
                  decoder=pool[cond], extra={"code": code, "block_index": i, "rerun_of": label})
    rec["end"] = datetime.now().isoformat(timespec="seconds")
    # Willa 2026-11-12: sessions always complete; the length is recorded, > 30 min is information only
    rec["wall_minutes"] = (time.monotonic() - t0) / 60
    rec["block_minutes"] = sum(b["n_ticks"] for b in rec["blocks"]) * config.BIN / 60
    rec["rest_minutes"] = rest_s[0] / 60
    rec["over_planning_target"] = rec["wall_minutes"] > config.SESSION_PLANNING_TARGET_MIN
    write_identity()
    rec["decoder_identity_sha256"] = hashlib.sha256((out / IDENTITY_SIDECAR).read_bytes()).hexdigest()
    (out / "session.json").write_text(json.dumps(rec, indent=1))
    return rec
