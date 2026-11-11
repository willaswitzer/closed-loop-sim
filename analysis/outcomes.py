"""Per-trial and per-block outcomes (design §4), computed from the block logs only.

Per outward trial:
  acq_time_s     target onset -> the entry that began the successful hold; a failed trial
                 is assigned the timeout (J-11 censoring)
  success        acquired before the timeout
  path_eff       (distance from the cursor at onset to the target EDGE) / (cursor path length
                 from onset to acquisition); successful trials only; NaN if the cursor was
                 already within the target at onset
  fitts_id       log2(1 + D / W): D = onset cursor -> target centre, W = target diameter
  trial_time_s   onset -> trial end (acquisition + hold, or the timeout)
  excluded       tracking lost on > 10% of the trial's ticks (design §5.5)
  n_clutches     clutch engagements during the trial (onset -> end; one already engaged at
                 onset counts) (J-20, secondary; acquisition time includes clutch time)
  clutch_time_s  time spent clutched during the trial
Per block (excluded trials left out):
  mean_log_t     mean of log(acq_time_s) over all outward trials (J-11)
  success_rate, path_eff (mean over successes), bps (Fitts throughput: sum of fitts_id over
  successes / sum of trial_time_s over all trials), clutches_per_trial, clutch_time_s
  (mean per trial), n, n_excluded
"""
import numpy as np

DT = 0.02
EXCLUDE_TRACKING_FRAC = 0.10


def trial_outcomes(doc, arrays):
    p = doc["meta"]["task_params"]
    r_t, timeout = p["target_radius_cm"], p["timeout_s"]
    cursor, tracked = arrays["cursor"], arrays["tracked"]
    out = []
    for tr in doc["trials"]:
        on, end = tr["onset_tick"], tr["end_tick"]
        tgt = np.asarray(tr["target_xy"])
        c0 = cursor[on - 1] if on > 0 else np.zeros(2)          # cursor at target onset
        D = float(np.hypot(*(tgt - c0)))
        ticks = slice(on, end + 1)
        lost = 1.0 - float(np.mean(tracked[ticks])) if end >= on else 0.0
        row = {"trial": tr["index"], "target_id": tr["target_id"], "success": bool(tr["success"]),
               "fitts_id": float(np.log2(1 + D / (2 * r_t))),
               "trial_time_s": (end - on + 1) * DT, "tracking_lost_frac": lost,
               "excluded": lost > EXCLUDE_TRACKING_FRAC, "n_entries": len(tr["entry_ticks"])}
        cl = np.asarray(arrays["clutched"][ticks], bool) if "clutched" in arrays and end >= on else np.zeros(0, bool)
        row["n_clutches"] = int(cl[:1].sum() + (cl[1:] & ~cl[:-1]).sum())
        row["clutch_time_s"] = float(cl.sum() * DT)
        if tr["success"]:
            acq = tr["acquire_tick"]
            row["acq_time_s"] = (acq - on) * DT
            seg = np.vstack([c0[None], cursor[on:acq + 1]])
            path = float(np.sum(np.hypot(*np.diff(seg, axis=0).T)))
            straight = D - r_t
            row["path_eff"] = straight / path if straight > 0 and path > 0 else float("nan")
        else:
            row["acq_time_s"] = timeout
            row["path_eff"] = float("nan")
        out.append(row)
    return out


def block_summary(rows):
    kept = [r for r in rows if not r["excluded"]]
    n = len(kept)
    if n == 0:
        return {"n": 0, "n_excluded": len(rows)}
    t = np.array([r["acq_time_s"] for r in kept])
    succ = np.array([r["success"] for r in kept])
    pe = np.array([r["path_eff"] for r in kept if r["success"]])
    ids = np.array([r["fitts_id"] for r in kept])
    tt = np.array([r["trial_time_s"] for r in kept])
    return {"n": n, "n_excluded": len(rows) - n,
            "mean_log_t": float(np.mean(np.log(t))),
            "success_rate": float(succ.mean()),
            "path_eff": float(np.nanmean(pe)) if np.isfinite(pe).any() else float("nan"),
            "bps": float(ids[succ].sum() / tt.sum()),
            "clutches_per_trial": float(np.mean([r["n_clutches"] for r in kept])),
            "clutch_time_s": float(np.mean([r["clutch_time_s"] for r in kept]))}
