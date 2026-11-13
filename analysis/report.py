"""Outcomes and verdicts from a sessions directory (real: sessions/; dry run: scratch/.../sessions).

    python -m analysis.report --sessions sessions --schedule schedule --unblind

Without --unblind only blinded, per-code block summaries are produced. pilot/ is refused.
A block rerun under §5.5 replaces its first attempt (both stay in the logs).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis import outcomes, rules
from sim import config, guards, logio, schedule


def session_blocks(sdir):
    guards.check_not_pilot(sdir)
    blocks = {}
    for p in sorted(Path(sdir).glob("*_block_*.json")):
        doc, arrays = logio.load_block(p)
        rows = outcomes.trial_outcomes(doc, arrays)
        blocks[p.stem] = {"code": doc["meta"]["code"], "rerun_of": doc["meta"].get("rerun_of"), "rows": rows,
                          **block_timing(arrays)}
    for name, b in list(blocks.items()):
        if b["rerun_of"]:
            blocks.pop(b["rerun_of"], None)
    return blocks


def block_timing(arrays):
    """Missed ticks (started > LATENCY_GATE_MS late) and the timing flag (> TIMING_FLAG_MISSED_TICKS;
    Willa 2026-11-12, pre-registered). Every real block logs late_s."""
    n = int((np.asarray(arrays["late_s"]) * 1e3 > config.LATENCY_GATE_MS).sum())
    return {"missed_ticks": n, "timing_flagged": n > config.TIMING_FLAG_MISSED_TICKS}


def logt(rows):
    """Ordered log acquisition times of one block's kept outward trials."""
    return np.log([r["acq_time_s"] for r in rows if not r["excluded"]])


def blinded(sessions_dir):
    out = {}
    for sdir in sorted(Path(sessions_dir).iterdir()):
        if sdir.is_dir():
            out[sdir.name] = {k: {"code": b["code"], **outcomes.block_summary(b["rows"])}
                              for k, b in session_blocks(sdir).items()}
    return out


def unblinded(sessions_dir, schedule_dir, n_boot=rules.N_BOOT, modes=None, exclude_flagged=False):
    """modes: {"H11a": "confirmatory" | "estimation", "H11b": ...} from the pre-freeze power decisions.
    exclude_flagged: the pre-registered timing sensitivity (blocks with > 5 missed ticks left out)."""
    modes = modes or {"H11a": "confirmatory", "H11b": "confirmatory"}
    sched = schedule.load(schedule_dir)
    res = {"per_session": {}}
    fixed, adaptive, days = [], [], []
    s1 = s8 = None
    off, closed = {}, {}
    for e in sched["sessions"]:
        sdir = Path(sessions_dir) / e["session"]
        if not (sdir / "session.json").exists():
            continue
        blocks = session_blocks(sdir)
        res.setdefault("timing", {})[e["session"]] = {k: {"missed_ticks": b["missed_ticks"],
                                                          "timing_flagged": b["timing_flagged"]}
                                                      for k, b in blocks.items()}
        if exclude_flagged:
            blocks = {k: b for k, b in blocks.items() if not b["timing_flagged"]}
        by_cond, cells = {}, {}
        for b in blocks.values():                    # sorted by label = block order
            cond = schedule.condition_of(e["session"], b["code"], schedule_dir)
            by_cond.setdefault(cond, []).extend(b["rows"])
            cells.setdefault(cond, []).append(logt(b["rows"]))
        res["per_session"][e["session"]] = {"day": e["day"],
                                            **{c: outcomes.block_summary(r) for c, r in by_cond.items()}}
        if e["kind"] == "h11a":
            if e["session"] == "S8":
                s8 = cells
                continue
            if e["session"] == "S1":
                s1 = cells
            days.append(e["day"])
            fixed.append(cells["fixed"])
            adaptive.append(cells["adaptive"])
        else:
            z = np.load(sdir / "02_offline.npz")
            for d in ("Wiener", "Kalman", "GRU"):
                off.setdefault(d, []).append((z["y_true"], z[f"y_pred_{d}"], z["trial_of_bin"]))
                closed.setdefault(d, []).append(cells[d])
    if len(days) == 7:
        res["H11a"] = rules.h11a(days, fixed, adaptive, n_boot=n_boot, mode=modes["H11a"])
        res["H11a_sensitivity_descriptive"] = {L: {k: v[k] for k in ("verdict", "ci95_fixed", "ci90_adaptive", "ci95_diff")}
                                               for L, v in rules.sensitivity(rules.h11a, days, fixed, adaptive, n_boot=n_boot, mode=modes["H11a"]).items()}
        if s8 is not None:
            res["H11a"]["learning_check"] = {c: rules.learning_check(s1[c], s8[c], n_boot=n_boot)
                                             for c in ("fixed", "adaptive")}
    # every scheduled C session complete (C1-C3 since 2026-11-12, decision log 014641b)
    if off and len(off.get("Wiener", [])) == sum(e["kind"] == "h11b" for e in sched["sessions"]):
        res["H11b"] = rules.h11b(off, closed, n_boot=n_boot, mode=modes["H11b"])
        res["H11b_sensitivity_descriptive"] = {L: {"verdict": v["verdict"], "pairs": v["pairs"]}
                                               for L, v in rules.sensitivity(rules.h11b, off, closed, n_boot=n_boot, mode=modes["H11b"]).items()}
    if not exclude_flagged:
        res["timing_sensitivity"] = timing_sensitivity(sessions_dir, schedule_dir, res["timing"], n_boot, modes)
    return res


def timing_sensitivity(sessions_dir, schedule_dir, timing, n_boot, modes):
    """Pre-registered (Willa 2026-11-12): H11a and H11b again without the flagged blocks; the
    primary analysis includes them."""
    flagged = sorted(f"{s}/{k}" for s, bl in timing.items() for k, v in bl.items() if v["timing_flagged"])
    if not flagged:
        return {"flagged_blocks": [], "note": "no flagged block: identical to the primary analysis"}
    out = {"flagged_blocks": flagged}
    try:
        alt = unblinded(sessions_dir, schedule_dir, n_boot=n_boot, modes=modes, exclude_flagged=True)
    except KeyError as e:
        return {**out, "not_computable": f"a session has no unflagged block of condition {e}"}
    for h in ("H11a", "H11b"):
        out[h] = alt.get(h, {"not_computable": "fewer sessions than the analysis needs"})
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--schedule", required=True)
    ap.add_argument("--unblind", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    guards.install_write_guard()
    res = unblinded(a.sessions, a.schedule) if a.unblind else blinded(a.sessions)
    text = json.dumps(_jsonable(res), indent=1)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
