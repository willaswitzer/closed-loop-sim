"""Per-cell outcomes of the effect update (Willa 2026-11-12), information only.

Re-runs checks/effect_update.py's four cells (fixed/adaptive x day 0/LATE_DAY) with the same seeds
(deterministic; tests/test_effect_update.py checks order-independence and bit-identity) and reports
per cell: success rate, fraction of kept outward trials at the 10 s timeout (failures are scored at
the timeout), median acquisition time T. It refuses unless its cell means equal the committed
checks/effect_update.json exactly. If any cell has > 20% timeouts, the censoring sentence is added
to effect_update.json's information-only label (that field only; everything else is checked unchanged).

    python checks/effect_cells.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis import outcomes, rules  # noqa: E402
from sim import build_encoding, config, data, guards, hands, logio  # noqa: E402
from sim.loop import Block  # noqa: E402

OUT = config.ROOT / "checks" / "effect_cells.json"
EFFECT = config.ROOT / "checks" / "effect_update.json"
LIMIT = 0.20
CENSOR = ("Delta in log T is censored at the 10 s timeout (failed trials are scored at the timeout), "
          "so it understates the effect.")


def _eu():
    spec = importlib.util.spec_from_file_location("effect_update", config.ROOT / "checks" / "effect_update.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    guards.install_write_guard()
    eu = _eu()
    guards.check_day(eu.LATE_DAY)
    head, dirty = logio.git_state()
    committed = json.loads(EFFECT.read_text())
    timeout = config.TASK["timeout_s"]
    rows_by_cell = {}

    def closed_loop(enc, dec, seed, targets, P, n_blocks=eu.N_BLOCKS, n_trials=eu.BLOCK_TRIALS):
        cell, rows_all = [], []
        for k in range(n_blocks):
            s = seed + k
            b = Block("decoder", enc, s, hands.SimulatedUser(s), targets, P, n_trials, s, decoder=dec).run()
            rows = outcomes.trial_outcomes({"meta": {"task_params": P}, "trials": b.trials()}, b.arrays())
            kept = [r for r in rows if not r["excluded"]]
            cell.append(np.log([r["acq_time_s"] for r in kept]))
            rows_all += kept
        rows_by_cell[seed] = rows_all
        return cell

    eu.closed_loop = closed_loop                                    # same body as eu.closed_loop, keeps the rows
    enc0, encl = build_encoding.load_for_day(0), build_encoding.load_for_day(eu.LATE_DAY)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    cells, _ = eu.simulate_effect(enc0, encl, targets, P)
    means = {k: rules.cell_mean(c) for k, c in cells.items()}
    if means != committed["effect"]["cell_means"]:
        raise SystemExit(f"cell means differ from checks/effect_update.json: {means} vs "
                         f"{committed['effect']['cell_means']}: stop")
    seed_of = {"F_0": eu.SEED_BASE + 100, "A_0": eu.SEED_BASE + 200,
               "F_late": eu.SEED_BASE + 300, "A_late": eu.SEED_BASE + 400}
    per = {}
    for k in eu.CELL_ORDER:
        rows = rows_by_cell[seed_of[k]]
        t = np.array([r["acq_time_s"] for r in rows])
        succ = np.array([r["success"] for r in rows])
        per[k] = {"n_trials": len(rows), "success_rate": float(succ.mean()),
                  "timeout_frac": float(np.mean(~succ & (t >= timeout))), "median_T_s": float(np.median(t)),
                  "mean_log_T": means[k]}
    censored = any(v["timeout_frac"] > LIMIT for v in per.values())
    res = {"status": committed["status"] + (" " + CENSOR if censored else ""), "git_head": head, "git_dirty": dirty,
           "late_day": eu.LATE_DAY, "cells": per, "delta": committed["effect"]["delta"],
           "ci95": committed["effect"]["ci95"], "censored_over_20pct": censored,
           "matches_effect_update_cell_means": True}
    OUT.write_text(json.dumps(res, indent=1))
    if censored and CENSOR not in committed["status"]:
        before = dict(committed)
        committed["status"] = res["status"]
        assert {k: v for k, v in committed.items() if k != "status"} == {k: v for k, v in before.items() if k != "status"}
        EFFECT.write_text(json.dumps(committed, indent=1, default=str))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
