"""J-S known answer K1, v2 (spec experiment-js-v2, frozen 56cb8d3bd028): fixed-structure reproduction
within tolerance. Checks the fitting METHOD, not outcomes; nothing here is a J-S cell.

THE NEURAL ACTIVITY IS SIMULATED. For each existing cell, (day 0, S0) and (day 508, S508), the
fixed-structure call (js_common.fit_fixed_structure, unchanged) is run twice, each refit in its own
process (default threading), and the stored model's gates are computed in a third process; the
workers are checks/js_k1_diagnose.py's (committed at da118ad). K1 passes only if, for both cells:
  1. each refit is within relative 1e-10 of the stored model for each of b, W, A, rho
     (max |d| / max |stored|), with the same structure and silent channels;
  2. every G1-G5 number of each refit equals the stored model's (same run) at 3 decimals;
  3. each refit's G1-G5 pass/fail equals the stored model's;
  4. the two refits are bit-identical (fingerprint, and b, W, A, rho array_equal).
Any failure: exit 1; nothing new is fit.

    python -m checks.js_k1_v2          -> checks/js_k1_v2.json
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import js_common as js
from checks import js_k1_diagnose as diag
from sim import build_encoding, config, guards
from sim.encoding import EncodingModel

OUT = config.ROOT / "checks" / "js_k1_v2.json"
TOL = 1e-10
EXPECTED_CELLS = 2
EXPECTED_REFITS = 4
PARAMS = ("b", "W", "A", "rho")


def run_worker(day, sname, kind, tag, outdir):
    env = dict(os.environ)
    env["JS_DIAG_TAG"] = tag
    r = subprocess.run([sys.executable, "-m", "checks.js_k1_diagnose", "--worker", str(day), sname, kind, str(outdir)],
                       env=env, cwd=config.ROOT, stdout=subprocess.DEVNULL)
    if r.returncode != 0:
        sys.exit(f"K1 worker day {day} {sname} {kind} {tag} failed (exit {r.returncode})")
    stem = outdir / f"day{day}_{sname}_{kind}_{tag}"
    return json.loads(stem.with_suffix(".json").read_text()), EncodingModel.load(stem.with_suffix(".npz"))


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    outdir = Path(tempfile.mkdtemp(prefix="js_k1_v2_"))
    cells = []
    n_refits = 0
    for (day, sname), fp in js.EXISTING.items():
        stored = build_encoding.load_for_day(day)
        if stored.fingerprint() != fp:
            sys.exit(f"stored model day {day} fingerprint changed")
        srec, _ = run_worker(day, sname, "stored", "k1v2", outdir)
        refits = []
        for rep in (1, 2):
            rec, m = run_worker(day, sname, "refit", f"k1v2_{rep}", outdir)
            n_refits += 1
            p = diag._param_diffs(m, stored)
            g = diag._gate_diffs(rec["gates"], srec["gates"])
            c1 = bool(p["structure_identical"] and p["silent_identical"]
                      and all(p[k]["shape_equal"] and p[k]["max_rel_scale"] <= TOL for k in PARAMS))
            c2 = len(g["changed_at_3_decimals"]) == 0
            c3 = rec["gates_pass"] == srec["gates_pass"]
            refits.append({"rep": rep, "fingerprint": rec["fingerprint"], "model": m,
                           "max_rel_scale": {k: p[k].get("max_rel_scale") for k in PARAMS},
                           "structure_identical": p["structure_identical"], "silent_identical": p["silent_identical"],
                           "gate_numbers_compared": g["n_numbers"], "gate_max_abs": g["max_abs"],
                           "gates_changed_at_3_decimals": g["changed_at_3_decimals"],
                           "gates_pass": rec["gates_pass"], "c1_params_within_tol": c1,
                           "c2_gate_numbers_3dp": c2, "c3_pass_fail_same": c3})
            print(f"day {day} {sname} refit {rep}: c1 {c1} c2 {c2} c3 {c3}", flush=True)
        a, b = refits[0]["model"], refits[1]["model"]
        c4 = bool(a.fingerprint() == b.fingerprint() and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in PARAMS))
        for r in refits:
            del r["model"]
        ok = bool(c4 and all(r["c1_params_within_tol"] and r["c2_gate_numbers_3dp"] and r["c3_pass_fail_same"]
                             for r in refits))
        cells.append({"day": day, "structure": sname, "stored_fingerprint": fp, "stored_gates_pass": srec["gates_pass"],
                      "refits": refits, "c4_refits_bit_identical": c4, "pass": ok})
        print(f"day {day} {sname}: c4 {c4}; cell pass {ok}", flush=True)
    n_pass = sum(1 for c in cells if c["pass"])
    res = {"check": "J-S K1 v2: fixed-structure reproduction within tolerance (checks the method, not outcomes)",
           "spec_sha256": js.SPEC_SHA256, "git_head": head, "git_dirty": dirty, "tolerance_max_rel_scale": TOL,
           "expected_cells": EXPECTED_CELLS, "expected_refits": EXPECTED_REFITS, "cells_checked": len(cells),
           "refits": n_refits, "cells_pass": n_pass,
           "pass": bool(len(cells) == EXPECTED_CELLS and n_refits == EXPECTED_REFITS and n_pass == EXPECTED_CELLS),
           "cells": cells}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"K1 v2: {n_pass} of {len(cells)} cells pass (expected {EXPECTED_CELLS}); {n_refits} refits; pass {res['pass']}")
    if not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
