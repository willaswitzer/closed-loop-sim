"""J-S step 3 (spec experiment-js-v2, frozen 56cb8d3bd028): fit the two new cells and check
convergence of all four models. Requires K2 and K1 (v2) to have passed (their committed outputs:
checks/js_k2_replay_v2.json, checks/js_k1_v2.json).

v2: the existing cells are J's stored models (never refits). Each new cell is fit TWICE, each fit in
its own process; the two must be bit-identical (fingerprint, and b, W, A, rho array_equal), or the
run stops (exit 1) with nothing saved. The first fit is the one saved and used.

New cells: (day 0, S508) and (day 508, S0), fit by js_common.fit_fixed_structure (the existing
fitting code, structure fixed). Saved to models/encoding_js/ (never in the session manifest).
Convergence (spec): (1) fit returned without exception; (2) finite parameters and 0 < rho < 1;
(3) max |Newton step| at the returned GLM coefficients < 1e-6. A failed new fit is reported as
"not fit" and NOT retried. The two existing models get criteria 2-3 as a reference.

    python -m analysis.js_fit          -> models/encoding_js/*.npz, checks/js_convergence.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from analysis import js_common as js
from sim import config, guards
from sim.encoding import EncodingModel

OUT = config.ROOT / "checks" / "js_convergence.json"


PARAMS = ("b", "W", "A", "rho")


def fit_worker(day, sname, out_stem):
    """One fixed-structure fit in its own process: saves out_stem.npz, or out_stem.json with the error."""
    guards.install_write_guard()
    js.check_spec_and_tree()
    S = js.structures()
    try:
        m = js.fit_fixed_structure(day, S[sname])
    except Exception as e:                              # criterion 1
        Path(out_stem + ".json").write_text(json.dumps({"error": f"{type(e).__name__}: {e}",
                                                        "traceback": traceback.format_exc()}))
        return
    m.meta["js_structure"] = sname
    m.meta["js_spec_sha256"] = js.SPEC_SHA256
    m.save(out_stem + ".npz")


def fit_twice(day, sname, tmp):
    """Returns (model or None, error or None, pair record). Exits 1 if the two fits differ."""
    results = []
    for rep in (1, 2):
        stem = str(tmp / f"day{day}_{sname}_fit{rep}")
        r = subprocess.run([sys.executable, "-m", "analysis.js_fit", "--fit-worker", str(day), sname, stem],
                           cwd=config.ROOT)
        if r.returncode != 0:
            sys.exit(f"fit worker day {day} {sname} fit {rep} crashed (exit {r.returncode})")
        if Path(stem + ".npz").exists():
            results.append(("model", EncodingModel.load(stem + ".npz")))
        else:
            results.append(("error", json.loads(Path(stem + ".json").read_text())))
    (k1, v1), (k2, v2) = results
    pair = {"fits": 2}
    if k1 == "model" and k2 == "model":
        same = bool(v1.fingerprint() == v2.fingerprint() and all(np.array_equal(getattr(v1, k), getattr(v2, k)) for k in PARAMS))
        pair.update({"fingerprints": [v1.fingerprint(), v2.fingerprint()], "bit_identical": same})
        return (v1 if same else None), None, pair
    if k1 == "error" and k2 == "error":
        same = v1["error"] == v2["error"]
        pair.update({"errors": [v1["error"], v2["error"]], "bit_identical": same})
        return None, (v1 if same else None), pair
    pair.update({"outcomes": [k1, k2], "bit_identical": False})
    return None, None, pair


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    tmp = Path(tempfile.mkdtemp(prefix="js_fit_"))
    for name in ("js_k2_replay_v2.json", "js_k1_v2.json"):
        r = json.loads((config.ROOT / "checks" / name).read_text())
        if not r["pass"]:
            raise SystemExit(f"{name} did not pass; J-S stops")
    cells = []
    to_save = []          # saved only after every fit has run: a file written earlier would dirty the tree for the next worker
    for day, sname in js.CELLS:
        row = {"day": day, "structure": sname, "existing": (day, sname) in js.EXISTING}
        if row["existing"]:
            m = js.load_cell(day, sname)
            row["fit_returned"] = True
        else:
            m, err, pair = fit_twice(day, sname, tmp)
            row["two_fits"] = pair
            if not pair["bit_identical"]:
                row["status"] = "STOP: the two fits are not bit-identical"
                cells.append(row)
                OUT.write_text(json.dumps({"step": "J-S fits (STOPPED)", "spec_sha256": js.SPEC_SHA256,
                                           "git_head": head, "git_dirty": dirty, "cells": cells}, indent=1) + "\n")
                print(f"day {day} {sname}: two fits not bit-identical; J-S stops", flush=True)
                sys.exit(1)
            if m is not None:
                row["fit_returned"] = True
            else:
                row["fit_returned"] = False
                row["error"] = err["error"]
                row["traceback"] = err["traceback"]
        if m is not None:
            row.update(js.convergence(m, day))
            row["fingerprint"] = m.fingerprint()
            row["terms"], row["tau"], row["L"], row["k"] = list(m.terms), int(m.tau), int(m.n_lags), int(m.A.shape[1])
            row["converged"] = bool(row["fit_returned"] and row["converged_2_3"])
            if not row["existing"]:
                if row["converged"]:
                    to_save.append((m, day, sname))
                    row["saved"] = str(js.model_path(day, sname).relative_to(config.ROOT))
                else:
                    row["status"] = "not fit (did not converge)"
        else:
            row["converged"] = False
            row["status"] = "not fit (fit raised)"
        cells.append(row)
        print(f"day {day} {sname}: existing {row['existing']} converged {row['converged']} "
              f"max_step {row.get('max_newton_step')}", flush=True)
    res = {"step": "J-S fits and convergence", "spec_sha256": js.SPEC_SHA256, "git_head": head, "git_dirty": dirty,
           "expected_cells": 4, "cells": cells}
    if len(cells) != 4:
        sys.exit("expected 4 cells")
    js.JS_DIR.mkdir(parents=True, exist_ok=True)
    for m, day, sname in to_save:
        m.save(js.model_path(day, sname))
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-worker", nargs=3, metavar=("DAY", "SNAME", "OUT_STEM"))
    a = ap.parse_args()
    if a.fit_worker:
        fit_worker(int(a.fit_worker[0]), a.fit_worker[1], a.fit_worker[2])
    else:
        main()
