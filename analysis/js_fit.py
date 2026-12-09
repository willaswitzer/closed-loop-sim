"""J-S step 3 (spec experiment-js-v1, frozen b7b9a8934158): fit the two new cells and check
convergence of all four models. Requires K1 and K2 to have passed (their committed outputs).

New cells: (day 0, S508) and (day 508, S0), fit by js_common.fit_fixed_structure (the existing
fitting code, structure fixed). Saved to models/encoding_js/ (never in the session manifest).
Convergence (spec): (1) fit returned without exception; (2) finite parameters and 0 < rho < 1;
(3) max |Newton step| at the returned GLM coefficients < 1e-6. A failed new fit is reported as
"not fit" and NOT retried. The two existing models get criteria 2-3 as a reference.

    python -m analysis.js_fit          -> models/encoding_js/*.npz, checks/js_convergence.json
"""
import json
import sys
import traceback

from analysis import js_common as js
from sim import config, guards

OUT = config.ROOT / "checks" / "js_convergence.json"


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    for name in ("js_k2_replay.json", "js_k1_reproduce.json"):
        r = json.loads((config.ROOT / "checks" / name).read_text())
        if not r["pass"]:
            raise SystemExit(f"{name} did not pass; J-S stops")
    S = js.structures()
    js.JS_DIR.mkdir(parents=True, exist_ok=True)
    cells = []
    for day, sname in js.CELLS:
        row = {"day": day, "structure": sname, "existing": (day, sname) in js.EXISTING}
        if row["existing"]:
            m = js.load_cell(day, sname)
            row["fit_returned"] = True
        else:
            try:
                m = js.fit_fixed_structure(day, S[sname])
                m.meta["js_structure"] = sname
                m.meta["js_spec_sha256"] = js.SPEC_SHA256
                row["fit_returned"] = True
            except Exception as e:                      # criterion 1
                m = None
                row["fit_returned"] = False
                row["error"] = f"{type(e).__name__}: {e}"
                row["traceback"] = traceback.format_exc()
        if m is not None:
            row.update(js.convergence(m, day))
            row["fingerprint"] = m.fingerprint()
            row["terms"], row["tau"], row["L"], row["k"] = list(m.terms), int(m.tau), int(m.n_lags), int(m.A.shape[1])
            row["converged"] = bool(row["fit_returned"] and row["converged_2_3"])
            if not row["existing"]:
                if row["converged"]:
                    m.save(js.model_path(day, sname))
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
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"saved {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
