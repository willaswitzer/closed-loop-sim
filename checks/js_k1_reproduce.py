"""J-S known answer K1 (spec experiment-js-v1, frozen b7b9a8934158): fixed-structure reproduction.

The fixed-structure call (build_encoding.build's EncodingModel.fit with one-element grids) at the
two existing cells must reproduce their fingerprints exactly: (day 0, S0) e0207512cab1c107 and
(day 508, S508) 4afd22c5f9e9a87d. Any mismatch: stop (exit 1); nothing new is fit.

    python -m checks.js_k1_reproduce   -> checks/js_k1_reproduce.json
"""
import json
import sys

from analysis import js_common as js
from sim import config, guards

OUT = config.ROOT / "checks" / "js_k1_reproduce.json"
EXPECTED = 2


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    S = js.structures()
    rows = []
    n_ok = 0
    for (day, sname), fp in js.EXISTING.items():
        m = js.fit_fixed_structure(day, S[sname])
        ok = m.fingerprint() == fp
        if ok:
            n_ok += 1
        rows.append({"day": day, "structure": sname, "structure_values": {"terms": list(S[sname]["terms"]), "tau": S[sname]["tau"],
                     "L": S[sname]["L"], "k": S[sname]["k"]}, "expected_fingerprint": fp,
                     "refit_fingerprint": m.fingerprint(), "identical": ok})
        print(f"day {day} {sname}: refit {m.fingerprint()} expected {fp} identical {ok}", flush=True)
    res = {"check": "J-S K1 fixed-structure reproduction", "spec_sha256": js.SPEC_SHA256, "git_head": head,
           "git_dirty": dirty, "expected": EXPECTED, "checked": len(rows), "identical": n_ok,
           "pass": bool(len(rows) == EXPECTED and n_ok == EXPECTED), "cells": rows}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"K1: {n_ok} of {len(rows)} identical (expected {EXPECTED}); pass {res['pass']}")
    if not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
