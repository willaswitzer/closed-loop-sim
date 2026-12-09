"""J-S K1 diagnosis (Willa, 2026-12-09), DESCRIPTIVE: why the fixed-structure refit did not reproduce
the two existing encoding models' fingerprints (checks/js_k1_reproduce.json, abd1ed7).

THE NEURAL ACTIVITY IS SIMULATED. No new J-S cell is fit and no J-S outcome is computed: only the two
existing cells, (day 0, S0) and (day 508, S508), are refit with js_common.fit_fixed_structure
(unchanged), each twice single-threaded (OMP/MKL/OPENBLAS/VECLIB_MAXIMUM_THREADS = 1) and twice with
default threading, every refit in its own process. numpy and scipy use Apple Accelerate here
(VECLIB_MAXIMUM_THREADS is its control; threadpoolctl cannot report Accelerate's threads, so each
worker records its environment and threadpool_info()).

Per refit: b, W, A, rho against the stored model and against the other refits (max absolute
difference; max scale-relative difference = max|d| / max|stored|; max elementwise relative difference
over nonzero stored entries; number of differing elements); fingerprint; G1-G5 numbers (the gates of
checks/encoding_known_answer.py via checks/js_gates.run_gates, written to a temp dir) against the
stored model's gates computed in the same threading mode, compared at 3 decimals; the convergence
path: fit_poisson's iteration count and per-iteration max |step| (from an instrumented copy run on the
same inputs, checked bit-identical to sim's fit_poisson output), input hashes, and the meta the fit
records (selection log-likelihood, FA log-likelihoods, rho, the bisection path of A's scale) against
the stored model's meta.

Classification (stated before running):
  (a) every single-threaded refit's fingerprint equals the stored one;
  (b) not (a); every refit has the stored structure and silent set, every parameter's max
      scale-relative difference from the stored model is <= 1e-9, and no gate number changes at 3
      decimals (refit vs stored, same threading mode);
  (c) otherwise.

    python -m checks.js_k1_diagnose    -> checks/js_k1_diagnose.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
CELLS = [(0, "S0"), (508, "S508")]
MODES = ("single", "default")
REPS = (1, 2)
EXPECTED_REFITS = len(CELLS) * len(MODES) * len(REPS)       # 8
NOISE_REL = 1e-9
PARAMS = ("b", "W", "A", "rho")


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _instrumented_fit_poisson(Phi, Y, ridge, n_iter, tol):
    """A copy of sim.encoding.fit_poisson that records max |step| per iteration."""
    T, p = Phi.shape
    X = np.column_stack([np.ones(T), Phi])
    C = Y.shape[1]
    beta = np.zeros((C, p + 1))
    beta[:, 0] = np.log(np.maximum(Y.mean(0), 1e-8))
    P = ridge * np.eye(p + 1)
    P[0, 0] = 0.0
    steps = []
    for _ in range(n_iter):
        eta = np.clip(X @ beta.T, -30, 10)
        mu = np.exp(eta)
        grad = X.T @ (Y - mu) - (P @ beta.T)
        step = np.zeros_like(beta)
        for c in range(C):
            H = (X * mu[:, c:c + 1]).T @ X + P
            step[c] = np.linalg.solve(H, grad[:, c])
        beta += step
        steps.append(float(np.max(np.abs(step))))
        if np.max(np.abs(step)) < tol:
            break
    return beta[:, 0], beta[:, 1:], steps


def _numbers(obj, prefix=""):
    """Flatten the numeric scalars (and numeric lists) of a gate result; bools are skipped."""
    out = {}
    if isinstance(obj, dict):
        for k in sorted(obj):
            out.update(_numbers(obj[k], f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i in range(len(obj)):
            out.update(_numbers(obj[i], f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def worker(day, sname, kind, outdir):
    """kind: 'refit' (fixed-structure refit, then its gates) or 'stored' (gates of the stored model)."""
    from analysis import js_common as js
    from checks import js_gates
    from sim import build_encoding, encoding, guards
    import threadpoolctl
    guards.install_write_guard()
    js.check_spec_and_tree()
    rec = {"day": day, "structure": sname, "kind": kind, "pid": os.getpid(),
           "env": {v: os.environ.get(v) for v in THREAD_VARS}}
    t0 = time.time()
    if kind == "refit":
        calls = []
        orig = encoding.fit_poisson

        def recorded(Phi, Y, ridge=encoding.RIDGE, n_iter=50, tol=1e-8):
            b, W = orig(Phi, Y, ridge, n_iter, tol)
            b2, W2, steps = _instrumented_fit_poisson(Phi, Y, ridge, n_iter, tol)
            calls.append({"phi_sha": _sha(Phi), "y_sha": _sha(Y), "n_iter": len(steps), "max_step_per_iter": steps,
                          "final_step_below_tol": bool(steps[-1] < tol), "instrumented_copy_identical":
                          bool(np.array_equal(b, b2) and np.array_equal(W, W2))})
            return b, W

        encoding.fit_poisson = recorded
        try:
            S = js.structures()
            m = js.fit_fixed_structure(day, S[sname])
        finally:
            encoding.fit_poisson = orig
        rec["fit_poisson_calls"] = calls
        rec["fit_seconds"] = time.time() - t0
    else:
        m = build_encoding.load_for_day(day)
    rec["fingerprint"] = m.fingerprint()
    rec["structure_values"] = {"terms": list(m.terms), "tau": int(m.tau), "L": int(m.n_lags), "k": int(m.A.shape[1])}
    rec["meta"] = {k: m.meta.get(k) for k in ("selection_ll", "k_ll", "rho", "refine_scales")}
    rec["threadpool_info"] = threadpoolctl.threadpool_info()
    g = js_gates.run_gates(m, day)
    if g["encoding_fingerprint"] != m.fingerprint():
        raise SystemExit("gate run used a different model")
    rec["gates"] = {k: g[k] for k in js_gates.GATES}
    rec["gates_pass"] = {k: bool(g[k]["pass"]) for k in js_gates.GATES}
    rec["seconds"] = time.time() - t0
    tag = f"day{day}_{sname}_{kind}_{os.environ.get('JS_DIAG_TAG', '')}"
    m.save(Path(outdir) / f"{tag}.npz")
    (Path(outdir) / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")


def _diff(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        return {"shape_equal": False, "shape": [list(x.shape), list(y.shape)]}
    d = np.abs(x - y)
    scale = float(np.max(np.abs(y))) if y.size else 0.0
    nz = y != 0
    elem = float(np.max(d[nz] / np.abs(y[nz]))) if np.any(nz) else 0.0
    return {"shape_equal": True, "identical": bool(np.array_equal(x, y)), "n_differing": int(np.sum(x != y)),
            "n": int(x.size), "max_abs": float(np.max(d)) if d.size else 0.0,
            "max_rel_scale": float(np.max(d) / scale) if (d.size and scale > 0) else 0.0, "max_rel_elem": elem}


def _param_diffs(m1, m2):
    out = {}
    for k in PARAMS:
        out[k] = _diff(getattr(m1, k), getattr(m2, k))
    out["silent_identical"] = bool(np.array_equal(m1.silent, m2.silent))
    out["structure_identical"] = bool(m1.terms == m2.terms and m1.tau == m2.tau and m1.n_lags == m2.n_lags
                                      and m1.A.shape == m2.A.shape)
    return out


def _gate_diffs(ga, gb):
    a, b = _numbers(ga), _numbers(gb)
    changed = []
    max_abs = 0.0
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            changed.append({"key": k, "a": a.get(k), "b": b.get(k)})
            continue
        if not (np.isfinite(a[k]) and np.isfinite(b[k])):
            if not (np.isnan(a[k]) and np.isnan(b[k])) and a[k] != b[k]:
                changed.append({"key": k, "a": a[k], "b": b[k]})
            continue
        max_abs = max(max_abs, abs(a[k] - b[k]))
        if round(a[k], 3) != round(b[k], 3):
            changed.append({"key": k, "a": a[k], "b": b[k]})
    return {"n_numbers": len(a), "max_abs": max_abs, "changed_at_3_decimals": changed}


def _meta_diffs(ma, mb):
    out = {}
    out["rho_abs"] = abs(float(ma["rho"]) - float(mb["rho"]))
    sel_a, sel_b = ma["selection_ll"], mb["selection_ll"]
    common = sorted(set(sel_a) & set(sel_b))
    out["selection_ll_common_keys"] = common
    out["selection_ll_abs"] = {k: abs(sel_a[k] - sel_b[k]) for k in common}
    kk = sorted(set(ma["k_ll"]) & set(mb["k_ll"]))
    out["k_ll_abs"] = {k: abs(ma["k_ll"][k] - mb["k_ll"][k]) for k in kk}
    ra, rb = ma["refine_scales"], mb["refine_scales"]
    out["bisection_points_equal"] = bool([p[0] for p in ra] == [p[0] for p in rb])
    out["bisection_chosen_equal"] = bool(min(ra, key=lambda x: abs(x[1]))[0] == min(rb, key=lambda x: abs(x[1]))[0])
    out["bisection_f_max_abs"] = max(abs(p[1] - q[1]) for p, q in zip(ra, rb)) if len(ra) == len(rb) else None
    return out


def main():
    from analysis import js_common as js
    from sim import build_encoding, config, guards
    from sim.encoding import EncodingModel
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    outdir = Path(tempfile.mkdtemp(prefix="js_k1_diag_"))
    print(f"worker outputs in {outdir}", flush=True)
    runs = []
    for day, sname in CELLS:
        for mode in MODES:
            jobs = [("stored", "")] + [("refit", str(r)) for r in REPS]
            for kind, rep in jobs:
                env = dict(os.environ)
                for v in THREAD_VARS:
                    env.pop(v, None)
                if mode == "single":
                    for v in THREAD_VARS:
                        env[v] = "1"
                env["JS_DIAG_TAG"] = f"{mode}{rep}"
                t0 = time.time()
                r = subprocess.run([sys.executable, "-m", "checks.js_k1_diagnose", "--worker", str(day), sname, kind,
                                    str(outdir)], env=env, cwd=config.ROOT)
                if r.returncode != 0:
                    sys.exit(f"worker day {day} {sname} {kind} {mode}{rep} failed (exit {r.returncode})")
                runs.append({"day": day, "structure": sname, "kind": kind, "mode": mode, "rep": rep,
                             "tag": f"day{day}_{sname}_{kind}_{mode}{rep}"})
                print(f"day {day} {sname} {kind} {mode}{rep}: done ({time.time() - t0:.0f} s)", flush=True)
    n_refits = sum(1 for r in runs if r["kind"] == "refit")
    if n_refits != EXPECTED_REFITS:
        sys.exit(f"{n_refits} refits, expected {EXPECTED_REFITS}")

    cells = []
    for day, sname in CELLS:
        stored = build_encoding.load_for_day(day)
        stored_fp = js.EXISTING[(day, sname)]
        if stored.fingerprint() != stored_fp:
            sys.exit("stored model fingerprint changed")
        stored_meta = {k: stored.meta.get(k) for k in ("selection_ll", "k_ll", "rho", "refine_scales")}
        recs, models = {}, {}
        for r in runs:
            if r["day"] == day:
                key = f"{r['kind']}_{r['mode']}{r['rep']}"
                recs[key] = json.loads((outdir / f"{r['tag']}.json").read_text())
                models[key] = EncodingModel.load(outdir / f"{r['tag']}.npz")
        refit_keys = [k for k in recs if k.startswith("refit_")]
        entry = {"day": day, "structure": sname, "stored_fingerprint": stored_fp,
                 "stored_gates_fingerprint_check": {m: recs[f"stored_{m}"]["fingerprint"] == stored_fp for m in MODES},
                 "stored_gates_single_vs_default": _gate_diffs(recs["stored_single"]["gates"], recs["stored_default"]["gates"]),
                 "refits": {}, "pairwise": {}}
        for k in refit_keys:
            mode = "single" if "single" in k else "default"
            rk = recs[k]
            entry["refits"][k] = {
                "fingerprint": rk["fingerprint"], "identical_to_stored": rk["fingerprint"] == stored_fp,
                "env": rk["env"], "threadpool_info": rk["threadpool_info"], "fit_seconds": rk["fit_seconds"],
                "vs_stored_params": _param_diffs(models[k], stored),
                "vs_stored_meta": _meta_diffs(rk["meta"], stored_meta),
                "vs_stored_gates_same_mode": _gate_diffs(rk["gates"], recs[f"stored_{mode}"]["gates"]),
                "gates_pass": rk["gates_pass"], "stored_gates_pass_same_mode": recs[f"stored_{mode}"]["gates_pass"],
                "fit_poisson": [{kk: c[kk] for kk in ("phi_sha", "y_sha", "n_iter", "final_step_below_tol",
                                                     "instrumented_copy_identical", "max_step_per_iter")}
                                for c in rk["fit_poisson_calls"]]}
        for i in range(len(refit_keys)):
            for j in range(i + 1, len(refit_keys)):
                a, b = refit_keys[i], refit_keys[j]
                entry["pairwise"][f"{a} vs {b}"] = {
                    "fingerprints_equal": recs[a]["fingerprint"] == recs[b]["fingerprint"],
                    "params": _param_diffs(models[a], models[b]), "meta": _meta_diffs(recs[a]["meta"], recs[b]["meta"]),
                    "fit_poisson_inputs_equal": [(x["phi_sha"], x["y_sha"]) == (y["phi_sha"], y["y_sha"])
                                                 for x, y in zip(recs[a]["fit_poisson_calls"], recs[b]["fit_poisson_calls"])],
                    "fit_poisson_steps_equal": [x["max_step_per_iter"] == y["max_step_per_iter"]
                                                for x, y in zip(recs[a]["fit_poisson_calls"], recs[b]["fit_poisson_calls"])],
                    "gates": _gate_diffs(recs[a]["gates"], recs[b]["gates"])}
        cells.append(entry)

    a_ok = True
    b_ok = True
    worst = {"max_rel_scale": 0.0, "where": None}
    for e in cells:
        for k, r in e["refits"].items():
            if "single" in k and not r["identical_to_stored"]:
                a_ok = False
            p = r["vs_stored_params"]
            if not (p["silent_identical"] and p["structure_identical"]):
                b_ok = False
            for name in PARAMS:
                if not p[name]["shape_equal"]:
                    b_ok = False
                    continue
                if p[name]["max_rel_scale"] > worst["max_rel_scale"]:
                    worst = {"max_rel_scale": p[name]["max_rel_scale"], "where": f"day {e['day']} {k} {name}"}
                if p[name]["max_rel_scale"] > NOISE_REL:
                    b_ok = False
            if r["vs_stored_gates_same_mode"]["changed_at_3_decimals"]:
                b_ok = False
    cls = "a" if a_ok else ("b" if b_ok else "c")
    res = {"check": "J-S K1 diagnosis (descriptive; no new cell fit, no J-S outcome)", "spec_sha256": js.SPEC_SHA256,
           "git_head": head, "git_dirty": dirty, "expected_refits": EXPECTED_REFITS, "refits": n_refits,
           "noise_threshold_max_rel_scale": NOISE_REL, "blas": "Apple Accelerate (numpy and scipy build config)",
           "classification": cls, "largest_max_rel_scale_vs_stored": worst, "cells": cells}
    out = config.ROOT / "checks" / "js_k1_diagnose.json"
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"classification ({cls}) written to {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=4, metavar=("DAY", "SNAME", "KIND", "OUTDIR"))
    a = ap.parse_args()
    if a.worker:
        worker(int(a.worker[0]), a.worker[1], a.worker[2], a.worker[3])
    else:
        main()
