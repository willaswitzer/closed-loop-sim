"""J-S step 5 (spec experiment-js-v2, frozen 56cb8d3bd028): offline estimands, ESTIMATION ONLY.

THE NEURAL ACTIVITY IS SIMULATED. Offline: the logged hand-mode calibration blocks of S2-S8 are
replayed through each cell's encoding model (seed [JS_SEED, j, r], the same in every cell);
H11a's stored fixed Kalman and an adaptive Kalman refit per cell, block and repeat on the block's
first 75% are scored on the last 25%. Nothing here re-decides or re-estimates H11a.

Metrics: offline R² (primary; J's pooled sufficient statistics, mean over axes) and offline
log-error (secondary; per held-out outward trial log RMS velocity error, trial mean).
Estimands per decoder and metric: four cell values; recording effect at each structure;
structure effect at each day; interaction; total change; structure share (average of the two
orderings, and each ordering), reported only if the total change's 95% CI excludes 0.
Intervals: 10,000 bootstrap resamples of runs of 4 consecutive held-out outward trials within
each of the 7 blocks, the same indices for every cell, decoder and repeat; repeats averaged within
each resample. Sensitivity: run lengths 2 and 8. Monte-Carlo check: MC SE (SD over repeats /
sqrt(R)) <= 0.1 x CI half-width for every reported estimand; else R doubles (20 -> 40 -> 80).

    python -m analysis.js_estimands    -> results_js/estimands.json, results_js/per_trial.npz
"""
import json
import pickle
import sys
import time

import numpy as np

from analysis import js_common as js
from analysis import rules
from sim import config, decoders, guards
from sim.protocol import FIT_FRACTION, H11A_DECODER

OUT_DIR = config.ROOT / "results_js"
N_BOOT = 10_000
RUN_LEN = 4
SENS_RUN_LENS = (2, 8)
R_STEPS = (20, 40, 80)
DECODERS = ("fixed", "adaptive")
METRICS = ("r2", "log_error")
BOOT_SEED = js.JS_SEED            # bootstrap generator seed (fixed; recorded in the output)


def load_fixed():
    with open(config.ROOT / "sessions" / "fixed_decoder.pkl", "rb") as f:
        st = pickle.load(f)
    d = decoders.ONLINE[H11A_DECODER](st["model"], st["keep"], st["cal_mean"])
    if d.fingerprint() != st["fingerprint"] or d.fingerprint() != js.FIXED_FINGERPRINT:
        raise SystemExit(f"fixed decoder fingerprint {d.fingerprint()} is not {js.FIXED_FINGERPRINT}")
    return d


def per_trial_stats(y_true, y_pred, labels):
    """Per held-out outward trial, in order: R² sufficient statistics [7] (n, sum y, sum y², sse)
    and the log RMS velocity error."""
    st = rules.offline_runs(y_true, y_pred, labels, 1)
    trials = np.unique(labels)
    le = np.zeros(len(trials))
    for i in range(len(trials)):
        m = labels == trials[i]
        err = (y_pred[m].astype(float) - y_true[m].astype(float)) ** 2
        le[i] = np.log(np.sqrt(err.sum(1).mean()))
    return st, le


def generate(models, fixed, blocks, r_from, r_to, store):
    """Fill store[(cell, dec)] lists of per-repeat per-trial stats for repeats r_from..r_to-1."""
    t0 = time.time()
    for ci, cell in enumerate(js.CELLS):
        m = models.get(cell)
        if m is None:
            continue
        for r in range(r_from, r_to):
            st_rep = {"fixed": [], "adaptive": []}
            le_rep = {"fixed": [], "adaptive": []}
            for b in blocks:
                counts, X = js.replay(m, b["v"], b["p"], [js.JS_SEED, b["j"], r])
                ad = decoders.fit(H11A_DECODER, X, b["y"], b["pos"], b["fit_mask"], clutched=b["cl"])
                for name, dec in (("fixed", fixed), ("adaptive", ad)):
                    pred = decoders.batch_predict(dec, X)[b["held"]]
                    st, le = per_trial_stats(b["y"][b["held"]], pred, b["labels"])
                    st_rep[name].append(st)
                    le_rep[name].append(le)
            for name in DECODERS:
                store.setdefault((cell, name), {"st": [], "le": []})
                store[(cell, name)]["st"].append(np.concatenate(st_rep[name]))
                store[(cell, name)]["le"].append(np.concatenate(le_rep[name]))
            print(f"  cell day {cell[0]} {cell[1]}: repeat {r} done ({time.time() - t0:.0f} s)", flush=True)


def run_index(blocks, run_len):
    """Per trial (concatenated over blocks): run id; runs never cross blocks. Returns (run_of_trial, block_of_run)."""
    run_of_trial, block_of_run = [], []
    rid = 0
    for bi, b in enumerate(blocks):
        n = b["n_trials"]
        for i in range(n):
            run_of_trial.append(rid + i // run_len)
        n_runs = (n + run_len - 1) // run_len
        for _ in range(n_runs):
            block_of_run.append(bi)
        rid += n_runs
    return np.array(run_of_trial), np.array(block_of_run)


def to_runs(per_trial, run_of_trial, n_runs):
    """[..., n_trials, k] -> [..., n_runs, k] sums."""
    out = np.zeros(per_trial.shape[:-2] + (n_runs, per_trial.shape[-1]))
    for t in range(per_trial.shape[-2]):
        out[..., run_of_trial[t], :] += per_trial[..., t, :]
    return out


def boot_weights(block_of_run, n_boot, rng):
    """[n_boot + 1, n_runs] multiplicities: row 0 is the point estimate (all ones); resamples are
    with replacement within each block."""
    n_runs = len(block_of_run)
    W = np.zeros((n_boot + 1, n_runs))
    W[0] = 1.0
    for bi in np.unique(block_of_run):
        idx = np.flatnonzero(block_of_run == bi)
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for k in range(len(idx)):
            np.add.at(W[1:], (np.arange(n_boot), idx[draws[:, k]]), 1.0)
    return W


def cell_values(store, blocks, run_len, R, W):
    """{(cell, dec): {"r2": [n_boot+1], "log_error": [n_boot+1], "r2_rep": [R], "le_rep": [R]}}."""
    run_of_trial, block_of_run = run_index(blocks, run_len)
    n_runs = len(block_of_run)
    out = {}
    for key, v in store.items():
        st = np.stack(v["st"][:R])                     # [R, n_trials, 7]
        le = np.stack(v["le"][:R])                     # [R, n_trials]
        le2 = np.stack([le, np.ones_like(le)], -1)     # [R, n_trials, 2] (sum, count)
        st_runs = to_runs(st, run_of_trial, n_runs)    # [R, n_runs, 7]
        le_runs = to_runs(le2, run_of_trial, n_runs)   # [R, n_runs, 2]
        S = np.einsum("bn,rnk->brk", W, st_runs)       # [B, R, 7]
        r2 = rules._r2_from(S)                         # [B, R]
        L = np.einsum("bn,rnk->brk", W, le_runs)
        lem = L[..., 0] / L[..., 1]
        out[key] = {"r2": r2.mean(1), "log_error": lem.mean(1), "r2_rep": r2[0], "log_error_rep": lem[0]}
    return out


def estimands(cv, dec, metric):
    """Each estimand as [n_boot+1] (row 0 = point) and [R] per-repeat values, or None if a cell is missing."""
    M, Mrep = {}, {}
    for cell in js.CELLS:
        if (cell, dec) in cv:
            M[cell] = cv[(cell, dec)][metric]
            Mrep[cell] = cv[(cell, dec)][metric + "_rep"]
    c00, c05, c80, c88 = js.CELLS
    defs = {}
    for cell in js.CELLS:
        defs[f"cell day {cell[0]} {cell[1]}"] = ([cell], lambda X, c=cell: X[c])
    defs["recording effect at S0: M(508,S0) - M(0,S0)"] = ([c80, c00], lambda X: X[c80] - X[c00])
    defs["recording effect at S508: M(508,S508) - M(0,S508)"] = ([c88, c05], lambda X: X[c88] - X[c05])
    defs["structure effect at day 0: M(0,S508) - M(0,S0)"] = ([c05, c00], lambda X: X[c05] - X[c00])
    defs["structure effect at day 508: M(508,S508) - M(508,S0)"] = ([c88, c80], lambda X: X[c88] - X[c80])
    defs["interaction"] = ([c00, c05, c80, c88], lambda X: (X[c88] - X[c05]) - (X[c80] - X[c00]))
    defs["total change: M(508,S508) - M(0,S0)"] = ([c88, c00], lambda X: X[c88] - X[c00])
    shares = {
        "structure share (average of the two orderings)": lambda X: ((X[c05] - X[c00]) + (X[c88] - X[c80])) / (2 * (X[c88] - X[c00])),
        "structure share, structure first": lambda X: (X[c05] - X[c00]) / (X[c88] - X[c00]),
        "structure share, day first": lambda X: (X[c88] - X[c80]) / (X[c88] - X[c00]),
    }
    out = {}
    for name, (need, f) in defs.items():
        ok = True
        for c in need:
            if c not in M:
                ok = False
        out[name] = (f(M), f(Mrep)) if ok else None
    total = out["total change: M(508,S508) - M(0,S0)"]
    for name, f in shares.items():
        if total is None or len(M) < 4:
            out[name] = None
            continue
        lo, hi = np.percentile(total[0][1:], [2.5, 97.5])
        out[name] = (f(M), f(Mrep)) if (lo > 0 or hi < 0) else "not estimable (total change not resolved from 0)"
    return out


def summarize(est, R):
    res = {}
    for name, v in est.items():
        if v is None:
            res[name] = "not estimable (cell not fit)"
            continue
        if isinstance(v, str):
            res[name] = v
            continue
        boot, rep = v
        lo, hi = np.percentile(boot[1:], [2.5, 97.5])
        mc_se = float(np.std(rep, ddof=1) / np.sqrt(R))
        half = float((hi - lo) / 2)
        res[name] = {"estimate": float(boot[0]), "ci95": [float(lo), float(hi)],
                     "resolved_from_0": bool(lo > 0 or hi < 0), "mc_se": mc_se, "ci_half_width": half,
                     "mc_negligible": bool(mc_se <= 0.1 * half)}
    return res


def main():
    guards.install_write_guard()
    head, dirty = js.check_spec_and_tree()
    conv = json.loads((config.ROOT / "checks" / "js_convergence.json").read_text())
    models = {}
    for row in conv["cells"]:
        if row["converged"]:
            models[(row["day"], row["structure"])] = js.load_cell(row["day"], row["structure"])
    fixed = load_fixed()
    blocks = []
    for s in js.SCORED_SESSIONS:
        arrays, rec = js.load_block(s)
        v, p = js.encoder_inputs(arrays)
        T = len(v)
        n_fit = int(FIT_FRACTION * T)
        fit_mask = np.zeros(T, bool)
        fit_mask[:n_fit] = True
        held = ~fit_mask
        labels = js.trial_labels(rec, T)[held]
        blocks.append({"session": s, "j": js.BLOCK_SESSIONS.index(s) + 1, "v": v, "p": p,
                       "y": arrays["hand_vel"].astype(np.float32), "pos": arrays["hand_pos"],
                       "cl": arrays["clutched"].astype(bool), "fit_mask": fit_mask, "held": held,
                       "labels": labels, "n_trials": len(np.unique(labels)), "T": T})
    if len(blocks) != 7:
        sys.exit("expected 7 scored blocks")
    store = {}
    rng = np.random.default_rng(BOOT_SEED)
    _, block_of_run = run_index(blocks, RUN_LEN)
    W = boot_weights(block_of_run, N_BOOT, rng)
    r_done = 0
    history = []
    for R in R_STEPS:
        print(f"generating repeats {r_done}..{R - 1}", flush=True)
        generate(models, fixed, blocks, r_done, R, store)
        r_done = R
        cv = cell_values(store, blocks, RUN_LEN, R, W)
        results = {}
        all_ok = True
        failing = []
        for dec in DECODERS:
            for metric in METRICS:
                s = summarize(estimands(cv, dec, metric), R)
                results[f"{dec} / {metric}"] = s
                for name, v in s.items():
                    if isinstance(v, dict) and not v["mc_negligible"]:
                        all_ok = False
                        failing.append(f"{dec} / {metric}: {name}")
        history.append({"R": R, "all_mc_negligible": all_ok, "failing": failing})
        print(f"R = {R}: Monte-Carlo check {'passed' if all_ok else 'not passed'} ({len(failing)} failing)", flush=True)
        if all_ok:
            break
    sens = {}
    for rl in SENS_RUN_LENS:
        _, bor = run_index(blocks, rl)
        Ws = boot_weights(bor, N_BOOT, np.random.default_rng(BOOT_SEED + rl))
        cvs = cell_values(store, blocks, rl, r_done, Ws)
        sens[f"run length {rl}"] = {}
        for dec in DECODERS:
            for metric in METRICS:
                sens[f"run length {rl}"][f"{dec} / {metric}"] = summarize(estimands(cvs, dec, metric), r_done)
    OUT_DIR.mkdir(exist_ok=True)
    per = {}
    for (cell, dec), v in store.items():
        per[f"st_day{cell[0]}_{cell[1]}_{dec}"] = np.stack(v["st"][:r_done])
        per[f"le_day{cell[0]}_{cell[1]}_{dec}"] = np.stack(v["le"][:r_done])
    np.savez_compressed(OUT_DIR / "per_trial.npz", **per)
    out = {"experiment": "J-S (offline; SIMULATED neural activity; estimation only, no verdict; does not re-decide or re-estimate H11a)",
           "spec_sha256": js.SPEC_SHA256, "git_head": head, "git_dirty": dirty,
           "cells_fit": [list(c) for c in js.CELLS if c in models], "fixed_decoder_fingerprint": js.FIXED_FINGERPRINT,
           "scored_blocks": [b["session"] for b in blocks], "held_out_trials_per_block": [b["n_trials"] for b in blocks],
           "repeats_used": r_done, "mc_history": history, "n_boot": N_BOOT, "run_len": RUN_LEN, "boot_seed": BOOT_SEED,
           "primary_metric": "r2", "results": results, "sensitivity": sens}
    (OUT_DIR / "estimands.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"saved {(OUT_DIR / 'estimands.json').relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
