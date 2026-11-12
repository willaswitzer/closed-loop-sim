"""J-5: select the in-loop decoders' settings on dry-run calibration data, before the freeze.

Data: SELECTION_BLOCKS calibration (hand-control) blocks of 60 outward trials, driven by the
simulated user on the day-0 encoding model, with selection-only seeds (never a session seed).
Per block: fit on the first 75% of ticks (the GRU trains on the first 60% and early-stops on
60-75%), score R² on the last 25% (as a session's offline R²); the criterion is the mean over
blocks. Offline R² is the selection criterion on purpose: H11b asks whether offline R²
predicts closed-loop performance, so the decoders are tuned the way an offline pipeline
would tune them. Rule 9: the GRU's selection seed (0) is never a reported seed (session GRU
seeds are >= 1). Rule 10 (as motor-decoding's E prep applies it): a best value at a grid edge
is extended (doubled / halved, x10 / /10 for alpha and q, +2 for lag) while each step gains
>= 0.01 R², at most MAX_EXTENSIONS steps. (Run 1 extended only once; corrected in run 2.)

Output: checks/select_hyper.json; the chosen settings are then written into sim/decoders.py
HYPER by hand, in a separate commit.

    python checks/select_hyper.py
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import build_encoding, config, data, decoders, guards, hands, logio  # noqa: E402
from sim.loop import Block  # noqa: E402

OUT = config.ROOT / "checks" / "select_hyper.json"
SELECTION_BLOCKS = 3
SEED_BASE = 900_000                     # selection-only seeds
GRIDS = {
    "Wiener": {"n_lags": [1, 3, 5, 10, 20, 40], "alpha": [1.0, 10.0, 1e2, 1e3, 1e4, 1e5]},
    # J-7 (Willa 11-11): the in-loop Kalman is the VELOCITY Kalman, for H11a and H11b alike;
    # run 1 searched pva too and picked it, which is superseded.
    "Kalman": {"state": ["vel"], "lag": [0, 2, 4, 6], "q_scale": [0.1, 0.3, 1.0, 3.0], "r_shrink": [0.0, 0.5, 0.9]},
    "GRU": {"hidden": [32, 64, 128, 256]},
}
EXTEND = {"n_lags": (None, 60), "alpha": (0.1, 1e6), "lag": (None, 8), "q_scale": (0.03, 10.0),
          "hidden": (16, 512)}
NUMERIC_EDGES = ("n_lags", "alpha", "lag", "q_scale", "hidden")
MAX_EXTENSIONS = 4


def blocks():
    m = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    out = []
    for i in range(SELECTION_BLOCKS):
        b = Block("hand", m, SEED_BASE + i, hands.SimulatedUser(SEED_BASE + 10 + i), targets, P, 60,
                  SEED_BASE + 20 + i).run()
        A = b.arrays()
        T = len(A["tick"])
        n_fit = int(0.75 * T)
        n_val = int(0.2 * n_fit)
        masks = {"fit": np.arange(T) < n_fit, "gru_train": np.arange(T) < n_fit - n_val,
                 "gru_val": (np.arange(T) >= n_fit - n_val) & (np.arange(T) < n_fit), "held": np.arange(T) >= n_fit}
        out.append((A["smoothed"], A["hand_vel"].astype(np.float32), A["hand_pos"], masks, A["clutched"].astype(bool)))
    return out, m.fingerprint()


def score(kind, h, data_blocks):
    rs = []
    for X, y, pos, mk, cl in data_blocks:
        if kind == "GRU":
            d = decoders.fit("GRU", X, y, pos, mk["gru_train"], mk["gru_val"], hyper={**h, "seed": 0}, clutched=cl)
        else:
            d = decoders.fit(kind, X, y, pos, mk["fit"], hyper=h, clutched=cl)
        rs.append(decoders.r2(y[mk["held"]], decoders.batch_predict(d, X)[mk["held"]]))
    return float(np.mean(rs)), rs


def search(kind, grid, data_blocks, log):
    keys = list(grid)
    tried = {}

    def run(values):
        h = dict(zip(keys, values))
        if kind == "Kalman":
            h = {"lag": h["lag"], "q_scale": h["q_scale"], "r_shrink": h["r_shrink"], "state": h["state"]}
        key = json.dumps(h, sort_keys=True)
        if key not in tried:
            t0 = time.time()
            tried[key] = score(kind, h, data_blocks)
            log(f"{kind} {key} R2 {tried[key][0]:.4f} ({time.time() - t0:.1f} s)")
        return tried[key][0], h

    best = max((run(v) for v in itertools.product(*[grid[k] for k in keys])), key=lambda x: x[0])
    extensions = []
    for k in keys:                                       # rule 10: extend while the gain >= 0.01
        if k not in NUMERIC_EDGES:
            continue
        lo_ext, hi_ext = EXTEND[k]
        for _ in range(MAX_EXTENSIONS):
            val = best[1][k]
            if val == max(v for v in grid[k] + [best[1][k]]) and hi_ext is not None:
                ext = val * 2 if k in ("hidden", "n_lags") else (val + 2 if k == "lag" else val * 10)
            elif val == min(grid[k]) and lo_ext is not None:
                ext = val // 2 if k in ("hidden", "n_lags") else (None if k == "lag" else val / 10)
            else:
                break
            if ext is None or ext in grid[k]:
                break
            cand = dict(best[1], **{k: ext})
            r, h = run([cand[kk] for kk in keys])
            kept = r >= best[0] + 0.01
            extensions.append({"param": k, "value": ext, "r2": r, "kept": kept})
            if not kept:
                break
            best = (r, h)
            grid = dict(grid, **{k: grid[k] + [ext]})
    return {"best": best[1], "best_r2": best[0], "extensions": extensions,
            "all": {k: {"mean": v[0], "per_block": v[1]} for k, v in tried.items()}}


def main():
    guards.install_write_guard()
    head, dirty = logio.git_state()
    data_blocks, fp = blocks()
    res = {"git_head": head, "git_dirty": dirty, "encoding_fingerprint": fp,
           "n_blocks": SELECTION_BLOCKS, "ticks_per_block": [len(b[0]) for b in data_blocks]}
    for kind, grid in GRIDS.items():
        res[kind] = search(kind, grid, data_blocks, lambda s: print(s, flush=True))
        print(f"== {kind}: {res[kind]['best']} R2 {res[kind]['best_r2']:.4f}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
