"""Turn one NWB session into (spike_counts[T, N], velocity[T, 2], trial_ids[T]) arrays.

Every experiment imports from here and never touches NWB directly.

    from data import list_sessions, get_session
    sessions = list_sessions()            # CO sessions with "days since first session"
    s = get_session(sessions.path[0])     # cached after the first load
    s["spikes"], s["velocity"], s["trial_ids"], s["unit_array"], s["unit_bank"]

Run `python data.py` for a summary of one session plus a quick ridge-decoder sanity check.
"""
from datetime import date
from pathlib import Path
import re

import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "sub-M"
CACHE_DIR = ROOT / "data" / "cache"
BIN = 0.02  # seconds
# Kinematics are sampled at each bin's END: a bin counts spikes over [start, end), so the
# label at the end time is never earlier than any spike the decoder sees for that bin
# (strict causality). Until 2026-11-08 labels were sampled at bin centers, which let each
# bin use up to 10 ms of spikes after its labeled time (decision log, item 31). The label
# time is part of the data-cache name and of every session dict, so the two regimes can
# never be mixed.
LABEL_TIME = "bin_end"


# ----------------------------------------------------------------------------- sessions
def list_sessions(task="CO", data_dir=DATA_DIR):
    """All sessions of one task, sorted by date, with days elapsed since the first one."""
    rows = []
    for p in data_dir.glob(f"*_ses-{task}-*_behavior+ecephys.nwb"):
        d = re.search(r"ses-[A-Z]+-(\d{8})", p.name).group(1)
        rows.append((date(int(d[:4]), int(d[4:6]), int(d[6:])), p))
    rows.sort()
    if not rows:
        raise FileNotFoundError(f"No {task} sessions in {data_dir}")
    d0 = rows[0][0]
    return pd.DataFrame({
        "date": [d for d, _ in rows],
        "day": [(d - d0).days for d, _ in rows],
        "path": [p for _, p in rows],
    })


# ----------------------------------------------------------------------------- loading
def load_session(path, bin_size=BIN):
    """Read one NWB file and bin it. Slow; use get_session() to go through the cache."""
    path = Path(path)
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()

        # Behavior: cursor velocity, cm/s, ~100 Hz with timestamps
        vts = nwb.processing["behavior"]["Velocity"].time_series["cursor_vel"]
        vel_t = np.asarray(vts.timestamps[:])
        vel = np.asarray(vts.data[:], dtype=np.float64)
        pts = nwb.processing["behavior"]["Position"].spatial_series["cursor_pos"]
        pos_t = np.asarray(pts.timestamps[:])
        pos = np.asarray(pts.data[:], dtype=np.float64)

        # Units: spike times plus which electrode (array, bank) each unit sits on
        units = nwb.units
        n_units = len(units)
        spike_times = [np.asarray(units["spike_times"][i]) for i in range(n_units)]

        elec = nwb.electrodes.to_dataframe()
        idx_col = units["electrodes"]            # VectorIndex into the electrode region
        raw = np.asarray(idx_col.target.data[:])  # flat electrode row indices
        ends = np.asarray(idx_col.data[:])
        starts = np.concatenate([[0], ends[:-1]])
        first_elec = raw[starts]
        unit_array = np.array([str(elec.iloc[e]["group_name"]).replace("electrode_group_", "")
                               for e in first_elec])
        unit_bank = np.array([str(elec.iloc[e]["bank"]) for e in first_elec])
        unit_label = np.array([str(elec.iloc[e]["label"]) for e in first_elec])

        trials = nwb.trials.to_dataframe().drop(columns=["target_corners"], errors="ignore")

    # Bin edges cover the span where both behavior and trials exist
    t0 = max(vel_t[0], trials.start_time.min())
    t1 = min(vel_t[-1], trials.stop_time.max())
    edges = np.arange(t0, t1, bin_size)
    centers = edges[:-1] + bin_size / 2
    label_times = edges[1:]          # bin ends: see LABEL_TIME

    spikes = np.stack([np.histogram(st, edges)[0] for st in spike_times], axis=1).astype(np.float32)

    ok = np.all(np.isfinite(vel), axis=1)
    velocity = np.stack([np.interp(label_times, vel_t[ok], vel[ok, k]) for k in range(2)],
                        axis=1).astype(np.float32)
    okp = np.all(np.isfinite(pos), axis=1)
    position = np.stack([np.interp(label_times, pos_t[okp], pos[okp, k]) for k in range(2)],
                        axis=1).astype(np.float32)

    # trial_ids: index of the rewarded trial each bin belongs to, -1 otherwise
    trial_ids = np.full(len(centers), -1, dtype=np.int32)
    for tid, r in trials[trials.result == "R"].iterrows():
        trial_ids[(centers >= r.start_time) & (centers < r.stop_time)] = tid

    return {
        "spikes": spikes,                # [T, N] spike counts per bin
        "velocity": velocity,            # [T, 2] cm/s, sampled at bin ends (LABEL_TIME)
        "position": position,            # [T, 2] cm, cursor position, at bin ends
        "trial_ids": trial_ids,          # [T]   rewarded-trial id, -1 outside
        "t": centers.astype(np.float64), # [T]   seconds, bin centers (trial membership)
        "label_time": LABEL_TIME,        # when velocity/position are sampled within a bin
        "unit_array": unit_array,        # [N]   "M1" or "PMd"
        "unit_bank": unit_bank,          # [N]   "A", "B", "C"
        "unit_label": unit_label,        # [N]   electrode label
        "trials": trials,                # DataFrame, one row per trial
        "session": path.stem,
        "bin_size": bin_size,
    }


def get_session(path, bin_size=BIN, refresh=False):
    """Load from data/cache/ if present, otherwise read the NWB file and cache it."""
    path = Path(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # The label time is in the cache name, so a cache built under another regime never loads.
    tag = f"{path.stem}_bin{int(bin_size * 1000)}ms_{LABEL_TIME}"
    npz, pkl = CACHE_DIR / f"{tag}.npz", CACHE_DIR / f"{tag}_trials.pkl"
    if npz.exists() and pkl.exists() and not refresh:
        z = np.load(npz, allow_pickle=False)
        if "position" in z.files:          # caches made before position was added get rebuilt
            s = {k: z[k] for k in z.files}
            s["trials"] = pd.read_pickle(pkl)
            s["session"], s["bin_size"] = path.stem, bin_size
            s["label_time"] = LABEL_TIME
            return s
    s = load_session(path, bin_size)
    arrays = {k: v for k, v in s.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(npz, **arrays)
    s["trials"].to_pickle(pkl)
    return s


# ----------------------------------------------------------------------------- sanity check
def _lagged(X, n_lags):
    """Causal lags: row t holds X[t], X[t-1], ..., X[t-n_lags+1]."""
    T, N = X.shape
    out = np.zeros((T, N * n_lags), dtype=np.float32)
    for lag in range(n_lags):
        out[lag:, lag * N:(lag + 1) * N] = X[:T - lag]
    return out


def _ridge_sanity(s, n_lags=10, alpha=100.0):
    """Wiener-style ridge decoder on rewarded trials, split 70/15/15 by trial."""
    X = _lagged(s["spikes"], n_lags)
    y = s["velocity"]
    tids = np.unique(s["trial_ids"][s["trial_ids"] >= 0])
    n_tr, n_va = int(0.70 * len(tids)), int(0.15 * len(tids))
    train = np.isin(s["trial_ids"], tids[:n_tr])
    test = np.isin(s["trial_ids"], tids[n_tr + n_va:])

    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Xtr, Xte = (X[train] - mu) / sd, (X[test] - mu) / sd
    ym = y[train].mean(0)
    W = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ (y[train] - ym))
    pred = Xte @ W + ym
    sse = ((y[test] - pred) ** 2).sum(0)
    sst = ((y[test] - y[test].mean(0)) ** 2).sum(0)
    return 1 - sse / sst


if __name__ == "__main__":
    sessions = list_sessions()
    print(f"{len(sessions)} CO sessions, day 0 = {sessions.date[0]}, last = day {sessions.day.iloc[-1]}")
    print("days:", list(sessions.day))

    s = get_session(sessions.path[0])
    T, N = s["spikes"].shape
    tr = s["trials"]
    print(f"\n{s['session']}")
    print(f"  bins: {T} x {s['bin_size']*1000:.0f} ms = {T * s['bin_size'] / 60:.1f} min")
    print(f"  units: {N}  |  by array: {dict(zip(*np.unique(s['unit_array'], return_counts=True)))}"
          f"  |  by bank: {dict(zip(*np.unique(s['unit_bank'], return_counts=True)))}")
    print(f"  trials: {len(tr)} total, results {tr.result.value_counts().to_dict()}")
    print(f"  bins inside rewarded trials: {(s['trial_ids'] >= 0).sum()}")
    print(f"  mean firing rate: {s['spikes'].mean() / s['bin_size']:.1f} Hz per unit")
    speed = np.linalg.norm(s["velocity"], axis=1)
    print(f"  cursor speed: median {np.median(speed):.1f}, 99th pct {np.percentile(speed, 99):.1f} cm/s")

    r2 = _ridge_sanity(s)
    print(f"\nSanity check, ridge on 10 lagged bins (test R²): vx={r2[0]:.2f}, vy={r2[1]:.2f}")
    print("Expect roughly 0.5-0.8. Near 0 means spikes and velocity are misaligned.")
