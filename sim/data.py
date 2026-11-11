"""Read-only access to monkey M's sessions, binned exactly as motor-decoding does.

The vendored `load_session` (byte-identical to motor-decoding's data.py) reads the NWB file;
the result is cached in THIS repo's data/cache. motor-decoding's own `get_session` is never
called because it writes to that repo's cache. Every read goes through the blind guard (J-0).
"""
import pickle

import numpy as np

from . import config, guards
from vendor.motor_decoding import data as md_data
from vendor.motor_decoding.decoders import active_units, causal_gaussian_smooth
from vendor.motor_decoding.extracted import electrode_labels, pool_by_electrode, split_trials


def _no_get_session(*a, **k):
    raise RuntimeError("motor-decoding's get_session writes its cache; use sim.data.session()")


md_data.get_session = _no_get_session


def nwb_path(day):
    return config.MD_DATA / f"sub-M_ses-CO-{config.RECORDING_DAYS[day]}_behavior+ecephys.nwb"


def session(day):
    """Binned session dict for one recording day (spikes, velocity, position, trial_ids, ...),
    plus the electrode labels of the NWB electrodes table."""
    guards.check_day(day)
    path = nwb_path(day)
    config.CACHE.mkdir(parents=True, exist_ok=True)
    cache = config.CACHE / f"{path.stem}_bin20ms_bin_end.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    s = md_data.load_session(path, config.BIN)
    s["electrode_labels"] = electrode_labels(path)
    s["day"] = day
    with open(cache, "wb") as f:
        pickle.dump(s, f)
    return s


def day0_channels():
    """Experiment E's day-0 channel set: electrode-pooled channels firing >= 0.5 Hz on day 0's
    training block. Returns (labels of the kept electrodes, boolean keep mask over the 192)."""
    s = session(config.DAY0)
    train, _, _ = split_trials(s["trial_ids"])
    pooled = pool_by_electrode(s["spikes"], s["unit_label"], s["electrode_labels"])
    keep = active_units(pooled, train, s["bin_size"], config.MIN_RATE_HZ)
    labels = [lab for lab, k in zip(s["electrode_labels"], keep) if k]
    return labels, keep


def pooled_channels(day, channel_labels):
    """[T, C] pooled counts of day `day` on the given electrode labels (matched by label).
    A label absent from the day's electrodes table, or silent that day, reads zeros (as E).
    Returns (counts, n_missing_labels)."""
    s = session(day)
    pooled = pool_by_electrode(s["spikes"], s["unit_label"], s["electrode_labels"])
    index = {lab: i for i, lab in enumerate(s["electrode_labels"])}
    out = np.zeros((pooled.shape[0], len(channel_labels)), dtype=pooled.dtype)
    missing = 0
    for c, lab in enumerate(channel_labels):
        if lab in index:
            out[:, c] = pooled[:, index[lab]]
        else:
            missing += 1
    return out, missing


def splits(day):
    """Experiment A split (70/15/15 by rewarded trial, time order): train, val, test masks."""
    return split_trials(session(day)["trial_ids"])


def target_layout(day=config.DAY0):
    """Outer-target positions (cm) of the center-out task. The trials table holds target
    directions but no positions, so the distance is the median endpoint distance: the
    cursor position at the end of each rewarded trial, minus the mean cursor position at
    its go cue, projected on the target direction. Returns ([n_targets, 2] sorted by
    angle, distance_cm)."""
    s = session(day)
    tr = s["trials"]
    tr = tr[tr.result == "R"]
    t, pos = s["t"], s["position"]
    starts, ends = [], []
    for _, r in tr.iterrows():
        go = r.go_cue_time if np.isfinite(r.go_cue_time) else r.target_on_time
        starts.append(pos[np.searchsorted(t, go)])
        ends.append(pos[np.searchsorted(t, r.stop_time) - 1])
    d = np.array(ends) - np.array(starts).mean(0)
    proj = d[:, 0] * np.cos(tr.target_dir) + d[:, 1] * np.sin(tr.target_dir)
    distance = float(np.median(proj))
    dirs = np.sort(np.unique(np.round(tr.target_dir.to_numpy(dtype=float), 6)))
    return distance * np.stack([np.cos(dirs), np.sin(dirs)], axis=1), distance


def speed_clip(day=config.DAY0):
    """99th percentile of the cursor speed on rewarded-trial bins (cm/s), J-3's clip."""
    s = session(day)
    return float(np.percentile(np.linalg.norm(s["velocity"][s["trial_ids"] >= 0], axis=1), 99))


def kinematic_clips(day=config.DAY0):
    """99th percentiles on rewarded-trial bins: |position| per axis (cm), and the magnitude of
    the per-bin acceleration (cm/s^2), for the encoding model's position/acceleration terms."""
    s = session(day)
    m = s["trial_ids"] >= 0
    v = s["velocity"].astype(np.float64)
    a = np.diff(v, axis=0, prepend=v[:1]) / config.BIN
    return (float(np.percentile(np.abs(s["position"][m]), 99)),
            float(np.percentile(np.hypot(a[m, 0], a[m, 1]), 99)))


def smooth(counts):
    return causal_gaussian_smooth(counts, config.SMOOTH_SD_BINS)
