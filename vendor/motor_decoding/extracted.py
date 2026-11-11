"""Functions copied verbatim from motor-decoding at commit ad94d4ed50e4 (see PROVENANCE.md).

Each block below is the exact source text of one function; tests/test_vendor.py checks it
against `git show <commit>:<path>` in ~/motor-decoding (read-only).
"""
import numpy as np

# --- verbatim from motor-decoding experiments/common.py (function split_trials)
def split_trials(trial_ids, frac=(0.70, 0.15, 0.15)):
    """Split rewarded trials 70/15/15 in time order. Returns boolean masks over bins."""
    tids = np.unique(trial_ids[trial_ids >= 0])
    n_tr = int(round(frac[0] * len(tids)))
    n_va = int(round(frac[1] * len(tids)))
    groups = tids[:n_tr], tids[n_tr:n_tr + n_va], tids[n_tr + n_va:]
    return tuple(np.isin(trial_ids, g) for g in groups)


# --- verbatim from motor-decoding experiments/drift_day0.py (function pool_by_electrode)
def pool_by_electrode(spikes, unit_label, labels):
    """[T, N] unit counts -> [T, n_electrodes] counts, each electrode's units summed."""
    index = {}
    for i, lab in enumerate(labels):
        index[lab] = i
    pooled = np.zeros((spikes.shape[0], len(labels)), dtype=spikes.dtype)
    for u in range(spikes.shape[1]):
        pooled[:, index[str(unit_label[u])]] += spikes[:, u]
    return pooled


# --- verbatim from motor-decoding experiments/electrode_loss.py (function electrode_labels)
def electrode_labels(path):
    """The 192 electrode labels of the NWB electrodes table, in table order (read-only)."""
    from pynwb import NWBHDF5IO
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        return [str(x) for x in io.read().electrodes.to_dataframe()["label"]]
