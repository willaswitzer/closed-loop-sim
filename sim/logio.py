"""Block logs: <dir>/<name>.npz (per-tick arrays) + <name>.json (metadata, trials, events)."""
import json
import subprocess
from pathlib import Path

import numpy as np

from . import config


def git_state(root=config.ROOT):
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True).stdout
    return head, [l for l in dirty.splitlines() if l.strip()]


def save_block(block, directory, name, extra=None):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    head, dirty = git_state()
    meta = {**block.meta, **(extra or {}), "git_head": head, "git_dirty": dirty}
    np.savez_compressed(d / f"{name}.npz", **block.arrays())
    with open(d / f"{name}.json", "w") as f:
        json.dump({"meta": meta, "trials": block.trials(), "events": block.events()}, f, indent=1,
                  default=_json_default)
    return d / f"{name}.json"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_block(json_path):
    from . import guards
    guards.check_not_pilot(json_path)
    p = Path(json_path)
    with open(p) as f:
        doc = json.load(f)
    arrays = dict(np.load(p.with_suffix(".npz")))
    return doc, arrays
