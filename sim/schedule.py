"""Session schedule (J-13, J-14, J-15), generated once, before session C1, and committed.

schedule/schedule.json (committed): the session order, recording day per session, block
order as CODES, every RNG seed, and the sha256 of the sealed key.
schedule/key-sealed.json (gitignored, never opened by analysis until unblinding): which code
is which condition or decoder.

Sessions: C1, C2, C3 (H11b; day 0; Wiener/Kalman/GRU in ABCCBA, each decoder first in exactly one
C session; C3 added pre-freeze, Willa 2026-11-12, decision log 014641b),
then S1 (day 0, calibrates the fixed decoder), S2-S7 (endpoint design, Willa 2026-11-11: three
on day 0 and three on config.H11A_LATE_DAY, in a random order), S8 (day 0 again). H11a sessions
alternate ABBA / BAAB, starting at random. Trials per block: config.TRIALS_PER_BLOCK, the one committed
source (Willa 2026-11-12; no override).
"""
import hashlib
import json
import secrets
import string
from pathlib import Path

import numpy as np

from . import config

DIR = config.ROOT / "schedule"
ENDPOINT_DAYS = [0, 0, 0, config.H11A_LATE_DAY, config.H11A_LATE_DAY, config.H11A_LATE_DAY]   # S2-S7
DECODERS = ["Wiener", "Kalman", "GRU"]
H11B_SESSIONS = ["C1", "C2", "C3"]       # Willa 2026-11-12: C3 added before the freeze (df 2)
TRIALS = config.TRIALS_PER_BLOCK


def _codes(rng, n):
    letters = list(string.ascii_uppercase)
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(letters, 2)))
    return sorted(out, key=lambda _: rng.random())


def make(seed=None):
    seed = int(secrets.randbits(63)) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    later = [int(d) for d in rng.permutation(ENDPOINT_DAYS)]
    sessions, key = [], {}
    first_orders = rng.permutation(3)                 # each decoder first once across C1-C3
    for i, name in enumerate(H11B_SESSIONS):
        first = DECODERS[first_orders[i]]
        rest = [d for d in DECODERS if d != first]
        rng.shuffle(rest)
        order = [first] + rest
        codes = _codes(rng, 3)
        key[name] = dict(zip(codes, order))
        blocks = [codes[0], codes[1], codes[2], codes[2], codes[1], codes[0]]
        sessions.append({"session": name, "kind": "h11b", "day": 0, "blocks": blocks})
    abba_first = bool(rng.integers(2))
    days = [0] + later + [0]
    for i, d in enumerate(days):
        name = f"S{i + 1}"
        codes = _codes(rng, 2)
        key[name] = {codes[0]: "fixed", codes[1]: "adaptive"}
        a, b = codes
        abba = (i % 2 == 0) == abba_first
        blocks = [a, b, b, a] if abba else [b, a, a, b]
        sessions.append({"session": name, "kind": "h11a", "day": int(d), "blocks": blocks})
    for s in sessions:
        s["seeds"] = {"practice": int(rng.integers(2**31)), "calibration": int(rng.integers(2**31)),
                      "fit": int(rng.integers(2**31)),
                      "blocks": [int(rng.integers(2**31)) for _ in s["blocks"]],
                      "tasks": [int(rng.integers(2**31)) for _ in range(2 + len(s["blocks"]))]}
    key_doc = {"seed": seed, "key": key}
    key_bytes = json.dumps(key_doc, sort_keys=True).encode()
    sched = {"generated_with": "sim/schedule.py", "trials": dict(config.TRIALS_PER_BLOCK), "sessions": sessions,
             "key_sha256": hashlib.sha256(key_bytes).hexdigest()}
    return sched, key_bytes


def write(directory=DIR, seed=None, overwrite=False):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "schedule.json").exists() and not overwrite:
        raise FileExistsError(f"{d / 'schedule.json'} exists; the schedule is generated once")
    sched, key_bytes = make(seed)
    (d / "key-sealed.json").write_bytes(key_bytes)
    (d / "schedule.json").write_text(json.dumps(sched, indent=1))
    return sched


def load(directory=DIR):
    return json.loads((Path(directory) / "schedule.json").read_text())


def condition_of(session, code, directory=DIR):
    """Runner only: the condition behind a code (the key is verified against its hash)."""
    d = Path(directory)
    key_bytes = (d / "key-sealed.json").read_bytes()
    if hashlib.sha256(key_bytes).hexdigest() != load(d)["key_sha256"]:
        raise RuntimeError("sealed key does not match the committed hash")
    return json.loads(key_bytes)["key"][session][code]
