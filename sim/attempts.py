"""Aborted sessions and their redos (design §5.5; Willa 2026-11-11).

- A session attempt that does not finish (crash, quit key, interruption, failed check) is
  aborted: its reason is written to abort.json FIRST, by code that opens no block log, and only
  then is the attempt's directory moved to sessions/_aborted/<name>-a<attempt>/. Nothing reads
  an outcome from an aborted attempt; the analysis reads only its abort.json.
- Attempt a (0 = the first) uses the schedule's seeds + a: every seed in the entry, each
  shifted by the attempt index (deterministic, no new randomness).
- At most MAX_REDOS = 2 redos per session (attempts 0, 1, 2). After a third abort the runner
  refuses that session; it stays missing, and what happens next is Willa's call.
- If S1 is aborted after it stored the fixed decoder, the stored decoder moves with the attempt,
  so the redo calibrates the fixed decoder afresh (S2-S8 never see an aborted S1's decoder).
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

MAX_REDOS = 2
ABORTED = "_aborted"


def aborted_attempts(sessions_dir, name):
    """abort.json records of a session's aborted attempts, by attempt index."""
    d = Path(sessions_dir) / ABORTED
    out = []
    for p in sorted(d.glob(f"{name}-a*/abort.json")) if d.exists() else []:
        out.append(json.loads(p.read_text()))
    return sorted(out, key=lambda r: r["attempt"])


def next_attempt(sessions_dir, name):
    """Index of the next attempt; refuses once the redo cap is used up."""
    n = len(aborted_attempts(sessions_dir, name))
    if n > MAX_REDOS:
        raise SystemExit(f"{name}: {n} attempts aborted; at most {MAX_REDOS} redos per session. "
                         "The session stays missing unless Willa decides otherwise.")
    return n


def seeds_for_attempt(seeds, attempt):
    """The schedule's seeds, each + attempt (nested lists included)."""
    def shift(v):
        return [shift(x) for x in v] if isinstance(v, list) else int(v) + int(attempt)
    return {k: shift(v) for k, v in seeds.items()}


def record_abort(sessions_dir, name, attempt, reason, fixed_store=None):
    """Write the reason, then move the attempt aside. Opens no block log."""
    if not reason or not str(reason).strip():
        raise ValueError("an abort needs a reason")
    sdir = Path(sessions_dir) / name
    if not sdir.is_dir():
        raise FileNotFoundError(f"{sdir}: no attempt to abort")
    if (sdir / "session.json").exists() and "end" in json.loads((sdir / "session.json").read_text()):
        raise RuntimeError(f"{name} completed; a completed session is not aborted")
    rec = {"session": name, "attempt": int(attempt), "reason": str(reason).strip(),
           "logged_at": datetime.now().isoformat(timespec="seconds"),
           "files_in_attempt": sorted(p.name for p in sdir.iterdir())}
    (sdir / "abort.json").write_text(json.dumps(rec, indent=1))
    dest = Path(sessions_dir) / ABORTED / f"{name}-a{attempt}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    shutil.move(str(sdir), str(dest))
    if name == "S1" and fixed_store is not None and Path(fixed_store).exists():
        shutil.move(str(fixed_store), str(dest / Path(fixed_store).name))
        rec["moved_fixed_decoder"] = True
        (dest / "abort.json").write_text(json.dumps(rec, indent=1))
    return dest
