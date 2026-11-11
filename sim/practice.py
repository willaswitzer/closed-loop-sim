"""Pre-S1 practice (Willa 2026-11-11; docs/pilot-protocol.md §7): once, after C2 and before S1.

16-trial HAND-CONTROL blocks (cursor = hand; no decoder block) on day 0's encoding model, until
the median acquisition time changes by less than 5% between the last two blocks (|m_k - m_k-1| /
m_k-1 < 0.05), capped at 6 blocks. Failures count at the timeout. Logs: sessions/_practice/
(listed by the analysis, never analyzed). S1's preflight refuses until practice.json says done.

    python -m sim.runner practice
"""
import json
from datetime import datetime
from pathlib import Path

TRIALS = 16
TOL = 0.05
MAX_BLOCKS = 6
DIRNAME = "_practice"


def rule(medians, tol=TOL, max_blocks=MAX_BLOCKS):
    """(done, reason) after the blocks so far."""
    m = list(medians)
    if len(m) >= 2 and abs(m[-1] - m[-2]) / m[-2] < tol:
        return True, f"converged: last two medians {m[-2]:.3f} -> {m[-1]:.3f} s ({abs(m[-1] - m[-2]) / m[-2]:.1%} < {tol:.0%})"
    if len(m) >= max_blocks:
        return True, f"cap: {max_blocks} blocks without converging"
    return False, None


def check_done(sessions_dir):
    p = Path(sessions_dir) / DIRNAME / "practice.json"
    if not p.exists() or not json.loads(p.read_text()).get("done"):
        raise SystemExit("S1 needs the pre-S1 practice first: python -m sim.runner practice")


def run(sessions_dir, make_block, log=print):
    """make_block(i) -> (mode, trials, timeout_s) of a finished hand-control block."""
    from .pilot import hand_control_summary
    out = Path(sessions_dir) / DIRNAME
    if (out / "practice.json").exists():
        raise SystemExit("the pre-S1 practice is done once")
    out.mkdir(parents=True, exist_ok=True)
    left = [f for f in out.iterdir() if f.is_file()]
    if left:                                   # a stopped earlier run: keep its logs, start over
        keep = out / f"stopped-{datetime.now():%Y%m%d-%H%M%S}"
        keep.mkdir()
        for f in left:
            f.rename(keep / f.name)
    rec = {"start": datetime.now().isoformat(timespec="seconds"), "trials_per_block": TRIALS, "blocks": []}
    medians = []
    while True:
        mode, trials, timeout = make_block(len(medians))
        if mode != "hand":
            raise RuntimeError("practice blocks are hand control only")
        s = hand_control_summary(mode, trials, timeout)
        medians.append(s["median_acq_time_s"])
        rec["blocks"].append(s)
        done, why = rule(medians)
        log(f"practice block {len(medians)}: median {s['median_acq_time_s']:.3f} s")
        if done:
            rec.update(done=True, reason=why, end=datetime.now().isoformat(timespec="seconds"))
            (out / "practice.json").write_text(json.dumps(rec, indent=1))
            return rec
