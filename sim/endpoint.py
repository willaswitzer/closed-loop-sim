"""H11a's late day (Willa 2026-11-11, pre-registered): 508, unless day 508's encoding model fails
any J-19 gate after the post-E rebuild; then the latest recording day whose model passes all
gates, tried in descending order. If none passes, nothing is chosen: stop and ask Willa.
Gate results: checks/encoding_known_answer_day<d>.json ("all_pass")."""
import json

from . import config

PREFERRED = 508
CANDIDATES = sorted((d for d in config.RECORDING_DAYS if d > 0), reverse=True)    # 508, 463, ..., 14


def gate_file(day):
    return config.ROOT / "checks" / f"encoding_known_answer_day{day}.json"


def choose(results):
    """results: {day: all_pass (bool)} for the days checked so far. Returns (day, reason), or
    (None, next day to build and check)."""
    for d in CANDIDATES:
        if d not in results:
            return None, d
        if results[d]:
            why = ("day 508's model passes all gates" if d == PREFERRED else
                   f"fallback: {', '.join(str(x) for x in CANDIDATES if x > d)} failed a gate; day {d} passes all")
            return d, why
    raise SystemExit("no later recording day's encoding model passes all gates: stop and ask Willa")


def from_files():
    res = {}
    for d in CANDIDATES:
        f = gate_file(d)
        if f.exists():
            res[d] = bool(json.loads(f.read_text())["all_pass"])
    return choose(res)
