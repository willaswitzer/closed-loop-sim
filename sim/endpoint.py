"""H11a's late day (Willa 2026-11-11, pre-registered before any later-day model exists).

A late-day model QUALIFIES iff it passes every gate the day-0 model passes (G2, G3, G5) and is
no worse than day 0 on the gates day 0 fails: G1 median PSTH r >= 0.307 - 0.05, and G4 maximum
eigenvalue ratio <= 2.54 + 0.5 (day-0 values from e36499b). Day 508 if it qualifies; otherwise
the latest recording day that qualifies, tried in descending order; if none: stop and report.
Gate results: checks/encoding_known_answer_day<d>.json (checks/encoding_known_answer.py --day d).
"""
import json

from . import config

PREFERRED = 508
CANDIDATES = sorted((d for d in config.RECORDING_DAYS if d > 0), reverse=True)    # 508, 463, ..., 14
MUST_PASS = ("G2_pseudo_r2", "G3_mean_rate", "G5_decoder")
DAY0_G1_R, DAY0_G4_MAX = 0.307, 2.54
G1_MIN = DAY0_G1_R - 0.05
G4_MAX = DAY0_G4_MAX + 0.5


def gate_file(day):
    return config.ROOT / "checks" / f"encoding_known_answer_day{day}.json"


def qualifies(res):
    """(ok, reasons) for one day's gate JSON."""
    why = [f"{g} fails" for g in MUST_PASS if not res[g]["pass"]]
    r1 = res["G1_psth"]["median_r"]
    if not r1 >= G1_MIN:
        why.append(f"G1 median r {r1:.3f} < {G1_MIN:.3f}")
    r4 = max(res["G4_shared_noise"]["ratio"])
    if not r4 <= G4_MAX:
        why.append(f"G4 max ratio {r4:.2f} > {G4_MAX:.2f}")
    return not why, why


def choose(results):
    """results: {day: gate JSON} for the days checked so far. Returns (day, reason), or
    (None, next day to build and check); stops when no candidate qualifies."""
    failed = []
    for d in CANDIDATES:
        if d not in results:
            return None, d
        ok, why = qualifies(results[d])
        if ok:
            return d, ("day 508 qualifies" if d == PREFERRED else
                       "fallback: " + "; ".join(failed) + f"; day {d} qualifies")
        failed.append(f"day {d}: " + ", ".join(why))
    raise SystemExit("no later recording day's model qualifies: stop and report. " + " | ".join(failed))


def from_files():
    return choose({d: json.loads(gate_file(d).read_text()) for d in CANDIDATES if gate_file(d).exists()})
