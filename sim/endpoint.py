"""H11a's late day (Willa 2026-11-11, pre-registered before any later-day model exists; amended
the same day, before any run of it).

Candidates: J's recording days in E's LATE group (days 462-508, experiment-e-drift spec v2),
latest first: 508, 463. Earlier days are never candidates (no fallback to early days).
Excluded before any model is built: a day whose session lacks an entire array that day 0
records (E spec v2's rule, the same raw electrode-table check: electrode-group counts, never
decoding output). Day 144 (2014-06-27, M1 only, excluded from E) is listed explicitly too.
A candidate's model QUALIFIES iff it passes every gate the day-0 model passes (G2, G3, G5) and
is no worse than day 0 on the gates day 0 fails: G1 median PSTH r >= 0.307 - 0.05; G4 eigenvalue
ratios (sim/real) with max <= 2.54 + 0.5 and min >= 0.5 (day-0 values from e36499b).
Day 508 if it qualifies; otherwise the latest candidate that qualifies; if none: stop and report.
Gate results: checks/encoding_known_answer_day<d>.json (checks/encoding_known_answer.py --day d).
"""
import json

from . import config, guards

PREFERRED = 508
E_LATE_GROUP = (462, 508)                    # experiment-e-drift-v2.md "Groups"
EXCLUDED = {144: "2014-06-27 records only the M1 array (no PMd); excluded from E by its spec v2"}
CANDIDATES = sorted((d for d in config.RECORDING_DAYS
                     if E_LATE_GROUP[0] <= d <= E_LATE_GROUP[1] and d not in EXCLUDED), reverse=True)
MUST_PASS = ("G2_pseudo_r2", "G3_mean_rate", "G5_decoder")
DAY0_G1_R, DAY0_G4_MAX = 0.307, 2.54
G1_MIN = DAY0_G1_R - 0.05
G4_MAX = DAY0_G4_MAX + 0.5
G4_MIN = 0.5


def gate_file(day):
    return config.ROOT / "checks" / f"encoding_known_answer_day{day}.json"


def array_counts(day):
    """Electrode-group counts of a session's NWB electrodes table (read-only; blind-guarded)."""
    from pynwb import NWBHDF5IO

    from . import data
    guards.check_day(day)
    with NWBHDF5IO(str(data.nwb_path(day)), "r", load_namespaces=True) as io:
        return {str(k): int(v) for k, v in io.read().electrodes.to_dataframe()["group_name"].value_counts().items()}


def missing_arrays(day, counts=array_counts):
    """Arrays day 0 records (>= 1 electrode) of which the day has no electrode."""
    d0, dd = counts(0), counts(day)
    return sorted(g for g, n in d0.items() if n > 0 and dd.get(g, 0) == 0)


def qualifies(res):
    """(ok, reasons) for one day's gate JSON."""
    why = [f"{g} fails" for g in MUST_PASS if not res[g]["pass"]]
    r1 = res["G1_psth"]["median_r"]
    if not r1 >= G1_MIN:
        why.append(f"G1 median r {r1:.3f} < {G1_MIN:.3f}")
    ratios = res["G4_shared_noise"]["ratio"]
    if not max(ratios) <= G4_MAX:
        why.append(f"G4 max ratio {max(ratios):.2f} > {G4_MAX:.2f}")
    if not min(ratios) >= G4_MIN:
        why.append(f"G4 min ratio {min(ratios):.2f} < {G4_MIN:.2f}")
    return not why, why


def choose(results, missing=missing_arrays):
    """results: {day: gate JSON} for the days checked so far; missing: day -> arrays it lacks.
    Returns (day, reason), or (None, next day to build and check); stops when none qualifies."""
    failed = []
    for d in CANDIDATES:
        lacks = missing(d)
        if lacks:
            failed.append(f"day {d}: excluded, lacks array(s) {', '.join(lacks)} that day 0 records")
            continue
        if d not in results:
            return None, d
        ok, why = qualifies(results[d])
        if ok:
            return d, ("day 508 qualifies" if d == PREFERRED else "fallback: " + "; ".join(failed) + f"; day {d} qualifies")
        failed.append(f"day {d}: " + ", ".join(why))
    raise SystemExit("no recording day in E's late group qualifies: stop and report. " + " | ".join(failed))


def from_files():
    return choose({d: json.loads(gate_file(d).read_text()) for d in CANDIDATES if gate_file(d).exists()})
