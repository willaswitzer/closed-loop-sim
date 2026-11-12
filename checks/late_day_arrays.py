"""Late-day array check (Willa 2026-11-11; rule in sim/endpoint.py, ed1ee22): for each candidate
in E's late group (508, 463), the NWB electrodes table's group counts against day 0's (E spec v2's
check; electrode table only, never decoding output). Runs only after E reports (blind guard).
Output: checks/late_day_arrays.json.

    python checks/late_day_arrays.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import config, endpoint, guards, logio  # noqa: E402

OUT = config.ROOT / "checks" / "late_day_arrays.json"


def main():
    guards.install_write_guard()
    head, dirty = logio.git_state()
    res = {"git_head": head, "git_dirty": dirty, "E_REPORTED_COMMIT": config.E_REPORTED_COMMIT,
           "day0": endpoint.array_counts(0), "explicitly_excluded": endpoint.EXCLUDED, "candidates": {}}
    for d in endpoint.CANDIDATES:
        res["candidates"][d] = {"counts": endpoint.array_counts(d), "missing_arrays": endpoint.missing_arrays(d)}
    first = [d for d in endpoint.CANDIDATES if not res["candidates"][d]["missing_arrays"]]
    res["first_day_to_build"] = first[0] if first else None
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not first:
        raise SystemExit("every late-group candidate lacks an array day 0 records: stop and report")


if __name__ == "__main__":
    main()
