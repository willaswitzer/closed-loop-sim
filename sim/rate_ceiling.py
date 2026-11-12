"""Closed-loop encoder guard (Willa 2026-11-12, decision log f77e6b3; P1 encoder runaway).

Per channel c of a recording day's model: ceiling_c = ceil(MARGIN x monkey M's maximum observed
count per 20 ms bin on channel c), from the binned counts the model was fit on
(data.pooled_channels(day, day-0 labels)). The closed loop (Block) caps both the expected rate
and the sampled count at ceiling_c, and rescales the input velocity to the speed clip
(sim/encoding.Simulator, guard). Offline simulation on monkey kinematics is unguarded.

    python -m sim.rate_ceiling          # writes models/encoding/rate_ceiling.json (days with a model)
"""
import json

import numpy as np

from . import config

MARGIN = 1.5
PATH = config.ROOT / "models" / "encoding" / "rate_ceiling.json"


def compute(day):
    from . import data
    labels, _ = data.day0_channels()
    Y, _ = data.pooled_channels(day, labels)
    mx = np.asarray(Y).max(0)
    return {"channels": list(labels), "max_count_per_bin": [int(x) for x in mx],
            "ceiling": [int(np.ceil(MARGIN * x)) for x in mx], "margin": MARGIN,
            "source": f"day {day} binned counts (data.pooled_channels, {config.BIN * 1e3:.0f} ms bins)"}


def build(days):
    from . import guards
    out = {}
    for d in days:
        guards.check_day(d)
        out[str(d)] = compute(d)
    PATH.write_text(json.dumps(out, indent=1))
    return out


def ceiling_for(model):
    """The ceiling array for a model, or None for a model not fit to a recording day (test
    fixtures without a day, synthetic drift). A model fit to a recording day must have an entry
    whose channel labels match, or this refuses."""
    if model.meta.get("source") != "fit" or model.meta.get("day") not in config.RECORDING_DAYS:
        return None
    day = str(model.meta.get("day"))
    table = json.loads(PATH.read_text()) if PATH.exists() else {}
    if day not in table:
        raise RuntimeError(f"no rate ceiling for day {day} in {PATH.name}; run python -m sim.rate_ceiling")
    e = table[day]
    if list(e["channels"]) != list(model.meta.get("channels", e["channels"])):
        raise RuntimeError(f"rate ceiling channels for day {day} do not match the model's")
    c = np.asarray(e["ceiling"], dtype=np.float64)
    if len(c) != len(model.b):
        raise RuntimeError("rate ceiling length does not match the model's channel count")
    return c


if __name__ == "__main__":
    import sys
    from . import guards
    guards.install_write_guard()
    days = sorted(int(p.stem[3:]) for p in (config.ROOT / "models" / "encoding").glob("day*.npz"))
    res = build(days)
    print(json.dumps({d: {"ceiling_range": [min(e["ceiling"]), max(e["ceiling"])]} for d, e in res.items()}))
