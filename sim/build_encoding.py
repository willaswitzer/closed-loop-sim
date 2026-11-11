"""Fit and store the encoding model of one recording day (models/encoding/day<d>.npz) and
record its fingerprint in models/encoding/manifest.json. Real sessions accept only models
listed in the manifest. Run from a clean tree and commit the outputs.

    python -m sim.build_encoding --day 0
"""
import argparse
import json

from . import config, data, guards
from .encoding import TERM_SETS, EncodingModel

DIR = config.ROOT / "models" / "encoding"
MANIFEST = DIR / "manifest.json"


def build(day):
    guards.check_day(day)
    labels, _ = data.day0_channels()
    Y, missing = data.pooled_channels(day, labels)
    s = data.session(day)
    train, val, _ = data.splits(day)
    clip = data.speed_clip(config.DAY0)          # J-3: monkey M's day-0 99th percentile, for every day
    pos_clip, acc_clip = data.kinematic_clips(config.DAY0)
    meta = {"day": day, "session": s["session"], "channels": labels, "n_missing_labels": missing,
            "source": "fit", "clips_from_day": config.DAY0}
    return EncodingModel.fit(Y, s["velocity"], train, val, clip, meta=meta, position=s["position"],
                             term_sets=TERM_SETS, pos_clip=pos_clip, acc_clip=acc_clip)


def load_for_day(day, allow_unlisted=False):
    """The stored model of a recording day, checked against the manifest."""
    guards.check_day(day)
    m = EncodingModel.load(DIR / f"day{day}.npz")
    if not allow_unlisted:
        man = json.loads(MANIFEST.read_text())
        if man.get(str(day)) != m.fingerprint():
            raise RuntimeError(f"day {day} encoding model fingerprint {m.fingerprint()} is not in the manifest")
    if m.meta.get("source") != "fit":
        raise RuntimeError("only models fit to the recordings may run in a session")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, required=True)
    a = ap.parse_args()
    guards.install_write_guard()
    m = build(a.day)
    DIR.mkdir(parents=True, exist_ok=True)
    m.save(DIR / f"day{a.day}.npz")
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    man[str(a.day)] = m.fingerprint()
    MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=True))
    print(f"day {a.day}: terms={m.terms} L={m.n_lags} tau={m.tau} k={m.A.shape[1]} rho={m.rho:.3f} "
          f"fingerprint {m.fingerprint()}")


if __name__ == "__main__":
    main()
