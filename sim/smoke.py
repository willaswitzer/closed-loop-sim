"""Smoke test (Willa 2026-11-12): a software and usability check of the real-camera path. NOT a
pilot session and not counted toward the 3-pilot cap; default settings, no tuning decisions.
Day 0 only. Output: smoke/<run>/ (the analysis refuses smoke/, as pilot/: sim/guards.py).
Clips go to data/clips/ (gitignored). It never shows a task outcome (no success, acquisition
time, path efficiency or bits/s), only setup and safety numbers: frame rate, tracking loss,
latency, jitter, fist-detection rates, and the per-tick stall table (sim/loop.stall_table).

    python -m sim.runner smoke --step camera        # starts a new run directory
    python -m sim.runner smoke --step fist          # two 10 s clips (open, fist), default threshold
    python -m sim.runner smoke --step hand          # latency self-test + one 16-trial hand block
    python -m sim.runner smoke --step decoder       # Kalman fit on the smoke hand block + an 8-trial decoder block
"""
import importlib.util
import json
import time
from datetime import datetime

import numpy as np

from . import build_encoding, config, data, decoders, guards, logio
from .loop import Block, RealClock, stall_table

SMOKE = config.ROOT / "smoke"
HAND_TRIALS, DECODER_TRIALS, FIST_SECONDS = 16, 8, 10


def run_dir(new=False):
    SMOKE.mkdir(exist_ok=True)
    if new:
        d = SMOKE / f"run-{datetime.now():%Y%m%d-%H%M%S}"
        d.mkdir()
        (d / "README.txt").write_text("Smoke test (Willa 2026-11-12): not a pilot session, not counted toward the "
                                      "3-pilot cap. Default settings; no tuning decisions. Never analysed.\n")
        return d
    runs = sorted(SMOKE.glob("run-*"))
    if not runs:
        raise SystemExit("no smoke run yet: start with --step camera")
    return runs[-1]


def _save(d, name, obj):
    (d / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))
    print(json.dumps(obj, indent=1, default=str))


def safety_only(b, enc):
    """Setup and safety numbers of a block; never a task outcome."""
    from .pilot import _safety
    A = b.arrays()
    return {**_safety(b, enc), "minutes": len(A["tick"]) * config.BIN / 60,
            "clutched_frac": float(A["clutched"].mean()), "n_trials_run": len(b.trials()),
            "stalls": stall_table(A), "gc_collections": int(A["gc_n"].sum())}


def step_camera(a, d):
    from .runner import camera_check
    _save(d, "camera", {"step": "camera", "time": datetime.now().isoformat(timespec="seconds"),
                        **camera_check(a.seconds, a.camera)})


def step_fist(a, d):
    """Two clips with the live preview (recorded by the tracker process); rates at the default
    threshold computed in a separate process, so OpenCV never loads next to pygame."""
    import subprocess
    import sys
    spec = importlib.util.spec_from_file_location("fist_check", config.ROOT / "checks" / "fist_check.py")
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    paths = {label: fc.record("smoke", label, FIST_SECONDS, a.camera) for label in ("open", "fist")}
    th = config.TRACKING["fist_ratio"]
    out = subprocess.run([sys.executable, str(config.ROOT / "checks" / "fist_check.py"), "rates",
                          str(paths["open"]), str(paths["fist"]), "--threshold", str(th)],
                         capture_output=True, text=True, check=True).stdout
    res = json.loads(out.strip().splitlines()[-1])
    _save(d, "fist", {"step": "fist", "threshold_used": f"default config value {th} (not tuned)",
                      "clips": {k: v.name for k, v in paths.items()}, **res})


def _block(a, d, mode, n, seed, label, decoder=None):
    from .display import Renderer
    from .runner import latency_selftest, pre_block, setup_camera
    from .tracking import Tracker
    guards.check_day(0)
    enc = build_encoding.load_for_day(0)
    targets, dist = data.target_layout(0)
    P = dict(config.TASK, target_distance_cm=dist)
    tracker = Tracker("camera", a.camera, fist_threshold=config.TRACKING["fist_ratio"], preview=True,
                      preview_on=False).start()                 # Willa 2026-11-12: hand-position screens
    r = Renderer(P["workspace_half_cm"], fullscreen=not a.window)
    try:
        hand = setup_camera(r, tracker, config.TRACKING)
        try:
            lat = latency_selftest(enc, hand, targets, P, renderer=r)
        except SystemExit as e:                     # abort during the self-test: reason recorded
            _save(d, f"{label}_aborted", {"step": label, "aborted": str(e), "phase": "timing self-test"})
            raise
        if r.message(f"Smoke test: {label} block ({n} trials)\nPress SPACE to start") == "quit":
            raise SystemExit("stopped")
        pre_block(r, tracker, hand, label)                      # Willa 2026-11-12
        b = Block(mode, enc, seed, hand, targets, P, n, seed, decoder=decoder, clock=RealClock(), renderer=r,
                  meta={"smoke": True, "label": label}).run()
        logio.save_block(b, d, label, {"smoke": True})
        if b.meta.get("aborted"):
            raise SystemExit(f"smoke {label} block stopped: {b.meta['aborted']} (block log saved)")
        r.message("Block done. Thank you.", wait_key=False)
        time.sleep(1.0)
        return {"step": label, "latency_selftest": lat, "setup": hand.setup, "aborted": b.meta.get("aborted"),
                "completed": b.meta.get("completed"), "tracker": tracker.stats(), **safety_only(b, enc)}
    finally:
        tracker.stop()
        r.close()


def step_hand(a, d):
    _save(d, "hand_usability", _block(a, d, "hand", HAND_TRIALS, 9001, "hand"))


def step_decoder(a, d):
    if not (d / "hand.npz").exists():
        raise SystemExit("run --step hand first (the decoder is fit on the smoke hand block)")
    A = dict(np.load(d / "hand.npz"))
    X, y = A["smoothed"].astype(np.float32), A["hand_vel"].astype(np.float32)
    t0 = time.time()
    dec = decoders.fit("Kalman", X, y, A["hand_pos"], np.ones(len(X), bool), clutched=A["clutched"].astype(bool))
    fit_s = time.time() - t0
    out = _block(a, d, "decoder", DECODER_TRIALS, 9002, "decoder", decoder=dec)
    _save(d, "decoder_usability", {**out, "fit_seconds": fit_s, "decoder_fingerprint": dec.fingerprint()})


def cmd_smoke(a):
    d = run_dir(new=a.step == "camera")
    {"camera": step_camera, "fist": step_fist, "hand": step_hand, "decoder": step_decoder}[a.step](a, d)
    print(f"\nsmoke step '{a.step}' saved under {d}")
