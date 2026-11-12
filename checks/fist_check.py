"""Known-answer check of fist detection (J-20 clutch; Willa 2026-11-11).

Two clip sets, recorded at pilot session 1 (docs/pilot-protocol.md step 2): a TUNING set that
sets the threshold and a separate ACCEPTANCE set that tests it, so the acceptance rates are
not measured on the clips that chose the threshold.

    python checks/fist_check.py record --set tune --label open --seconds 20
    python checks/fist_check.py record --set tune --label fist --seconds 20
    python checks/fist_check.py threshold      # tuning set -> checks/fist_threshold.json
        (then commit the threshold to sim/config.py TRACKING["fist_ratio"])
    python checks/fist_check.py record --set accept --label open --seconds 20
    python checks/fist_check.py record --set accept --label fist --seconds 20
    python checks/fist_check.py evaluate       # acceptance set, committed threshold

Threshold rule (fixed before any clip): halfway between the 99th percentile of the tuning fist
frames' ratio and the 1st percentile of the tuning open frames' ratio (a fist has the lower
ratio); "overlap" is flagged when the first is not below the second. evaluate refuses unless
config's fist_ratio equals the threshold in checks/fist_threshold.json.
Clips are saved under data/clips/ (gitignored: video of me never enters the repo); only the
rates are committed (checks/fist_check.json). The first SETTLE_S of each clip is skipped
(getting into the pose). Reported per label: frames, no-hand rate, and
  false-clutch rate  = open-hand frames classified as fist
  missed-clutch rate = fist frames not classified as fist (no-hand frames count as missed)
Acceptance (Willa 2026-11-11): false-clutch <= 1%, missed-clutch <= 5%.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import config, guards, tracking  # noqa: E402

CLIPS = config.ROOT / "data" / "clips"
OUT = config.ROOT / "checks" / "fist_check.json"
SETTLE_S = 0.5
ACCEPT = {"false_clutch_max": 0.01, "missed_clutch_max": 0.05}   # Willa 2026-11-11


THRESHOLD_OUT = config.ROOT / "checks" / "fist_threshold.json"
SETS = ("tune", "accept")


def record(clip_set, label, seconds, camera):
    """One clip, recorded by the tracker process (OpenCV never loads next to pygame), with the
    live preview, landmarks and a detection indicator (Willa 2026-11-12: setup usability).
    The clip starts on SPACE, once the preview is showing; returns its path."""
    from sim.display import Renderer
    from sim.runner import _alive, mirrored, preview_until_space
    from sim.tracking import Tracker
    CLIPS.mkdir(parents=True, exist_ok=True)
    path = CLIPS / f"{clip_set}-{label}-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    what = "an OPEN hand" if label == "open" else "a FIST"
    tracker = Tracker("camera", camera, preview=True).start()
    r = Renderer(config.TASK["workspace_half_cm"], fullscreen=False)
    try:
        preview_until_space(r, tracker, [f"Clip: {what}, {seconds:.0f} s. Hold still for the first 5 s,",
                                         "then make reaching movements across the workspace.",
                                         "Press SPACE to start recording."], need_hand=False)
        tracker.record_start(path)
        t_end = time.time() + seconds
        while time.time() < t_end:
            _alive(tracker)
            left = t_end - time.time()
            step = "hold still" if seconds - left < 5 else "reach around"
            if r.preview(mirrored(tracker.preview()), [f"RECORDING {what}: {left:.0f} s ({step})"]) == "quit":
                tracker.record_stop()
                path.rename(path.with_name(path.name + ".stopped"))       # kept, but never globbed as a clip
                raise SystemExit("stopped while recording; the partial clip was renamed *.mp4.stopped and is not used")
            time.sleep(0.02)
        tracker.record_stop()
    finally:
        tracker.stop()
        r.close()
    print(f"saved {path}")
    return path


def ratios(path):
    """Per frame after SETTLE_S: the fist ratio, or None when no hand is detected."""
    import cv2
    import mediapipe as mp_
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    tracking.check_model()
    det = HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(tracking.MODEL)), running_mode=RunningMode.VIDEO, num_hands=1))
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.detect_for_video(mp_.Image(image_format=mp_.ImageFormat.SRGB,
                                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(1000 * i / fps))
        if i / fps >= SETTLE_S:
            out.append(tracking.fist_ratio([(p.x, p.y) for p in res.hand_landmarks[0]]) if res.hand_landmarks else None)
        i += 1
    det.close()
    return out


def clips(clip_set):
    rows = {"open": [], "fist": []}
    for p in sorted(CLIPS.glob(f"{clip_set}-*.mp4")):
        label = p.name.split("-")[1]
        if label in rows:
            rows[label] += ratios(p)
    return rows


def choose_threshold(open_r, fist_r):
    o = np.array([r for r in open_r if r is not None])
    f = np.array([r for r in fist_r if r is not None])
    if not len(o) or not len(f):
        raise SystemExit("the tuning set needs open and fist frames with a detected hand")
    hi_fist, lo_open = float(np.percentile(f, 99)), float(np.percentile(o, 1))
    return {"threshold": round((hi_fist + lo_open) / 2, 4), "fist_p99": hi_fist, "open_p01": lo_open,
            "overlap": hi_fist >= lo_open, "frames_open": int(len(o)), "frames_fist": int(len(f))}


def rates(open_r, fist_r, threshold):
    """false-clutch: open frames classified fist; missed: fist frames not classified fist
    (no-hand frames count as missed)."""
    res = {"fist_ratio_threshold": threshold, "settle_s": SETTLE_S, "acceptance": ACCEPT}
    for label, r in (("open", open_r), ("fist", fist_r)):
        n = len(r)
        res[label] = {"frames": n, "no_hand": sum(x is None for x in r) / max(n, 1),
                      "classified_fist": sum(x is not None and x < threshold for x in r) / max(n, 1)}
    res["false_clutch_rate"] = res["open"]["classified_fist"]
    nf = len(fist_r)
    res["missed_clutch_rate"] = sum(not (x is not None and x < threshold) for x in fist_r) / max(nf, 1)   # from counts
    res["pass"] = (res["open"]["frames"] > 0 and res["fist"]["frames"] > 0
                   and res["false_clutch_rate"] <= ACCEPT["false_clutch_max"]
                   and res["missed_clutch_rate"] <= ACCEPT["missed_clutch_max"])
    return res


def threshold():
    rows = clips("tune")
    res = choose_threshold(rows["open"], rows["fist"])
    THRESHOLD_OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def evaluate():
    th = config.TRACKING["fist_ratio"]
    chosen = json.loads(THRESHOLD_OUT.read_text())["threshold"] if THRESHOLD_OUT.exists() else None
    if chosen is None or abs(chosen - th) > 1e-9:
        raise SystemExit(f"config fist_ratio {th} is not the tuning-set threshold {chosen}; set and commit it first")
    rows = clips("accept")
    res = rates(rows["open"], rows["fist"], th)
    res["clip_set"] = "accept"
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    guards.install_write_guard()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--set", dest="clip_set", choices=SETS, required=True)
    r.add_argument("--label", choices=["open", "fist"], required=True)
    r.add_argument("--seconds", type=float, default=20)
    r.add_argument("--camera", type=int, default=0)
    rt = sub.add_parser("rates", help="rates of two given clips at a given threshold (smoke test; no file written)")
    rt.add_argument("open_clip")
    rt.add_argument("fist_clip")
    rt.add_argument("--threshold", type=float, required=True)
    sub.add_parser("threshold")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.clip_set, a.label, a.seconds, a.camera)
    elif a.cmd == "rates":
        print(json.dumps(rates(ratios(Path(a.open_clip)), ratios(Path(a.fist_clip)), a.threshold)))
    else:
        {"threshold": threshold, "evaluate": evaluate}[a.cmd]()


if __name__ == "__main__":
    main()
