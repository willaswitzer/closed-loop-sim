"""Known-answer check of fist detection (J-20 clutch; Willa 2026-11-11).

Record labelled clips (at the pilot), then classify every frame with the same landmarker and
fist rule the tracker uses:

    python checks/fist_check.py record --label open --seconds 20
    python checks/fist_check.py record --label fist --seconds 20
    python checks/fist_check.py evaluate

Clips are saved under data/clips/ (gitignored: video of me never enters the repo); only the
rates are committed (checks/fist_check.json). The first SETTLE_S of each clip is skipped
(getting into the pose). Reported per label: frames, no-hand rate, and
  false-clutch rate  = open-hand frames classified as fist
  missed-clutch rate = fist frames not classified as fist (no-hand frames count as missed)
Acceptance (PROPOSED, for Willa to set before the freeze): false-clutch <= 1%, missed-clutch <= 5%.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim import config, guards, tracking  # noqa: E402

CLIPS = config.ROOT / "data" / "clips"
OUT = config.ROOT / "checks" / "fist_check.json"
SETTLE_S = 0.5
ACCEPT = {"false_clutch_max": 0.01, "missed_clutch_max": 0.05}   # PROPOSED


def record(label, seconds, camera):
    import cv2
    CLIPS.mkdir(parents=True, exist_ok=True)
    path = CLIPS / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    cap = cv2.VideoCapture(camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t_end = time.time() + seconds
    while time.time() < t_end:
        ok, frame = cap.read()
        if ok:
            out.write(frame)
    out.release()
    cap.release()
    print(f"saved {path}")


def classify(path):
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
            if res.hand_landmarks:
                r = tracking.fist_ratio([(p.x, p.y) for p in res.hand_landmarks[0]])
                out.append(("fist" if r < tracking.FIST_RATIO else "open", r))
            else:
                out.append(("none", None))
        i += 1
    det.close()
    return out


def evaluate():
    rows = {"open": [], "fist": []}
    for p in sorted(CLIPS.glob("*.mp4")):
        label = p.name.split("-")[0]
        if label in rows:
            rows[label] += classify(p)
    res = {"fist_ratio_threshold": tracking.FIST_RATIO, "settle_s": SETTLE_S, "acceptance_proposed": ACCEPT}
    for label, r in rows.items():
        n = len(r)
        res[label] = {"frames": n, "no_hand": sum(c == "none" for c, _ in r) / max(n, 1),
                      "classified_fist": sum(c == "fist" for c, _ in r) / max(n, 1)}
    res["false_clutch_rate"] = res["open"]["classified_fist"]
    res["missed_clutch_rate"] = 1 - res["fist"]["classified_fist"]
    res["pass"] = (res["open"]["frames"] > 0 and res["fist"]["frames"] > 0
                   and res["false_clutch_rate"] <= ACCEPT["false_clutch_max"]
                   and res["missed_clutch_rate"] <= ACCEPT["missed_clutch_max"])
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    guards.install_write_guard()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--label", choices=["open", "fist"], required=True)
    r.add_argument("--seconds", type=float, default=20)
    r.add_argument("--camera", type=int, default=0)
    sub.add_parser("evaluate")
    a = ap.parse_args()
    record(a.label, a.seconds, a.camera) if a.cmd == "record" else evaluate()


if __name__ == "__main__":
    main()
