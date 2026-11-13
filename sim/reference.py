"""Setup reference position and hand scale (Willa 2026-11-12; docs/pilot-protocol.md amendment).

Why: P2 tuning block 1 clutched about twice as often as P1 block 3 with the same settings, with a
larger range of motion in the image. A block logs the hand only relative to the origin set at setup,
so the hand's place in the image, and its apparent size (a proxy for distance to the camera), were not
recorded. Every setup now shows where the hand is against a reference, and every block logs a
per-tick hand scale.

Reference: P1's fist-check accept-open clip (data/clips/accept-open-20261112-171414.mp4; the same
sitting as P1's tuning blocks, recorded before them), because P1 tuning block 3's image position cannot
be rebuilt (its origin was not logged; Willa's choice). The median over the whole clip (5 s held still,
then reaches across the workspace) is the reference; the held-still part is reported next to it.
Built by `python -m sim.reference build` from committed code into pilot/reference_P1.json.

Units: MediaPipe's normalized image coordinates (raw camera image, not mirrored). Distances are in
image-width units: dy is scaled by the frame's height/width (480/640), so a distance means the same
number of pixels in either direction.
  hand scale        wrist (landmark 0) to index-finger knuckle (landmark 5, index MCP)
  at the reference  the tracked landmark (5) within TOLERANCE = 0.05 image widths of the reference
                    (32 px of 640; 2.5 cm of hand movement at gain 50 cm per unit), AND (Willa 2026-11-12,
                    after P2) the hand scale within SCALE_RANGE = 0.85-1.15 of the reference's, a distance
                    check shown as "closer" / "farther". The screens ask for a still hand, so the ratio is
                    to the clip's held-still hand scale (SCREEN_SCALE_PART); the whole-clip ratio is logged too.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from . import config

REFERENCE_JSON = config.ROOT / "pilot" / "reference_P1.json"
REFERENCE_CLIP = config.ROOT / "data" / "clips" / "accept-open-20261112-171414.mp4"
TOLERANCE = 0.05
ASPECT = 480 / 640                 # frame height / width (the tracker asks the camera for 640 x 480)
HOLD_S = 5.0                       # the clips' held-still part (docs/pilot-protocol.md, step 2)
SCALE_RANGE = (0.85, 1.15)         # hand scale / reference hand scale (distance check)
SCREEN_SCALE_PART = "held_still"   # the screens compare a still hand with the clip's held-still part


def width_units(dx, dy, aspect=ASPECT):
    """A displacement in normalized image coordinates, in image-width units."""
    return dx, dy * aspect


def hand_scale(lms, aspect=ASPECT):
    """Wrist (0) to index-finger knuckle (5) distance in image-width units; lms: 21 (x, y)."""
    dx, dy = width_units(lms[5][0] - lms[0][0], lms[5][1] - lms[0][1], aspect)
    return math.hypot(dx, dy)


def offset(xy, ref_xy, aspect=ASPECT):
    """(dx, dy, distance) from the reference to xy, in image-width units (raw image axes)."""
    dx, dy = width_units(xy[0] - ref_xy[0], xy[1] - ref_xy[1], aspect)
    return dx, dy, math.hypot(dx, dy)


def at_reference(xy, ref_xy, tol=TOLERANCE, aspect=ASPECT):
    return offset(xy, ref_xy, aspect)[2] <= tol


def load(path=REFERENCE_JSON):
    """The reference record, or None if it has not been built."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def screen_scale(ref):
    """The reference hand scale the setup and pre-block screens compare with (held-still part;
    the whole-clip value if the record has no parts)."""
    part = ref.get("parts", {}).get(SCREEN_SCALE_PART)
    if part is not None and part.get("hand_scale"):
        return part["hand_scale"]
    return ref["hand_scale"]


def scale_ratio(scale, ref):
    """hand scale / the screens' reference hand scale, or None without a scale."""
    if ref is None or scale is None or math.isnan(scale):
        return None
    return scale / screen_scale(ref)


def distance_ok(scale, ref, scale_range=SCALE_RANGE):
    ratio = scale_ratio(scale, ref)
    return ratio is not None and scale_range[0] <= ratio <= scale_range[1]


def status_line(xy, ref, tol=TOLERANCE, scale=None):
    """The setup screen's line: 'hand at reference: yes' or 'no' with which way to move, in the
    mirrored (selfie) view the participant sees: raw image x grows to the participant's left."""
    if ref is None:
        return "hand at reference: (no reference)"
    if xy is None:
        return "hand at reference: no hand"
    dx, dy, dist = offset(xy, ref["position"], ref.get("aspect", ASPECT))
    ratio = scale_ratio(scale, ref)
    size = ""
    size_ok = True
    if scale is not None:
        size_ok = distance_ok(scale, ref)
        if ratio is None:
            size = "; hand size unknown"
        elif ratio < SCALE_RANGE[0]:
            size = f"; hand size {ratio:.2f}x: move closer"
        elif ratio > SCALE_RANGE[1]:
            size = f"; hand size {ratio:.2f}x: move farther"
        else:
            size = f"; hand size {ratio:.2f}x ok"
    if dist <= tol and size_ok:
        return f"hand at reference: yes ({dist:.3f} of {tol:.2f}{size})"
    if dist <= tol:
        return f"hand at reference: no (position ok{size})"
    moves = []
    if abs(dx) > tol / 2:
        if dx > 0:
            moves.append("right")      # raw x too large = too far to the participant's left
        else:
            moves.append("left")
    if abs(dy) > tol / 2:
        if dy > 0:
            moves.append("up")         # image y points down
        else:
            moves.append("down")
    return f"hand at reference: no ({dist:.3f} > {tol:.2f}; move {' and '.join(moves) or 'a little'}{size})"


def setup_record(xy, scale, ref, tol=TOLERANCE):
    """What a setup logs when the origin is set: the origin itself, and the check against the reference."""
    rec = {"origin_xy": [float(xy[0]), float(xy[1])], "hand_scale": None if scale is None or math.isnan(scale) else float(scale),
           "reference": None, "tolerance": tol}
    if ref is not None:
        dx, dy, dist = offset(xy, ref["position"], ref.get("aspect", ASPECT))
        rec["reference"] = {"source": ref["source"], "position": ref["position"], "hand_scale": ref["hand_scale"]}
        rec["offset"] = [dx, dy]
        rec["distance"] = dist
        rec["position_ok"] = dist <= tol
        rec["hand_scale_reference"] = screen_scale(ref)
        rec["hand_scale_ratio"] = scale_ratio(rec["hand_scale"], ref)       # to the held-still scale
        rec["scale_range"] = list(SCALE_RANGE)
        rec["distance_ok"] = distance_ok(rec["hand_scale"], ref)
        rec["at_reference"] = rec["position_ok"] and rec["distance_ok"]
        if rec["hand_scale"] is not None and ref["hand_scale"]:
            rec["hand_scale_ratio_whole_clip"] = rec["hand_scale"] / ref["hand_scale"]
    return rec


def mirrored_marker(ref):
    """The reference in the preview's mirrored coordinates (0-1), or None."""
    if ref is None:
        return None
    return (1.0 - ref["position"][0], ref["position"][1])


# ---------------------------------------------------------------- building the reference
def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return None
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def summarize(frames, fps, landmark=config.TRACKING["landmark"], hold_s=HOLD_S, aspect=ASPECT):
    """frames: per video frame, the 21 landmarks or None. Medians of the tracked landmark's position
    and of the hand scale, over the whole clip and over its held-still part."""
    out = {}
    for name, last in (("whole_clip", len(frames)), ("held_still", int(round(hold_s * fps)))):
        xs, ys, sc = [], [], []
        for lms in frames[:last]:
            if lms is None:
                continue
            xs.append(lms[landmark][0])
            ys.append(lms[landmark][1])
            sc.append(hand_scale(lms, aspect))
        out[name] = {"frames_with_hand": len(xs), "frames": min(last, len(frames)),
                     "position": [_median(xs), _median(ys)], "hand_scale": _median(sc)}
    return out


def build(clip=REFERENCE_CLIP, out=REFERENCE_JSON):
    import cv2
    import mediapipe as mp_
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    from . import tracking
    tracking.check_model()
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(tracking.MODEL)),
                                 running_mode=RunningMode.VIDEO, num_hands=1)
    det = HandLandmarker.create_from_options(opts)
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = det.detect_for_video(mp_.Image(image_format=mp_.ImageFormat.SRGB, data=rgb), int(1000 * i / fps))
        if res.hand_landmarks:
            frames.append([(p.x, p.y) for p in res.hand_landmarks[0]])
        else:
            frames.append(None)
        i += 1
    det.close()
    cap.release()
    if len(frames) == 0:
        raise SystemExit(f"{clip}: no frames read")
    aspect = h / w
    parts = summarize(frames, fps, aspect=aspect)
    whole = parts["whole_clip"]
    if whole["frames_with_hand"] < 0.9 * len(frames):
        raise SystemExit(f"{clip}: a hand in only {whole['frames_with_hand']} of {len(frames)} frames")
    rec = {"source": f"P1 fist-check accept-open clip ({Path(clip).name}), whole-clip median (Willa 2026-11-12)",
           "clip": Path(clip).name, "clip_sha256": hashlib.sha256(Path(clip).read_bytes()).hexdigest(),
           "fps": fps, "frame_size": [int(w), int(h)], "aspect": aspect, "landmark": config.TRACKING["landmark"],
           "position": whole["position"], "hand_scale": whole["hand_scale"], "tolerance": TOLERANCE,
           "parts": parts, "coordinates": "MediaPipe normalized, raw (unmirrored) camera image"}
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--clip", default=str(REFERENCE_CLIP))
    ap.add_argument("--out", default=str(REFERENCE_JSON))
    a = ap.parse_args()
    print(json.dumps(build(Path(a.clip), Path(a.out)), indent=1))


if __name__ == "__main__":
    main()
