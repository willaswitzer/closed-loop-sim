"""Hand tracking in its own process (camera + MediaPipe), so that (1) OpenCV's bundled SDL never
loads next to pygame's and (2) landmark inference does not compete with the 50 Hz loop for
the GIL. The main process reads only the latest sample from shared memory.

Shared record: [seq, t_capture, x, y, ok, inference_ms, fps, fist]. fist (J-20 clutch): the
mean fingertip-to-wrist distance (landmarks 8, 12, 16, 20 to 0) over the wrist-to-middle-MCP
distance (0 to 9) is below FIST_RATIO (an open hand is ~1.8-2, a fist ~1). t_capture is
time.perf_counter() in the tracker process; on macOS it is mach_absolute_time, which is
system-wide, so the main process can compare it with its own perf_counter().

source="blank" runs the real landmarker on noise frames (no camera, no hand): it loads the
CPU like real tracking, for the latency gate (§8.1 test 5).
"""
import hashlib
import multiprocessing as mp
import time
from pathlib import Path

from . import config

MODEL = config.ROOT / "models" / "mediapipe" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
N_FIELDS = 8
FIST_RATIO = config.TRACKING["fist_ratio"]


def fist_ratio(lms):
    """lms: sequence of 21 (x, y) landmarks."""
    import math
    w = lms[0]
    palm = math.dist(w, lms[9])
    tips = [math.dist(w, lms[i]) for i in (8, 12, 16, 20)]
    return (sum(tips) / 4) / max(palm, 1e-6)


def check_model(path=MODEL):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if h != MODEL_SHA256:
        raise RuntimeError(f"{path}: sha256 {h} != {MODEL_SHA256}; download {MODEL_URL}")


def _tracker_main(shared, lock, stop, source, camera_index, landmark, model_path, ready, fist_threshold=FIST_RATIO):
    import cv2
    import mediapipe as mp_
    import numpy as np
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    opts = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                 running_mode=RunningMode.VIDEO, num_hands=1)
    det = HandLandmarker.create_from_options(opts)
    cap = None
    if source == "camera":
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 60)
        if not cap.isOpened():
            ready.set()
            raise RuntimeError("camera did not open")
    rng = np.random.default_rng(0)
    ready.set()
    seq, t_prev, fps = 0, None, 0.0
    t_start = time.perf_counter()
    while not stop.is_set():
        if cap is not None:
            ok_frame, frame = cap.read()
            t_cap = time.perf_counter()
            if not ok_frame:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            if t_prev is not None:
                time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t_prev)))
            t_cap = time.perf_counter()
            rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        res = det.detect_for_video(mp_.Image(image_format=mp_.ImageFormat.SRGB, data=rgb),
                                   int(1000 * (t_cap - t_start)))
        inf_ms = 1e3 * (time.perf_counter() - t0)
        ok, x, y, fist = 0.0, 0.0, 0.0, 0.0
        if res.hand_landmarks:
            hl = res.hand_landmarks[0]
            lm = hl[landmark]
            ok, x, y = 1.0, float(lm.x), float(lm.y)
            fist = float(fist_ratio([(p.x, p.y) for p in hl]) < fist_threshold)
        if t_prev is not None:
            fps = 0.9 * fps + 0.1 / max(t_cap - t_prev, 1e-6) if fps else 1 / max(t_cap - t_prev, 1e-6)
        t_prev = t_cap
        seq += 1
        with lock:
            shared[:] = [seq, t_cap, x, y, ok, inf_ms, fps, fist]
    if cap is not None:
        cap.release()
    det.close()


class Tracker:
    """Start/stop the tracker process; latest() returns (seq, t_capture, (x, y), ok, fist)."""

    def __init__(self, source="camera", camera_index=0, landmark=config.TRACKING["landmark"],
                 fist_threshold=config.TRACKING["fist_ratio"]):
        check_model()
        ctx = mp.get_context("spawn")
        self.lock = ctx.Lock()
        self.shared = ctx.Array("d", N_FIELDS, lock=False)
        self.stop_ev = ctx.Event()
        self.ready = ctx.Event()
        self.proc = ctx.Process(target=_tracker_main, daemon=True,
                                args=(self.shared, self.lock, self.stop_ev, source, camera_index,
                                      landmark, str(MODEL), self.ready, float(fist_threshold)))

    def start(self, timeout=30):
        self.proc.start()
        if not self.ready.wait(timeout):
            raise RuntimeError("tracker did not start")
        if not self.proc.is_alive():
            raise RuntimeError("tracker process exited (camera permission?)")
        return self

    def latest(self):
        with self.lock:
            seq, t, x, y, ok, inf_ms, fps, fist = list(self.shared)
        return int(seq), t, (x, y), bool(ok), bool(fist)

    def stats(self):
        with self.lock:
            seq, t, x, y, ok, inf_ms, fps, fist = list(self.shared)
        return {"frames": int(seq), "inference_ms": inf_ms, "fps": fps, "fist": bool(fist)}

    def stop(self):
        self.stop_ev.set()
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()
