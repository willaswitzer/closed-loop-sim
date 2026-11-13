"""Hand tracking in its own process (camera + MediaPipe), so that (1) OpenCV's bundled SDL never
loads next to pygame's and (2) landmark inference does not compete with the 50 Hz loop for
the GIL. The main process reads only the latest sample from shared memory.

Shared record: [seq, t_capture, x, y, ok, inference_ms, fps, fist, scale]. fist (J-20 clutch): the
mean fingertip-to-wrist distance (landmarks 8, 12, 16, 20 to 0) over the wrist-to-middle-MCP
distance (0 to 9) is below FIST_RATIO (an open hand is ~1.8-2, a fist ~1). t_capture is
time.perf_counter() in the tracker process; on macOS it is mach_absolute_time, which is
system-wide, so the main process can compare it with its own perf_counter(). scale (Willa
2026-11-12): the hand scale, wrist to index-finger knuckle in image-width units
(sim/reference.py), a proxy for the hand's distance to the camera; NaN without a hand.

preview=True (setup steps only: camera check, fist check; Willa 2026-11-12) also shares a
downscaled RGB frame and the 21 landmarks for a live preview, and lets the main process record
clips through this process (record_start/record_stop), so OpenCV never loads next to pygame.
Trackers for blocks are started without it. Willa 2026-11-12: block paths start a preview
tracker with the preview switched off (preview_on=False); runner.reference_screen switches it on
only for the pre-block screen and off again before the block, and Block refuses to start while it
is on. With the preview off the process copies no frame and no landmarks.

source="blank" runs the real landmarker on noise frames (no camera, no hand): it loads the
CPU like real tracking, for the latency gate (§8.1 test 5).
"""
import hashlib
import multiprocessing as mp
import time
from pathlib import Path

from . import config, reference

MODEL = config.ROOT / "models" / "mediapipe" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
N_FIELDS = 9
FIRST_FRAME_S = 5.0
PREVIEW_W, PREVIEW_H = 320, 240
N_LMS = 21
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


def _put_error(err, msg):
    b = str(msg).encode()[:511]
    err[:len(b) + 1] = b + b"\0"


def _tracker_main(shared, lock, stop, source, camera_index, landmark, model_path, ready, failed, err,
                  fist_threshold=FIST_RATIO, preview=None, lms=None, rec_path=None, rec_on=None, rec_done=None,
                  blank_fps=30.0, preview_on=None):
    """Ready is set only after the camera opened and the first frame was processed (Willa
    2026-11-12); any failure is written to err and flagged in failed, so the main process can
    refuse to start or abort a block with the reason."""
    try:
        _tracker_loop(shared, lock, stop, source, camera_index, landmark, model_path, ready, fist_threshold,
                      preview, lms, rec_path, rec_on, rec_done, blank_fps, preview_on)
    except BaseException as e:                       # noqa: BLE001 - reported to the main process
        _put_error(err, f"{type(e).__name__}: {e}")
        failed.set()


def _tracker_loop(shared, lock, stop, source, camera_index, landmark, model_path, ready, fist_threshold,
                  preview, lms, rec_path, rec_on, rec_done, blank_fps=30.0, preview_on=None):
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
            raise RuntimeError(f"camera {camera_index} did not open (macOS camera permission for the terminal app?)")
    rng = np.random.default_rng(0)
    t_first = time.perf_counter()
    seq, t_prev, fps = 0, None, 0.0
    t_start = time.perf_counter()
    writer = None
    while not stop.is_set():
        if cap is not None:
            ok_frame, frame = cap.read()
            t_cap = time.perf_counter()
            if not ok_frame:
                if seq == 0 and t_cap - t_first > FIRST_FRAME_S:
                    raise RuntimeError(f"camera {camera_index} opened but gave no frame within {FIRST_FRAME_S:.0f} s")
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            if t_prev is not None:
                time.sleep(max(0.0, 1 / blank_fps - (time.perf_counter() - t_prev)))
            t_cap = time.perf_counter()
            rgb = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        res = det.detect_for_video(mp_.Image(image_format=mp_.ImageFormat.SRGB, data=rgb),
                                   int(1000 * (t_cap - t_start)))
        inf_ms = 1e3 * (time.perf_counter() - t0)
        ok, x, y, fist, scale = 0.0, 0.0, 0.0, 0.0, float("nan")
        if res.hand_landmarks:
            hl = res.hand_landmarks[0]
            lm = hl[landmark]
            ok, x, y = 1.0, float(lm.x), float(lm.y)
            pts2 = [(p.x, p.y) for p in hl]
            fist = float(fist_ratio(pts2) < fist_threshold)
            scale = reference.hand_scale(pts2)
        if preview is not None and (preview_on is None or preview_on.is_set()):   # setup screens only
            small = cv2.resize(rgb, (PREVIEW_W, PREVIEW_H))
            pts = ([c for p in res.hand_landmarks[0] for c in (p.x, p.y)] if res.hand_landmarks
                   else [float("nan")] * (2 * N_LMS))
            with lock:
                np.frombuffer(preview, dtype=np.uint8)[:] = small.reshape(-1)
                lms[:] = pts
            if rec_on.is_set():
                if writer is None:
                    path = bytes(rec_path[:]).split(b"\0", 1)[0].decode()
                    h, w = rgb.shape[:2]
                    # the clip's frame rate is the measured one (Willa 2026-11-12: a fixed 30 fps label
                    # made ~23 fps clips play fast and shifted the settle skip)
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), round(fps, 2) if fps > 1 else 30.0,
                                             (w, h))
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            elif writer is not None:
                writer.release()
                writer = None
                rec_done.set()
        if t_prev is not None:
            fps = 0.9 * fps + 0.1 / max(t_cap - t_prev, 1e-6) if fps else 1 / max(t_cap - t_prev, 1e-6)
        t_prev = t_cap
        seq += 1
        with lock:
            shared[:] = [seq, t_cap, x, y, ok, inf_ms, fps, fist, scale]
        if seq == 1:
            ready.set()                              # camera open and the first frame processed
    if writer is not None:
        writer.release()
        rec_done.set()
    if cap is not None:
        cap.release()
    det.close()


class Tracker:
    """Start/stop the tracker process; latest() returns (seq, t_capture, (x, y), ok, fist)."""

    def __init__(self, source="camera", camera_index=0, landmark=config.TRACKING["landmark"],
                 fist_threshold=config.TRACKING["fist_ratio"], preview=False, blank_fps=30.0, preview_on=True):
        check_model()
        ctx = mp.get_context("spawn")
        self.lock = ctx.Lock()
        self.shared = ctx.Array("d", N_FIELDS, lock=False)
        self.stop_ev = ctx.Event()
        self.ready = ctx.Event()
        self.failed = ctx.Event()
        self._err = ctx.RawArray("c", 512)
        self.has_preview = bool(preview)
        extra = (None, None, None, None, None)
        if self.has_preview:
            self._preview = ctx.RawArray("B", PREVIEW_W * PREVIEW_H * 3)
            self._lms = ctx.RawArray("d", 2 * N_LMS)
            self._rec_path = ctx.RawArray("c", 1024)
            self._rec_on, self._rec_done = ctx.Event(), ctx.Event()
            extra = (self._preview, self._lms, self._rec_path, self._rec_on, self._rec_done)
        self._preview_on = None
        if self.has_preview:
            self._preview_on = ctx.Event()
            if preview_on:
                self._preview_on.set()
        self.proc = ctx.Process(target=_tracker_main, daemon=True,
                                args=(self.shared, self.lock, self.stop_ev, source, camera_index,
                                      landmark, str(MODEL), self.ready, self.failed, self._err,
                                      float(fist_threshold), *extra, float(blank_fps)),      # blank_fps: tests only
                                kwargs={"preview_on": self._preview_on})

    def start(self, timeout=30):
        """Returns once the camera is open and the first frame was processed; otherwise raises
        with the tracker's reason (Willa 2026-11-12)."""
        self.proc.start()
        t_end = time.time() + timeout
        while time.time() < t_end:
            if self.failed.is_set() or not self.proc.is_alive():
                self.proc.join(2)
                raise RuntimeError(f"tracker failed to start: {self.error() or 'process exited'}")
            if self.ready.wait(0.05):
                return self
        self.stop()
        raise RuntimeError(f"tracker gave no first frame within {timeout} s")

    def alive(self):
        """False once the tracker process has died or reported a failure."""
        return self.proc.is_alive() and not self.failed.is_set()

    def error(self):
        return bytes(self._err[:]).split(b"\0", 1)[0].decode(errors="replace")

    def latest(self):
        with self.lock:
            seq, t, x, y, ok, inf_ms, fps, fist, scale = list(self.shared)
        return int(seq), t, (x, y), bool(ok), bool(fist)

    def hand_scale(self):
        """The latest frame's hand scale (image-width units; NaN without a hand)."""
        with self.lock:
            return float(self.shared[8])

    def preview(self):
        """(rgb [PREVIEW_H, PREVIEW_W, 3] uint8, landmarks [21, 2] in 0-1 image units or None);
        None when this tracker has no preview or it is switched off (during every block)."""
        if not self.preview_active():
            return None
        import numpy as np
        with self.lock:
            img = np.frombuffer(self._preview, dtype=np.uint8).reshape(PREVIEW_H, PREVIEW_W, 3).copy()
            pts = np.array(self._lms[:], dtype=float).reshape(N_LMS, 2)
        return img, (None if np.isnan(pts).any() else pts)

    def preview_active(self):
        return self.has_preview and self._preview_on.is_set()

    def preview_enable(self):
        if self.has_preview:
            self._preview_on.set()

    def preview_disable(self):
        if self.has_preview:
            self._preview_on.clear()

    def record_start(self, path):
        if not self.has_preview:
            raise RuntimeError("recording needs a preview tracker (setup steps only)")
        b = str(path).encode()[:1023]
        self._rec_path[:len(b) + 1] = b + b"\0"
        self._rec_done.clear()
        self._rec_on.set()

    def record_stop(self, timeout=10):
        self._rec_on.clear()
        if not self._rec_done.wait(timeout):
            raise RuntimeError("the tracker did not finish writing the clip")

    def stats(self):
        with self.lock:
            seq, t, x, y, ok, inf_ms, fps, fist, scale = list(self.shared)
        return {"frames": int(seq), "inference_ms": inf_ms, "fps": fps, "fist": bool(fist)}

    def stop(self):
        self.stop_ev.set()
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.terminate()
