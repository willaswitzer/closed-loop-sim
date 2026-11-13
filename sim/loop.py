"""The closed loop: one 20 ms tick = hand sample -> synthetic spikes -> smoothing -> decoder
-> cursor -> task. A Block runs one task block in one mode and records every tick.

Modes:
  hand     cursor = my hand (practice and calibration/observation blocks)
  decoder  cursor += decoded velocity * dt   (closed-loop blocks)
  oracle   cursor += my hand velocity * dt   (perfect-decoder known-answer test)

The gated latency (LATENCY_GATE_MS) is the compute time of one tick: from reading the hand
sample to the end of the task update (encode, spike draw, smoothing, decode, cursor, task).
Rendering and the camera pipeline are timed and logged separately.
"""
import gc
import time

import numpy as np

from . import config, rate_ceiling
from .decoders import OnlineSmoother
from .encoding import Simulator
from .task import CenterOut

PHASE_CODE = {"CENTER": 0, "REACH": 1}


class View:
    """What a (simulated) user sees: the cursor and target as of `delay` ticks ago."""

    def __init__(self):
        self.cursor_hist = []
        self.target_hist = []

    def push(self, cursor, target):
        self.cursor_hist.append(tuple(cursor))
        self.target_hist.append(target)

    def cursor_seen(self, delay):
        if not self.cursor_hist:
            return (0.0, 0.0)
        return self.cursor_hist[max(0, len(self.cursor_hist) - 1 - delay)]

    def target_seen(self, delay):
        if not self.target_hist:
            return ((0.0, 0.0), 0.0)
        return self.target_hist[max(0, len(self.target_hist) - 1 - delay)]


STALL_MS = config.LATENCY_GATE_MS
PARTS = ("t_hand_ms", "t_enc_ms", "t_decoder_ms", "t_task_ms", "render_ms", "t_overhead_ms")


def stall_table(A, limit=STALL_MS):
    """Every tick that started > limit late, or whose compute or render took > limit, with its own
    and the previous tick's component times and GC events (a late start is caused by what ran
    before it). Recording only: no criterion uses this."""
    late = 1e3 * A["late_s"]
    idx = np.flatnonzero((late > limit) | (A["compute_ms"] > limit) | (A["render_ms"] > limit))

    def row(i):
        return {"tick": int(A["tick"][i]), "t_since_start_s": round(float(A["t_since_start_s"][i]), 3),
                "late_ms": round(float(late[i]), 2), "compute_ms": round(float(A["compute_ms"][i]), 2),
                **{k: round(float(A[k][i]), 2) for k in PARTS},
                "gc_ms": round(float(A["gc_ms"][i]), 2), "gc_n": int(A["gc_n"][i]), "gc_gen": int(A["gc_gen"][i])}
    return [{"this": row(i), "previous": row(i - 1) if i > 0 else None} for i in idx]


class FastClock:
    """Dry-run: no waiting."""
    realtime = False

    def start(self):
        pass

    def wait_next(self, tick):
        return 0.0


class RealClock:
    """Real time: ticks at multiples of dt from start; sleeps, then spins the last ms.
    Returns how late the tick started (s)."""
    realtime = True

    def __init__(self, dt=config.BIN):
        self.dt = dt

    def start(self):
        self.t0 = time.perf_counter()

    def wait_next(self, tick):
        deadline = self.t0 + tick * self.dt
        while True:
            now = time.perf_counter()
            left = deadline - now
            if left <= 0:
                return -left
            if left > 0.002:
                time.sleep(left - 0.0015)


class Block:
    def __init__(self, mode, encoding_model, enc_seed, hand_source, targets, task_params,
                 n_trials, task_seed, decoder=None, clock=None, renderer=None, max_ticks=None,
                 meta=None, start_cursor=(0.0, 0.0), task_rule=None):
        if mode not in ("hand", "decoder", "oracle"):
            raise ValueError(mode)
        if mode == "decoder" and decoder is None:
            raise ValueError("decoder mode needs a decoder")
        self.mode = mode
        # closed-loop encoder guard (Willa 2026-11-12, decision log f77e6b3): velocity clip + rate ceiling
        self.enc = Simulator(encoding_model, enc_seed, guard=True, ceiling=rate_ceiling.ceiling_for(encoding_model))
        self.n_ch = len(encoding_model.b)
        self.smoother = OnlineSmoother(self.n_ch)
        self.decoder = decoder
        if decoder is not None:
            decoder.reset()
        self.hand = hand_source
        # Willa 2026-11-12: calibration (hand) blocks use the center-hold rule, decoder/oracle blocks the delay
        # task_rule overrides it (tests only; every session, check and pilot uses the default)
        self.task = CenterOut(targets, task_params, n_trials, task_seed,
                              rule=task_rule or ("center_hold" if mode == "hand" else "delay"))
        self.clock = clock or FastClock()
        self.renderer = renderer
        self.half = task_params["workspace_half_cm"]
        self.max_ticks = max_ticks or int(n_trials * 2 * (task_params["timeout_s"] + 1) / config.BIN) + 10
        self.view = View()
        self.cursor = np.array(start_cursor, dtype=np.float64)
        self.hand_origin = None
        self.prev_pos = None
        self.meta = dict(meta or {})
        self.meta.update({"mode": mode, "enc_seed": int(enc_seed), "task_seed": int(task_seed),
                          "task_params": dict(task_params), "targets": np.asarray(targets).tolist(),
                          "n_trials": int(n_trials), "encoding_fingerprint": encoding_model.fingerprint(),
                          "decoder": None if decoder is None else decoder.kind,
                          "decoder_fingerprint": None if decoder is None else decoder.fingerprint()})
        self.rows = {k: [] for k in ("tick", "late_s", "hand_pos", "hand_vel", "tracked", "cam_age_s",
                                     "clutched", "intended_pos", "counts", "rate", "smoothed", "decoded", "cursor", "phase",
                                     "target", "reset", "compute_ms", "render_ms",
                                     # per-tick timing (Willa 2026-11-12; recording only, no criterion):
                                     "t_hand_ms", "t_enc_ms", "t_decoder_ms", "t_task_ms", "t_overhead_ms",
                                     "gc_ms", "gc_n", "gc_gen", "t_since_start_s",
                                     # hand scale per tick (Willa 2026-11-12; camera hand only, else NaN)
                                     "hand_scale",
                                     # encoder guard per tick: input velocity clipped; channels at the ceiling
                                     "enc_vel_clipped", "enc_ceiling_hits")}

    def run(self):
        gc_acc = {"ms": 0.0, "n": 0, "gen": -1, "t": None}

        def _gc_cb(phase, info):                        # Python GC events, attributed to the tick they end in
            if phase == "start":
                gc_acc["t"] = time.perf_counter()
            elif gc_acc["t"] is not None:
                gc_acc["ms"] += 1e3 * (time.perf_counter() - gc_acc["t"])
                gc_acc["n"] += 1
                gc_acc["gen"] = max(gc_acc["gen"], int(info.get("generation", -1)))
                gc_acc["t"] = None
        gc.callbacks.append(_gc_cb)
        try:
            return self._run(gc_acc)
        finally:
            gc.callbacks.remove(_gc_cb)

    def _run(self, gc_acc):
        self.clock.start()
        tick = 0
        t_start = time.perf_counter()
        self.view.push(self.cursor, self.task.shown_target())
        tracker = getattr(self.hand, "tracker", None)
        if tracker is not None and not hasattr(tracker, "alive"):
            tracker = None
        # Willa 2026-11-12: the setup preview never runs during a block
        active = getattr(tracker, "preview_active", None)
        if active is not None and active():
            raise RuntimeError("the camera preview is still on at block start (runner.reference_screen switches it off)")
        # Willa 2026-11-12: every block logs the setup origin and hand scale, and its own pre-block check,
        # so the reference can be rebuilt from session logs
        self.meta["setup"] = getattr(self.hand, "setup", None)
        self.meta["pre_block"] = getattr(self.hand, "pre_block", None)
        if hasattr(self.hand, "pre_block"):
            self.hand.pre_block = None
        while not self.task.done and tick < self.max_ticks:
            late = self.clock.wait_next(tick)
            if tracker is not None and not tracker.alive():
                # Willa 2026-11-12: stop at once; an abort, never a decoder failure (the trial in
                # progress is not scored: only completed trials are logged)
                self.meta["aborted"] = f"tracker process died: {tracker.error() or 'exited'}"
                self.meta["abort_cause"] = "tracker"
                break
            t0 = time.perf_counter()
            pos, vel, tracked, age, clutched = self.hand.sample(tick, self.view)
            t_hand = time.perf_counter()
            pos = np.asarray(pos, dtype=np.float64)
            if self.hand_origin is None:
                self.hand_origin = pos - self.cursor
            if clutched and self.prev_pos is not None:      # J-20: the hand moves, the cursor does not
                self.hand_origin = self.hand_origin + (pos - self.prev_pos)
            self.prev_pos = pos
            v_enc = np.asarray(vel, dtype=np.float64) if (tracked and not clutched) else np.zeros(2)
            # intended position: the hand relative to its block-start origin, shifted by every
            # clutch so it holds while clutched (in hand mode it equals the cursor)
            p_int = pos - self.hand_origin
            t_e0 = time.perf_counter()
            counts = self.enc.step(v_enc, p_int)
            xs = self.smoother.step(counts)
            t_e1 = time.perf_counter()
            decoded = np.zeros(2, dtype=np.float32)
            if self.decoder is not None:
                decoded = self.decoder.step(xs)
            t_d1 = time.perf_counter()
            if self.mode == "hand":
                self.cursor = pos - self.hand_origin
            elif self.mode == "oracle":
                self.cursor = self.cursor + v_enc * config.BIN
            else:
                self.cursor = self.cursor + decoded.astype(np.float64) * config.BIN
            if self.mode != "oracle":
                self.cursor = np.clip(self.cursor, -self.half, self.half)
            phase = self.task.phase
            target = self.task.shown_target()
            action = self.task.update(self.cursor)
            reset = action == "reset"
            if reset:
                self.cursor = np.zeros(2)
                # Willa 2026-11-12: every mode re-anchors at every recentre, so the position term
                # sees the hand's displacement since the trial started (as in the monkey task)
                self.hand_origin = pos.copy()
            compute_ms = 1e3 * (time.perf_counter() - t0)
            t1 = time.perf_counter()
            t_task_ms = 1e3 * (t1 - t_d1)
            if self.renderer is not None:
                if self.renderer.draw(self.cursor, self.task.shown_target(), self.task) == "quit":
                    self.meta["aborted"] = "quit key (Esc, window closed or SIGTERM)"
                    self.meta["abort_cause"] = "quit"
                    break
            render_ms = 1e3 * (time.perf_counter() - t1)
            self.view.push(self.cursor, self.task.shown_target())
            r = self.rows
            r["tick"].append(tick); r["late_s"].append(late)
            r["hand_pos"].append(pos); r["hand_vel"].append(vel); r["tracked"].append(tracked)
            r["cam_age_s"].append(age); r["clutched"].append(clutched); r["intended_pos"].append(p_int); r["counts"].append(counts); r["rate"].append(self.enc.last_rate)
            r["enc_vel_clipped"].append(self.enc.last_vel_clipped); r["enc_ceiling_hits"].append(self.enc.last_hits)
            r["hand_scale"].append(getattr(self.hand, "last_scale", float("nan")))
            r["smoothed"].append(xs); r["decoded"].append(decoded); r["cursor"].append(self.cursor.copy())
            r["phase"].append(PHASE_CODE[phase]); r["target"].append((*target[0], target[1]))
            r["reset"].append(reset); r["compute_ms"].append(compute_ms); r["render_ms"].append(render_ms)
            t_hand_ms, t_enc_ms, t_dec_ms = 1e3 * (t_hand - t0), 1e3 * (t_e1 - t_e0), 1e3 * (t_d1 - t_e1)
            r["t_hand_ms"].append(t_hand_ms); r["t_enc_ms"].append(t_enc_ms); r["t_decoder_ms"].append(t_dec_ms)
            r["t_task_ms"].append(t_task_ms)
            # overhead: compute not in the four parts (origin/clutch bookkeeping) + the post-render bookkeeping
            post_ms = 1e3 * (time.perf_counter() - t1) - render_ms
            r["t_overhead_ms"].append(compute_ms - t_hand_ms - t_enc_ms - t_dec_ms - t_task_ms + post_ms)
            r["gc_ms"].append(gc_acc["ms"]); r["gc_n"].append(gc_acc["n"]); r["gc_gen"].append(gc_acc["gen"])
            gc_acc.update(ms=0.0, n=0, gen=-1)
            r["t_since_start_s"].append(t0 - t_start)
            tick += 1
        self.meta["completed"] = bool(self.task.done)
        self.meta["n_ticks"] = tick
        self.meta["encoder_guard"] = self.guard_counts()
        return self

    def guard_counts(self):
        e = self.enc
        return {"vel_clipped_ticks": int(e.vel_clipped_ticks), "ceiling_hit_ticks": int(e.ceiling_hit_ticks),
                "ceiling_hit_channel_ticks": int(e.ceiling_hit_channel_ticks), "ceiling": e.ceiling is not None}

    def arrays(self):
        dtypes = {"counts": np.uint8, "rate": np.float32, "smoothed": np.float32, "tracked": bool, "clutched": bool,
                  "reset": bool, "phase": np.int8, "enc_vel_clipped": bool, "enc_ceiling_hits": np.int16, "tick": np.int32, "gc_n": np.int16, "gc_gen": np.int8}
        out = {}
        for k, v in self.rows.items():
            a = np.asarray(v)
            if k in dtypes:
                if k == "counts" and len(a) and a.max() > 255:
                    a = a.astype(np.uint16)
                else:
                    a = a.astype(dtypes[k])
            elif a.dtype == np.float64 and k not in ("hand_pos", "hand_vel", "cursor", "late_s", "intended_pos"):
                a = a.astype(np.float32)
            out[k] = a
        return out

    def trials(self):
        return [dict(t.__dict__) for t in self.task.trials]

    def events(self):
        return [{"tick": t, "event": e, **info} for t, e, info in self.task.events]
