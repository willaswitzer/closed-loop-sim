"""Hand sources: what drives the encoding model each tick.

Every source returns, per tick, the hand position (workspace cm), the hand velocity (cm/s),
whether the hand is tracked, the camera age (s) and whether the clutch is engaged (J-20: while
clutched, my intended velocity is treated as zero, so I can re-centre my hand like lifting a
mouse; the decoder keeps running on rest activity). Velocity is always the per-tick difference of the position
estimate divided by the tick length, so integrating it reproduces the position exactly
(the perfect-decoder known-answer test relies on this).

  RecordedTrace   monkey M's recorded cursor velocity, open loop (dry-run driver i)
  SimulatedUser   a noisy feedback controller with a visual delay that steers whatever
                  cursor it is shown, decoded or not (dry-run driver ii)
  CameraHand      MediaPipe landmarks from the tracker process (sim/tracking.py)
"""
import math

import numpy as np

from . import config


class RecordedTrace:
    def __init__(self, velocity, dt=config.BIN, start=(0.0, 0.0)):
        self.v = np.asarray(velocity, dtype=np.float64)
        self.dt = dt
        self.pos = np.array(start, dtype=np.float64)

    def __len__(self):
        return len(self.v)

    def sample(self, tick, view):
        v = self.v[tick % len(self.v)]
        self.pos = self.pos + v * self.dt
        return self.pos.copy(), v.copy(), True, 0.0, False


class SimulatedUser:
    """Feedback controller: sees the cursor and target `delay_s` late, aims its hand velocity
    at gain * (target - seen cursor), capped at v_max, with first-order hand dynamics and
    signal-dependent motor noise. The hand is confined to +-hand_range_cm per axis (an arm's
    reach): at the limit the velocity on that axis is zero. Clutch policy (J-20): when the hand
    comes within clutch_margin_cm of the limit, it clutches and moves back toward the middle
    of its range at recentre_speed, then releases within release_cm of the middle.
    Parameters are fixed here, never fit to my data."""

    def __init__(self, seed, delay_s=0.12, gain=4.0, v_max=20.0, tau_s=0.08,
                 noise_const=0.5, noise_prop=0.15, hand_range_cm=20.0, clutch=True,
                 clutch_margin_cm=3.0, release_cm=4.0, recentre_speed=15.0, dt=config.BIN):
        self.rng = np.random.default_rng(seed)
        self.delay = int(round(delay_s / dt))
        self.gain, self.v_max, self.dt = gain, v_max, dt
        self.alpha = dt / (tau_s + dt)
        self.noise_const, self.noise_prop = noise_const, noise_prop
        self.range = hand_range_cm
        self.clutch, self.margin, self.release, self.recentre = clutch, clutch_margin_cm, release_cm, recentre_speed
        self.clutched = False
        self.v = np.zeros(2)
        self.pos = np.zeros(2)

    def sample(self, tick, view):
        if self.clutch and not self.clutched and np.max(np.abs(self.pos)) > self.range - self.margin:
            self.clutched = True
        if self.clutched:
            d = -self.pos
            n = np.hypot(*d)
            if n < self.release:
                self.clutched = False
            else:
                v = d / n * self.recentre
                self.pos = self.pos + v * self.dt
                self.v = np.zeros(2)
                return self.pos.copy(), v, True, 0.0, True
        cur = view.cursor_seen(self.delay)
        tgt, _ = view.target_seen(self.delay)
        err = np.asarray(tgt) - np.asarray(cur)
        v_star = self.gain * err
        sp = np.hypot(*v_star)
        if sp > self.v_max:
            v_star *= self.v_max / sp
        self.v = self.v + self.alpha * (v_star - self.v)
        sd = self.noise_const + self.noise_prop * np.hypot(*self.v)
        v = self.v + sd * self.rng.standard_normal(2)
        new = np.clip(self.pos + v * self.dt, -self.range, self.range)
        v = (new - self.pos) / self.dt                 # velocity is what the hand actually did
        self.v = np.where(np.abs(new) >= self.range, 0.0, self.v)
        self.pos = new
        return self.pos.copy(), v, True, 0.0, False


class OneEuro:
    """One-euro filter (Casiez et al. 2012) on a 2D position, variable sample interval."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-6)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.hypot(*self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class CameraHand:
    """Hand source from the tracker process. Each tick: take the latest filtered frame
    position and extrapolate linearly to the tick time from the last two frames (at most one
    frame interval, so no extra delay). Velocity (Willa 2026-11-12, decision log): the filtered
    position difference between the two latest frames over their own capture timestamps, held
    between frames, so ~32 ms frames at 20 ms ticks give no tick-to-tick saw-tooth. It is 0
    until two frames have arrived after the start or a loss (no velocity across the gap).
    No landmark for > loss_timeout_s: tracking is lost and the velocity is 0 (the encoding
    model then emits baseline activity); the position holds."""

    def __init__(self, tracker, params=config.TRACKING, dt=config.BIN, clock=None):
        import time
        self.tracker, self.p, self.dt = tracker, params, dt
        self.clock = clock or time.perf_counter
        self.filter = OneEuro(params["one_euro_min_cutoff"], params["one_euro_beta"])
        self.frames = []          # (t_capture, filtered xy cm)
        self.last_seq = -1
        self.pos = None
        self.origin = None
        self.v_frame = np.zeros(2)  # velocity from the two latest frames, held between frames
        self._n_since_loss = 0      # frames received since the start or the last loss
        self.last_scale = float("nan")  # hand scale of the latest frame (Willa 2026-11-12; NaN without a hand)
        self.setup = None           # set by runner.setup_camera: origin and the reference check
        self.reference = None       # the setup reference (sim/reference.py), for the pre-block screens
        self.pre_block = None       # set by runner.pre_block; Block.run logs it and clears it

    def set_origin(self, xy_norm):
        self.origin = np.asarray(xy_norm, dtype=np.float64)

    def _to_cm(self, xy_norm):
        g = self.p["gain_cm_per_unit"]
        x = (self.origin[0] - xy_norm[0]) * g        # mirror: the image is a mirror view
        y = (self.origin[1] - xy_norm[1]) * g        # image y points down
        return np.array([x, y])

    def sample(self, tick, view):
        now = self.clock()
        seq, t_cap, xy, ok, fist = self.tracker.latest()
        self.last_scale = float("nan")
        scale_of = getattr(self.tracker, "hand_scale", None)
        if ok and scale_of is not None:
            self.last_scale = scale_of()
        if ok and seq != self.last_seq and self.origin is not None:
            self.last_seq = seq
            self.frames.append((t_cap, self.filter(t_cap, self._to_cm(xy))))
            self.frames = self.frames[-2:]
            self._n_since_loss += 1
            if self._n_since_loss >= 2:
                (f0, q0), (f1, q1) = self.frames
                if f1 > f0:
                    self.v_frame = (q1 - q0) / (f1 - f0)
            else:
                self.v_frame = np.zeros(2)
        age = now - self.frames[-1][0] if self.frames else math.inf
        tracked = age <= self.p["loss_timeout_s"]
        if not self.frames:
            est = np.zeros(2)
        elif len(self.frames) == 1 or not tracked:
            est = self.frames[-1][1]
        else:
            (t0, p0), (t1, p1) = self.frames
            h = min(now - t1, t1 - t0)
            est = p1 + (p1 - p0) * (h / max(t1 - t0, 1e-6))
        if self.pos is None or (tracked and not getattr(self, "_was_tracked", True)):
            self.pos = est.copy()          # first sample, or regained after a loss: no jump in v
        self._was_tracked = tracked
        if tracked:
            v = self.v_frame.copy()
            self.pos = est.copy()
        else:
            v = np.zeros(2)
            self._n_since_loss = 0
            self.v_frame = np.zeros(2)
        return self.pos.copy(), v, bool(tracked), float(age), bool(fist and tracked)
