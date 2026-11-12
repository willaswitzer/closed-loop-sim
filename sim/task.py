"""Center-out task (J-9, J-10), advanced once per 20 ms tick.

Phases:
  CENTER  the center target is shown; the cursor must enter it and hold `center_hold_s`.
          This is also the return trial (logged, not analyzed). If it is not completed
          within `timeout_s`, the cursor is reset to the center (logged) and the hold restarts.
  REACH   an outer target is shown (balanced pseudo-random order in blocks of 8); the cursor
          must hold inside it for `target_hold_s`. Leaving restarts the hold clock. Not
          completed within `timeout_s` of target onset: failure, and the cursor is reset to
          the center at once (untimed; Willa 2026-11-12, all conditions and sessions). The
          center hold then starts the next trial.
Acquisition time = target onset -> the entry that begins the successful hold. Path length
and the other outcomes are computed from the per-tick cursor trace (analysis/outcomes.py).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trial:
    index: int
    target_id: int
    target_xy: tuple
    onset_tick: int
    onset_cursor: tuple
    entry_ticks: list = field(default_factory=list)
    success: bool = False
    end_tick: int = -1
    acquire_tick: int = -1          # tick of the entry that began the successful hold


class CenterOut:
    def __init__(self, targets, params, n_trials, seed, dt=0.02):
        self.targets = np.asarray(targets, float)
        self.p = params
        self.dt = dt
        self.n_trials = n_trials
        rng = np.random.default_rng(seed)
        n = len(self.targets)
        order = []
        while len(order) < n_trials:
            order.extend(rng.permutation(n).tolist())
        self.order = order[:n_trials]
        self.phase = "CENTER"
        self.tick = 0
        self.phase_start = 0
        self.hold_start = None
        self.trials = []
        self.events = []            # (tick, name, info)
        self.current = None
        self.done = False
        self.prev_cursor = None
        self._event("center_on", {"return_index": len(self.trials)})

    # ------------------------------------------------------------- helpers
    def _event(self, name, info=None):
        self.events.append((self.tick, name, info or {}))

    def _inside(self, cursor, xy, radius):
        return float(np.hypot(cursor[0] - xy[0], cursor[1] - xy[1])) <= radius

    def _ticks(self, seconds):
        return int(round(seconds / self.dt))

    def shown_target(self):
        if self.phase == "CENTER":
            return (0.0, 0.0), self.p["center_radius_cm"]
        return tuple(self.current.target_xy), self.p["target_radius_cm"]

    # ------------------------------------------------------------- tick
    def update(self, cursor):
        """Advance one tick with the cursor position after this tick's update.
        Returns 'reset' if the caller must move the cursor to the center, else None."""
        if self.done:
            return None
        cursor = (float(cursor[0]), float(cursor[1]))
        action = None
        if self.phase == "CENTER":
            action = self._update_center(cursor)
        else:
            action = self._update_reach(cursor)
        self.prev_cursor = cursor
        self.tick += 1
        return action

    def _update_center(self, cursor):
        inside = self._inside(cursor, (0.0, 0.0), self.p["center_radius_cm"])
        if inside and self.hold_start is None:
            self.hold_start = self.tick
        elif not inside:
            self.hold_start = None
        if self.hold_start is not None and self.tick - self.hold_start + 1 >= self._ticks(self.p["center_hold_s"]):
            self._start_reach(cursor)
            return None
        if self.tick - self.phase_start + 1 >= self._ticks(self.p["timeout_s"]):
            self._event("center_timeout_reset")
            self.phase_start = self.tick + 1
            self.hold_start = None
            return "reset"
        return None

    def _start_reach(self, cursor):
        i = len(self.trials)
        tid = self.order[i]
        self.current = Trial(i, tid, tuple(self.targets[tid]), self.tick + 1, cursor)
        self.phase = "REACH"
        self.phase_start = self.tick + 1
        self.hold_start = None
        self._event("target_on", {"trial": i, "target_id": tid})

    def _update_reach(self, cursor):
        tr = self.current
        if self.tick < tr.onset_tick:
            return
        inside = self._inside(cursor, tr.target_xy, self.p["target_radius_cm"])
        if inside and self.hold_start is None:
            self.hold_start = self.tick
            tr.entry_ticks.append(self.tick)
            self._event("enter", {"trial": tr.index})
        elif not inside and self.hold_start is not None:
            self.hold_start = None
            self._event("exit", {"trial": tr.index})
        if self.hold_start is not None and self.tick - self.hold_start + 1 >= self._ticks(self.p["target_hold_s"]):
            tr.success, tr.acquire_tick, tr.end_tick = True, self.hold_start, self.tick
            self._finish_reach("success")
            return
        if self.tick - tr.onset_tick + 1 >= self._ticks(self.p["timeout_s"]):
            tr.success, tr.end_tick = False, self.tick
            self._finish_reach("timeout")
            self._event("reach_timeout_reset", {"trial": tr.index})
            return "reset"
        return None

    def _finish_reach(self, how):
        tr = self.current
        self.trials.append(tr)
        self._event(how, {"trial": tr.index})
        self.current = None
        self.phase = "CENTER"
        self.phase_start = self.tick + 1
        self.hold_start = None
        if len(self.trials) >= self.n_trials:
            self.done = True
            self._event("block_done")
        else:
            self._event("center_on", {"return_index": len(self.trials)})
