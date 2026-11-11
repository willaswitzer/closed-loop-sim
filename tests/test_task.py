import numpy as np

from sim.task import CenterOut

P = {"target_radius_cm": 1.0, "center_radius_cm": 1.0, "center_hold_s": 0.3, "target_hold_s": 0.5,
     "timeout_s": 10.0, "workspace_half_cm": 14.0}
TG = np.array([[8.0, 0.0], [0.0, 8.0], [-8.0, 0.0], [0.0, -8.0]])


def drive(task, path):
    resets = []
    for c in path:
        if task.update(c) == "reset":
            resets.append(task.tick - 1)
        if task.done:
            break
    return resets


def test_known_acquisition_time():
    t = CenterOut(TG, P, 1, seed=0)
    tgt = TG[t.order[0]]
    path = [(0, 0)] * 15 + [(0, 0)] * 25 + [tuple(tgt)] * 30   # hold 15 ticks, then 25 ticks off, then jump in
    drive(t, path)
    tr = t.trials[0]
    assert tr.onset_tick == 15
    assert tr.success and tr.acquire_tick == 40 and (tr.acquire_tick - tr.onset_tick) * 0.02 == 0.5
    assert tr.end_tick == 40 + 25 - 1


def test_leaving_restarts_hold():
    t = CenterOut(TG, P, 1, seed=0)
    tgt = tuple(TG[t.order[0]])
    path = [(0, 0)] * 15 + [tgt] * 20 + [(0, 0)] * 5 + [tgt] * 30
    drive(t, path)
    tr = t.trials[0]
    assert tr.entry_ticks == [15, 40] and tr.acquire_tick == 40


def test_timeout_failure():
    t = CenterOut(TG, P, 1, seed=0)
    drive(t, [(0, 0)] * 15 + [(3, 3)] * 600)
    tr = t.trials[0]
    assert not tr.success and tr.end_tick - tr.onset_tick + 1 == 500


def test_center_timeout_resets():
    t = CenterOut(TG, P, 1, seed=0)
    resets = drive(t, [(5, 5)] * 600)
    assert resets == [499]


def test_balanced_order():
    t = CenterOut(TG, P, 12, seed=3)
    assert sorted(t.order[:4]) == [0, 1, 2, 3] and sorted(t.order[4:8]) == [0, 1, 2, 3]
