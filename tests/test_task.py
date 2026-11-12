import numpy as np

from sim.task import CenterOut

P = {"target_radius_cm": 1.0, "center_radius_cm": 1.0, "center_hold_s": 0.3, "target_hold_s": 0.5,
     "timeout_s": 10.0, "workspace_half_cm": 14.0, "intertrial_delay_s": 0.5}
D = 25                                                    # the 0.5 s delay in ticks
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
    path = [(0, 0)] * D + [(0, 0)] * 25 + [tuple(tgt)] * 30   # delay, then 25 ticks off, then jump in
    drive(t, path)
    tr = t.trials[0]
    assert tr.onset_tick == D
    assert tr.success and tr.acquire_tick == D + 25 and (tr.acquire_tick - tr.onset_tick) * 0.02 == 0.5
    assert tr.end_tick == D + 25 + 25 - 1


def test_leaving_restarts_hold():
    t = CenterOut(TG, P, 1, seed=0)
    tgt = tuple(TG[t.order[0]])
    path = [(0, 0)] * D + [tgt] * 20 + [(0, 0)] * 5 + [tgt] * 30
    drive(t, path)
    tr = t.trials[0]
    assert tr.entry_ticks == [D, D + 25] and tr.acquire_tick == D + 25


def test_timeout_failure():
    t = CenterOut(TG, P, 1, seed=0)
    drive(t, [(0, 0)] * D + [(3, 3)] * 600)
    tr = t.trials[0]
    assert not tr.success and tr.end_tick - tr.onset_tick + 1 == 500


def test_balanced_order():
    t = CenterOut(TG, P, 12, seed=3)
    assert sorted(t.order[:4]) == [0, 1, 2, 3] and sorted(t.order[4:8]) == [0, 1, 2, 3]


# ---- fixed inter-trial delay, no return trials (Willa 2026-11-12)

def test_delay_needs_no_center_hold_and_holds_cursor():
    """The cursor far from the center during the delay changes nothing: the trial starts after
    exactly 0.5 s, and every delay tick asks the loop to recenter."""
    t = CenterOut(TG, P, 1, seed=0)
    resets = drive(t, [(9, 9)] * (D + 3))
    assert t.current.onset_tick == D and resets == list(range(D))
    assert tuple(t.current.onset_cursor) == (0.0, 0.0)


def test_every_outward_trial_recenters_then_fixed_delay():
    t = CenterOut(TG, P, 3, seed=0)
    path = []
    for i in range(3):                                    # trial 0 succeeds, 1 times out, 2 succeeds
        path += [(0, 0)] * D + ([tuple(TG[t.order[i]])] * 30 if i != 1 else [(3, 3)] * 500)
    resets = drive(t, path)
    t0, t1, t2 = t.trials
    assert t0.success and not t1.success and t2.success and t.done
    for a, b in ((t0, t1), (t1, t2)):
        assert a.end_tick in resets                       # recentred on the tick the trial ends
        assert b.onset_tick - a.end_tick - 1 == D         # then exactly the 0.5 s delay
        assert all(k in resets for k in range(a.end_tick + 1, b.onset_tick))


def test_outward_trial_count_set_by_schedule_not_decoder():
    """A cursor that never reaches any target still completes exactly n outward trials, in
    n x (delay + timeout) ticks."""
    n = 6
    t = CenterOut(TG, P, n, seed=1)
    drive(t, [(13, -13)] * (n * (D + 500) + 50))
    assert t.done and len(t.trials) == n and not any(tr.success for tr in t.trials)
    assert t.trials[-1].end_tick == n * (D + 500) - 1
