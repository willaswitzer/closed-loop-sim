import numpy as np

from analysis import outcomes


def doc_arrays(cursor, trials, tracked=None, clutched=None, r=1.0):
    T = len(cursor)
    return ({"meta": {"task_params": {"target_radius_cm": r, "timeout_s": 10.0}}, "trials": trials},
            {"cursor": np.asarray(cursor, float), "tracked": np.ones(T, bool) if tracked is None else tracked,
             "clutched": np.zeros(T, bool) if clutched is None else clutched})


def test_straight_line_efficiency_and_fitts():
    cur = [(0, 0)] * 10 + [(x, 0) for x in np.linspace(0.5, 7.5, 15)] + [(7.5, 0)] * 30
    tr = [{"index": 0, "target_id": 0, "target_xy": [8.0, 0.0], "onset_tick": 10, "end_tick": 48,
           "acquire_tick": 24, "success": True, "entry_ticks": [24]}]
    row = outcomes.trial_outcomes(*doc_arrays(cur, tr))[0]
    assert abs(row["acq_time_s"] - 0.28) < 1e-12
    assert abs(row["path_eff"] - 7.0 / 7.5) < 1e-9          # straight 8 - 1 = 7, path 7.5
    assert abs(row["fitts_id"] - np.log2(1 + 8 / 2)) < 1e-12
    assert abs(row["trial_time_s"] - 39 * 0.02) < 1e-12


def test_failure_censored_and_bps():
    cur = [(0, 0)] * 600
    trs = [{"index": 0, "target_id": 0, "target_xy": [8.0, 0.0], "onset_tick": 10, "end_tick": 509,
            "acquire_tick": -1, "success": False, "entry_ticks": []}]
    rows = outcomes.trial_outcomes(*doc_arrays(cur, trs))
    assert rows[0]["acq_time_s"] == 10.0 and np.isnan(rows[0]["path_eff"])
    s = outcomes.block_summary(rows)
    assert s["success_rate"] == 0 and s["bps"] == 0 and abs(s["mean_log_t"] - np.log(10)) < 1e-12


def test_tracking_exclusion_and_clutch_counts():
    T = 200
    tracked = np.ones(T, bool)
    tracked[20:40] = False                       # 20 of 101 trial ticks lost: > 10%
    cl = np.zeros(T, bool)
    cl[10:15] = True                             # engaged at onset (tick 10): counts
    cl[50:60] = True
    cl[70:72] = True
    trs = [{"index": 0, "target_id": 0, "target_xy": [8.0, 0.0], "onset_tick": 10, "end_tick": 110,
            "acquire_tick": 80, "success": True, "entry_ticks": [80]}]
    row = outcomes.trial_outcomes(*doc_arrays([(0, 0)] * T, trs, tracked, cl))[0]
    assert row["excluded"]
    assert row["n_clutches"] == 3 and abs(row["clutch_time_s"] - 17 * 0.02) < 1e-12
