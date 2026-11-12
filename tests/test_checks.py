"""Light tests of the check scripts' logic (no camera, tracker or long runs)."""
import importlib.util

import pytest

from sim import config, decoders, protocol


def load(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "checks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_in_loop_kalman_is_velocity_state():
    """J-7 (Willa 11-11): H11a's decoder and H11b's Kalman are the velocity Kalman."""
    assert protocol.H11A_DECODER == "Kalman"
    assert decoders.HYPER["Kalman"]["state"] == "vel"
    sel = load("select_hyper")
    assert sel.GRIDS["Kalman"]["state"] == ["vel"]


def test_power_summary():
    pw = load("power")
    rows = [{"scale": 1.0, "per_block": 24, "verdict": v, "slope_fixed": 0.2, "slope_adaptive": 0.0,
             "ci90_adaptive": (-0.1, 0.1), "fixed_rises": True, "adaptive_stable": v == "supported",
             "interaction": True} for v in ("supported", "inconclusive", "inconclusive", "not supported")]
    s = pw.summarize(rows, ["scale", "per_block"])["scale=1.0|per_block=24"]
    assert s["n"] == 4 and s["P(supported)"] == 0.25 and s["P(inconclusive)"] == 0.5
    assert s["P(adaptive_stable)"] == 0.25 and abs(s["mean_ci90_adaptive_width"] - 0.2) < 1e-12


def test_quiet_check_shape(monkeypatch):
    from sim import quiet
    monkeypatch.setattr(quiet.os, "getloadavg", lambda: (3.0, 0, 0))
    r = quiet.check()
    assert r["quiet"] is False and r["load1"] == 3.0
    monkeypatch.setattr(quiet.os, "getloadavg", lambda: (0.2, 0, 0))
    fake = "  1 0 95.0 /usr/bin/python3 experiments/random_target.py\n  2 0 1.0 /bin/zsh\n"
    monkeypatch.setattr(quiet.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": fake})())
    r = quiet.check()
    assert r["quiet"] is False and r["heavy_python"][0]["pid"] == 1
    monkeypatch.setattr(quiet.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "  2 0 1.0 /bin/zsh\n"})())
    assert quiet.check()["quiet"] is True


def test_quiet_check_excludes_own_process_tree():
    """The check must not count the simulator's own processes: a child and a grandchild of the
    test process, both python with a training-pattern command line (so they would be flagged
    if foreign), are excluded; the same command line in a foreign process is flagged."""
    import subprocess
    import sys
    import time
    from sim import quiet
    code = ("import subprocess, sys, time\n"
            "g = subprocess.Popen([sys.executable, '-c', '# train\\nimport time\\ntime.sleep(30)'])\n"
            "print(g.pid, flush=True)\n"
            "time.sleep(30)  # train")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        grandchild = int(child.stdout.readline())
        time.sleep(0.3)
        r = quiet.check()
        flagged = {h["pid"] for h in r["heavy_python"]}
        assert child.pid in r["excluded_own_pids"] and grandchild in r["excluded_own_pids"]
        assert child.pid not in flagged and grandchild not in flagged
        rows = quiet._table()
        assert child.pid in quiet.own_tree(rows) and grandchild in quiet.own_tree(rows)
        assert grandchild not in quiet.own_tree(rows, root=999_999_999)   # foreign root: not excluded
    finally:
        cmd = subprocess.run(["ps", "-p", str(grandchild), "-o", "command="], capture_output=True, text=True).stdout
        if "# train" in cmd:                       # standing rule: kill a PID only after checking its command
            subprocess.run(["kill", str(grandchild)])
        child.kill()


def test_power_drift_scaling_does_not_compound():
    """Regression (2026-11-11): pool workers ran many replicates and scaled the drift from its
    current value, so a scale-0 job zeroed it for every later job in that worker."""
    pw = load("power")
    from sim import dryrun
    unit = dict(pw.DRIFT_UNIT)
    assert all(v > 0 for v in unit.values())
    pw.set_drift(0.0)
    assert all(v == 0 for v in dryrun.DRIFT.values())
    pw.set_drift(2.0)
    assert dryrun.DRIFT == {k: 2 * v for k, v in unit.items()}
    pw.set_drift(1.0)
    assert dryrun.DRIFT == unit


def test_late_day_array_check_refuses_before_e_reports(monkeypatch):
    la = load("late_day_arrays")
    monkeypatch.setattr(config, "E_REPORTED_COMMIT", None)       # the pre-report state (E reported 3276336)
    with pytest.raises(PermissionError, match="blind guard"):
        la.main()
