"""Light tests of the check scripts' logic (no camera, tracker or long runs)."""
import importlib.util

import numpy as np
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


def _fake_samples(a, b):
    it = iter([a, b])
    return lambda: next(it)


def test_quiet_rule_2026_11_12(monkeypatch):
    """Pre-registered rule: no foreign process > 20% CPU over the window, no foreign python or
    docker process, idle >= 70% excluding the own tree; load averages recorded, not deciding."""
    from sim import quiet
    nosleep = lambda s: None
    monkeypatch.setattr(quiet.os, "getloadavg", lambda: (3.0, 2.5, 2.0))      # high load: ignored
    base = {2: (1, 0.0, "/bin/zsh")}
    r = quiet.check(10, _fake_samples(base, {2: (1, 0.5, "/bin/zsh")}), nosleep, ncpu=8, root=50)
    assert r["quiet"] is True and r["loadavg_recorded"] == [3.0, 2.5, 2.0] and r["idle_excl_own"] > 0.99
    r = quiet.check(10, _fake_samples({**base, 3: (1, 0.0, "/usr/bin/Xcode")},
                                      {**base, 3: (1, 3.0, "/usr/bin/Xcode")}), nosleep, ncpu=8, root=50)
    assert r["quiet"] is False and r["heavy"][0]["pid"] == 3 and r["heavy"][0]["pcpu_window"] == 30.0
    for exe in ("/Library/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python",
                "/usr/local/bin/com.docker.backend"):
        r = quiet.check(10, _fake_samples({**base, 4: (1, 0.0, exe)}, {**base, 4: (1, 0.01, exe)}), nosleep,
                        ncpu=8, root=50)
        assert r["quiet"] is False and r["python_or_docker"][0]["pid"] == 4 and not r["heavy"]   # idle but named
    many_a = {10 + i: (1, 0.0, f"/usr/bin/svc{i}") for i in range(10)}
    many_b = {10 + i: (1, 1.5, f"/usr/bin/svc{i}") for i in range(10)}       # 15% each: none heavy
    r = quiet.check(10, _fake_samples(many_a, many_b), nosleep, ncpu=2, root=50)
    assert not r["heavy"] and abs(r["idle_excl_own"] - 0.25) < 1e-9 and r["quiet"] is False
    own_a = {50: (1, 0.0, "/x/Python"), 51: (50, 0.0, "/x/Python"), 52: (51, 0.0, "/x/Python")}
    own_b = {50: (1, 10.0, "/x/Python"), 51: (50, 10.0, "/x/Python"), 52: (51, 10.0, "/x/Python")}
    r = quiet.check(10, _fake_samples(own_a, own_b), nosleep, ncpu=2, root=50)
    assert r["quiet"] is True and {50, 51, 52} <= set(r["excluded_own_pids"]) and r["idle_excl_own"] == 1.0


def test_quiet_check_excludes_own_process_tree():
    """The gate's own tree is excluded: a child and a grandchild of the running process, both
    python and both burning CPU (so they would fail the check if foreign), are neither flagged
    nor counted against idle; a foreign root does not exclude them."""
    import subprocess
    import sys
    from sim import quiet
    burn = "import time\nt = time.time()\nwhile time.time() - t < 30: pass  # quiet-test burn"
    code = ("import subprocess, sys, time\n"
            f"g = subprocess.Popen([sys.executable, '-c', {burn!r}])\n"
            "print(g.pid, flush=True)\n"
            "t = time.time()\nwhile time.time() - t < 30: pass  # quiet-test burn")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    grandchild = None
    try:
        grandchild = int(child.stdout.readline())
        r = quiet.check(window_s=2.0)
        flagged = {h["pid"] for h in r["heavy"] + r["python_or_docker"]}
        assert child.pid in r["excluded_own_pids"] and grandchild in r["excluded_own_pids"]
        assert child.pid not in flagged and grandchild not in flagged
        rows = quiet._table()
        assert child.pid in quiet.own_tree(rows) and grandchild in quiet.own_tree(rows)
        assert grandchild not in quiet.own_tree(rows, root=999_999_999)   # foreign root: not excluded
        foreign = quiet.check(window_s=2.0, root=999_999_999)             # seen from outside, they fail it
        assert {child.pid, grandchild} <= {h["pid"] for h in foreign["python_or_docker"]}
    finally:
        for pid in (grandchild, child.pid):
            if pid is None:
                continue
            cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
            if "quiet-test burn" in cmd:                # standing rule: kill a PID only after checking its command
                subprocess.run(["kill", str(pid)])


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


def test_latency_gate_stall_table():
    """The instrumented gate lists each stall with both ticks' components and GC events."""
    lg = load("latency_gate")
    n = 10
    A = {"tick": np.arange(n), "late_s": np.zeros(n), "compute_ms": np.full(n, 0.2), "render_ms": np.full(n, 0.1),
         "t_since_start_s": np.arange(n) * 0.02, "gc_ms": np.zeros(n), "gc_n": np.zeros(n, int),
         "gc_gen": np.full(n, -1)}
    for k in ("t_hand_ms", "t_enc_ms", "t_decoder_ms", "t_task_ms", "t_overhead_ms"):
        A[k] = np.full(n, 0.03)
    A["compute_ms"][4], A["t_hand_ms"][4], A["gc_ms"][4], A["gc_n"][4], A["gc_gen"][4] = 55.0, 54.0, 53.0, 1, 2
    A["late_s"][5] = 0.035                                       # the next tick starts late
    rows = lg.stall_table(A)
    assert [r["this"]["tick"] for r in rows] == [4, 5]
    assert rows[0]["this"]["t_hand_ms"] == 54.0 and rows[0]["this"]["gc_gen"] == 2
    assert rows[1]["previous"]["tick"] == 4 and rows[1]["this"]["late_ms"] == 35.0


def test_quiet_windowserver_exempt_from_heavy_but_counted_for_idle(monkeypatch):
    """Pre-registered 2026-11-12: WindowServer above 20% does not fail the check by itself, but
    its CPU counts toward the 70% idle requirement; any other process above 20% still fails."""
    from sim import quiet
    nosleep = lambda s: None
    ws = "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer"
    a = {154: (1, 0.0, ws)}
    r = quiet.check(10, _fake_samples(a, {154: (1, 3.0, ws)}), nosleep, ncpu=8, root=50)    # 30%
    assert r["quiet"] is True and r["heavy"] == [] and abs(r["idle_excl_own"] - (1 - 3.0 / 80)) < 1e-9
    r = quiet.check(10, _fake_samples(a, {154: (1, 30.0, ws)}), nosleep, ncpu=4, root=50)   # 300% on 4 CPUs
    assert r["quiet"] is False and r["heavy"] == [] and r["idle_excl_own"] < 0.70            # fails on idle only
    other = "/Applications/Other.app/Contents/MacOS/Other"
    r = quiet.check(10, _fake_samples({2: (1, 0.0, other)}, {2: (1, 3.0, other)}), nosleep, ncpu=8, root=50)
    assert r["quiet"] is False and r["heavy"][0]["pid"] == 2
