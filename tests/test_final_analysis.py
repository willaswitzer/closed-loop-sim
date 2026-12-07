"""analysis/final.py on SYNTHETIC sessions with known effects (tests/synthetic_sessions.py).
No real session exists when these run; the script is frozen with the spec after they pass."""
import hashlib
import json

import numpy as np
import pytest

from analysis import final, rules
from sim import guards, logio
from tests import synthetic_sessions as ss

NB = 300
OFF = {"Wiener": 0.55, "Kalman": 0.45, "GRU": 0.70}


CONF = {"H11a": "confirmatory", "H11b": "confirmatory"}


def run(tmp_path, unblind=True, modes=CONF, **kw):
    s, sc = ss.make(tmp_path / "syn", **kw)
    return final.run(s, sc, tmp_path / "out", unblind_now=unblind, n_boot=NB, modes=modes), tmp_path / "out"


def test_known_effects_supported(tmp_path):
    res, out = run(tmp_path, seed=1, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": 0.0},
                   offline=OFF, closed={"Wiener": 0.0, "Kalman": -0.4, "GRU": 0.4})
    u = res["unblinded"]
    assert u["H11a"]["verdict"] == "supported"
    assert abs(u["H11a"]["slope_fixed"] - 0.5) < 0.05 and abs(u["H11a"]["slope_adaptive"]) < 0.03
    assert abs(u["H11a"]["fold_change_day0_to_late"]["fixed"] - np.exp(0.5 * np.log10(509))) < 0.5
    assert u["H11b"]["verdict"] == "supported"
    assert u["H11b"]["rank_offline"]["GRU"] == 0 and u["H11b"]["rank_closed"]["GRU"] == 2
    assert set(u["H11a_sensitivity_descriptive"]) == {2, 8}
    assert res["integrity"]["problems"] == [] and res["inventory"]["missing"] == []


def test_null_effects_not_supported(tmp_path):
    # closed-loop order matches the offline order (GRU > Wiener > Kalman on both)
    res, _ = run(tmp_path, seed=2, trial_sd=0.15, offline=OFF, closed={"Wiener": 0.0, "Kalman": 0.4, "GRU": -0.4})
    assert res["unblinded"]["H11a"]["verdict"] == "not supported"
    assert res["unblinded"]["H11b"]["verdict"] == "not supported"
    assert res["unblinded"]["H11b"]["spearman"] == 1.0


def test_rerun_replaces_first_attempt_and_both_are_reported(tmp_path):
    res, _ = run(tmp_path, seed=3, rerun=("S3", 1))
    b = res["blinded"]["S3"]
    replaced = [k for k, v in b.items() if v["replaced"]]
    assert len(replaced) == 1 and b[replaced[0]]["n_excluded"] == 12      # half of 24 trials
    assert sum(1 for v in b.values() if v["rerun_of"]) == 1
    assert res["integrity"]["problems"] == []                              # rerun at the end is expected
    ps = res["unblinded"]["per_session"]["S3"]
    assert ps["fixed"]["n"] == 48 and ps["adaptive"]["n"] == 48 and ps["fixed"]["n_excluded"] == 0


def test_secondary_outcomes_per_condition(tmp_path):
    res, out = run(tmp_path, seed=4, clutch_p={"adaptive": 0.01})
    sec = res["unblinded"]["secondary"]["H11a_sessions_1_7"]
    assert sec["fixed"]["clutch_time_s"] == 0 and sec["adaptive"]["clutch_time_s"] > 0
    assert sec["adaptive"]["n_sessions"] == 7
    for c in ("fixed", "adaptive"):
        assert 0 <= sec[c]["success_rate"] <= 1 and 0 < sec[c]["path_eff"] <= 1 and sec[c]["bps"] > 0
    md = (out / "report.md").read_text()
    assert "| S1–S7 | adaptive |" in md and "clutch s / trial" in md


def test_unblinding_refused_until_all_sessions_complete(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=5, skip=("S5",), abort=("S6",))
    with pytest.raises(SystemExit, match="missing \\['S5'\\], aborted \\['S6'\\]"):
        final.run(s, sc, tmp_path / "out", unblind_now=True, n_boot=NB, modes=CONF)
    (s / "S2-aborted-try").mkdir()
    res = final.run(s, sc, tmp_path / "out", unblind_now=False)
    assert res["inventory"]["missing"] == ["S5"] and res["inventory"]["aborted"] == ["S6"]
    assert res["inventory"]["unknown"] == ["S2-aborted-try"] and "S6" not in res["blinded"]
    assert "unblinded" not in res


def test_blinded_output_names_no_condition(tmp_path):
    res, out = run(tmp_path, unblind=False, seed=6)
    text = (out / "analysis.json").read_text() + (out / "report.md").read_text()
    for word in ("fixed", "adaptive", "Wiener", "Kalman", "GRU"):
        assert word not in text, word


def test_integrity_flags_changed_fixed_decoder_and_dirty_run(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=7, tamper_fixed="S4")
    rec = json.loads((s / "C2" / "session.json").read_text())
    rec["git_dirty"] = [" M sim/loop.py"]
    (s / "C2" / "session.json").write_text(json.dumps(rec))
    res = final.run(s, sc, tmp_path / "out", unblind_now=False)
    probs = " | ".join(res["integrity"]["problems"])
    assert "S4: fixed decoder" in probs and "C2: run from a dirty tree" in probs


def test_block_order_checked_against_schedule(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=8)
    blocks = sorted((s / "S2").glob("*_block_*.json"))
    doc = json.loads(blocks[0].read_text())
    doc["meta"]["code"] = "ZZ"
    blocks[0].write_text(json.dumps(doc))
    res = final.run(s, sc, tmp_path / "out", unblind_now=False)
    assert any(p.startswith("S2: block codes") for p in res["integrity"]["problems"])


def test_sealed_key_mismatch_refuses_unblinding(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=9)
    k = sc / "key-sealed.json"
    k.write_bytes(k.read_bytes().replace(b"fixed", b"fixxd", 1))
    with pytest.raises(SystemExit, match="sealed key"):
        final.run(s, sc, tmp_path / "out", unblind_now=True, n_boot=NB, modes=CONF)


def test_pilot_directory_refused(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=10)
    pilot = tmp_path / "pilot"
    s.rename(pilot)
    with pytest.raises(PermissionError, match="pilot guard"):
        final.run(pilot, sc, tmp_path / "out", unblind_now=False)


def test_report_opens_with_simulated_statement(tmp_path):
    _, out = run(tmp_path, seed=11)
    md = (out / "report.md").read_text().splitlines()
    assert md[0] == "# Experiment J: results"
    assert "neural activity in this experiment is simulated" in md[2] and "only participant" in md[2]


def test_deterministic(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=12)
    a = final.run(s, sc, tmp_path / "o1", unblind_now=True, n_boot=NB, modes=CONF)
    b = final.run(s, sc, tmp_path / "o2", unblind_now=True, n_boot=NB, modes=CONF)
    strip = lambda r: json.dumps({k: v for k, v in final.report._jsonable(r).items() if k != "provenance"}, sort_keys=True)
    assert strip(a) == strip(b)
    assert hashlib.sha256((tmp_path / "o1" / "report.md").read_bytes()).hexdigest() == \
        hashlib.sha256((tmp_path / "o2" / "report.md").read_bytes()).hexdigest()


def test_results_dir_needs_clean_tree(tmp_path, monkeypatch):
    s, sc = ss.make(tmp_path / "syn", seed=13)
    monkeypatch.setattr(logio, "git_state", lambda: ("abc", [" M analysis/final.py"]))
    # 2026-12-07 (Willa; test maintenance, no analysis change): results/ is committed since f85f489, so
    # the test checks that a refused run leaves it untouched (it used to assert results/ did not exist).
    before = {p: p.read_bytes() for p in final.RESULTS_DIR.rglob("*") if p.is_file()} \
        if final.RESULTS_DIR.exists() else None
    with pytest.raises(SystemExit, match="clean tree"):
        final.run(s, sc, final.RESULTS_DIR, unblind_now=False)
    after = {p: p.read_bytes() for p in final.RESULTS_DIR.rglob("*") if p.is_file()} \
        if final.RESULTS_DIR.exists() else None
    assert after == before


def test_frozen_defaults():
    assert rules.RUN_LEN == 4 and rules.N_BOOT == 10_000 and rules.SENSITIVITY_RUN_LENS == (2, 8)
    assert abs(rules.DELTA - np.log(1.15) / np.log10(509)) < 1e-12
    assert final.SESSIONS_DIR.name == "sessions" and final.RESULTS_DIR.name == "results"
    guards.check_not_pilot(final.SESSIONS_DIR)


def test_every_attempt_listed_with_reason_and_aborted_logs_never_read(tmp_path):
    res, out = run(tmp_path, seed=14, aborted={"S3": ["automatic: SessionAborted: quit key", "fatigue"], "C1": ["power cut"]})
    att = res["inventory"]["attempts"]
    assert [(r["attempt"], r["status"], r["reason"]) for r in att["S3"]] == [
        (0, "aborted", "automatic: SessionAborted: quit key"), (1, "aborted", "fatigue"), (2, "complete", None)]
    assert att["C1"][0]["reason"] == "power cut" and att["C1"][1]["status"] == "complete"
    assert res["inventory"]["unknown"] == [] and res["integrity"]["problems"] == []
    assert "unblinded" in res                    # the analyzed attempts are the completed ones
    md = (out / "report.md").read_text()
    assert "S3: attempt 0 aborted (automatic: SessionAborted: quit key); attempt 1 aborted (fatigue); attempt 2 complete" in md


def test_attempt_mismatch_flagged(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=15, aborted={"S2": ["crash"]})
    rec = json.loads((s / "S2" / "session.json").read_text())
    rec["attempt"] = 0
    (s / "S2" / "session.json").write_text(json.dumps(rec))
    res = final.run(s, sc, tmp_path / "out", unblind_now=False)
    assert any("S2: completed attempt 0 but 1 aborted" in p for p in res["integrity"]["problems"])


def test_end_to_end_improving_adaptive_is_stable(tmp_path):
    res, out = run(tmp_path, seed=16, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": -0.3})
    a = res["unblinded"]["H11a"]
    assert a["adaptive_stable"] and a["verdict"] == "supported"
    md = (out / "report.md").read_text()
    assert "non-inferiority" in md and "Practice confound" in md and "interaction" in md


def test_estimation_mode_reports_estimates_without_verdicts(tmp_path):
    est = {"H11a": "estimation", "H11b": "estimation"}
    res, out = run(tmp_path, seed=17, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": 0.0}, modes=est,
                   offline=OFF, closed={"Wiener": 0.0, "Kalman": -0.4, "GRU": 0.4})
    a, b = res["unblinded"]["H11a"], res["unblinded"]["H11b"]
    assert a["verdict"] is None and a["mode"] == "estimation" and b["verdict"] is None
    assert abs(a["slope_diff"] - 0.5) < 0.05 and a["ci95_diff"][0] > 0          # the estimate and its CI remain
    assert all("ci_closed" in q for q in b["pairs"])
    md = (out / "report.md").read_text()
    assert md.count("**Estimation only**") == 2 and "**Verdict" not in md
    conf, _ = run(tmp_path / "c", seed=17, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": 0.0},
                  offline=OFF, closed={"Wiener": 0.0, "Kalman": -0.4, "GRU": 0.4})
    assert conf["unblinded"]["H11a"]["slope_diff"] == a["slope_diff"]         # same estimates in both modes
    assert conf["unblinded"]["H11a"]["verdict"] == "supported"


def test_mixed_modes(tmp_path):
    res, out = run(tmp_path, seed=18, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": 0.0},
                   modes={"H11a": "estimation", "H11b": "confirmatory"},
                   offline=OFF, closed={"Wiener": 0.0, "Kalman": -0.4, "GRU": 0.4})
    assert res["unblinded"]["H11a"]["verdict"] is None and res["unblinded"]["H11b"]["verdict"] == "supported"
    assert res["unblinded"]["modes"] == {"H11a": "estimation", "H11b": "confirmatory"}


def test_unblinding_needs_the_power_decisions(tmp_path, monkeypatch):
    s, sc = ss.make(tmp_path / "syn", seed=19)
    monkeypatch.setattr(final, "POWER_DECISIONS", tmp_path / "none.json")
    with pytest.raises(SystemExit, match="power decisions"):
        final.run(s, sc, tmp_path / "out", unblind_now=True, n_boot=NB)
    pending = tmp_path / "pd.json"
    pending.write_text(json.dumps({"H11a": {"mode": None}, "H11b": {"mode": "estimation"}}))
    with pytest.raises(SystemExit, match="incomplete"):
        final.load_modes(pending)
    pending.write_text(json.dumps({"H11a": {"mode": "confirmatory"}, "H11b": {"mode": "estimation"}}))
    assert final.load_modes(pending) == {"H11a": "confirmatory", "H11b": "estimation"}


def test_synthetic_schedule_is_endpoint_design(tmp_path):
    from sim import schedule
    s, sc = ss.make(tmp_path / "syn", seed=20)
    days = [e["day"] for e in schedule.load(sc)["sessions"] if e["kind"] == "h11a"]
    assert days[0] == 0 and days[-1] == 0 and sorted(days[1:7]) == [0, 0, 0] + [final.config.H11A_LATE_DAY] * 3


def _set_late(npz, n):
    d = dict(np.load(npz))
    d["late_s"] = np.zeros(len(d["cursor"]))
    d["late_s"][20:20 + n] = 0.030
    np.savez_compressed(npz, **d)


def test_timing_flag_and_sensitivity(tmp_path):
    """Pre-registered (Willa 2026-11-12): missed ticks per block; > 5 flags the block; the
    analysis adds a sensitivity line without flagged blocks; the primary includes them."""
    kw = dict(seed=1, trial_sd=0.15, slope={"fixed": 0.5, "adaptive": 0.0}, offline=OFF,
              closed={"Wiener": 0.0, "Kalman": -0.4, "GRU": 0.4})
    s, sc = ss.make(tmp_path / "a", **kw)
    base = final.run(s, sc, tmp_path / "out_a", unblind_now=True, n_boot=NB, modes=CONF)
    assert base["unblinded"]["timing_sensitivity"]["flagged_blocks"] == []
    s2, sc2 = ss.make(tmp_path / "b", **kw)
    blocks = sorted((s2 / "S3").glob("*_block_*.npz"))
    _set_late(blocks[0], 6)                                   # flagged
    _set_late(blocks[1], 5)                                   # exactly 5: not flagged
    res = final.run(s2, sc2, tmp_path / "out_b", unblind_now=True, n_boot=NB, modes=CONF)
    u = res["unblinded"]
    assert u["timing"]["S3"][blocks[0].stem] == {"missed_ticks": 6, "timing_flagged": True}
    assert u["timing"]["S3"][blocks[1].stem] == {"missed_ticks": 5, "timing_flagged": False}
    t = u["timing_sensitivity"]
    assert t["flagged_blocks"] == [f"S3/{blocks[0].stem}"] and "slope_fixed" in t["H11a"]
    for k in ("slope_fixed", "slope_adaptive"):                                          # primary includes it
        assert u["H11a"][k] == base["unblinded"]["H11a"][k]
    # only the slope of the flagged block's condition (read from the sealed key) moves
    from sim import schedule as _sch
    code = json.loads((s2 / "S3" / f"{blocks[0].stem}.json").read_text())["meta"].get("code") or blocks[0].stem.split("_")[-1]
    moved = _sch.condition_of("S3", code, sc2)
    other = {"fixed": "adaptive", "adaptive": "fixed"}[moved]
    assert t["H11a"][f"slope_{moved}"] != u["H11a"][f"slope_{moved}"]
    assert t["H11a"][f"slope_{other}"] == u["H11a"][f"slope_{other}"]
    b = res["blinded"]["S3"][blocks[0].stem]
    assert b["missed_ticks"] == 6 and b["timing_flagged"] is True
    md = (tmp_path / "out_b" / "final_analysis.md").read_text() if (tmp_path / "out_b" / "final_analysis.md").exists() \
        else "\n".join(p.read_text() for p in (tmp_path / "out_b").glob("*.md"))
    assert f"S3/{blocks[0].stem}" in md and "Timing sensitivity" in md


def test_results_dir_refused_for_non_repo_sessions(tmp_path, monkeypatch):
    """Willa 2026-11-12: dry-run or synthetic sessions can be analysed only into a scratch output;
    results/ is written only from the repo's own sessions/ and schedule/."""
    s, sc = ss.make(tmp_path / "syn", seed=21)
    monkeypatch.setattr(logio, "git_state", lambda: ("abc", []))           # clean tree
    for sess, sch in ((s, sc), (s, final.SCHEDULE_DIR), (final.SESSIONS_DIR, sc)):
        with pytest.raises(SystemExit, match="results/ is written only from"):
            final.run(sess, sch, final.RESULTS_DIR, unblind_now=False)
    final.run(s, sc, tmp_path / "out", unblind_now=False)                  # a scratch output is fine


# ---------------------------------------------------------------- pre-freeze amendment b18d37b: t intervals
def test_t_helpers_known_answers():
    from scipy import stats
    r = final.t_mean_interval([1.0, 3.0])                 # mean 2, sd sqrt(2), se 1, df 1
    q = stats.t.ppf(0.975, 1)
    assert r["df"] == 1 and np.isclose(r["se"], 1.0) and np.allclose(r["ci95"], [2 - q, 2 + q])
    x = np.array([0, 0, 0, 0, 2.7, 2.7, 2.7])
    y = np.array([0.1, 0.3, 0.2, 0.25, 0.9, 1.1, 0.95])
    lr = stats.linregress(x, y)
    s = final.t_slope_interval(x, y)
    q5 = stats.t.ppf(0.975, 5)
    assert s["df"] == 5 and np.isclose(s["estimate"], lr.slope) and np.isclose(s["se"], lr.stderr)
    assert np.allclose(s["ci95"], [lr.slope - q5 * lr.stderr, lr.slope + q5 * lr.stderr])


def test_t_intervals_reported_beside_the_bootstrap(tmp_path):
    """H11a: t on the S1-S7 session-level slopes (df 5); H11b: t on the three per-session differences
    (df 2; C3 added 2026-11-12), bootstrap labelled conditional on C1-C3. Recomputed here from the
    session-level values."""
    from scipy import stats
    res, out = run(tmp_path, modes={"H11a": "estimation", "H11b": "estimation"}, seed=23)
    u = res["unblinded"]
    a, b, ps = u["H11a"], u["H11b"], u["per_session"]
    S = [f"S{i}" for i in range(1, 8)]
    x = np.log10(1 + np.array([ps[s]["day"] for s in S], float))
    yf = np.array([ps[s]["fixed"]["mean_log_t"] for s in S])
    ya = np.array([ps[s]["adaptive"]["mean_log_t"] for s in S])
    assert np.allclose(yf, a["cell_means_fixed"]) and np.allclose(ya, a["cell_means_adaptive"])
    for key, y, pt in (("fixed", yf, a["slope_fixed"]), ("adaptive", ya, a["slope_adaptive"]),
                       ("diff", yf - ya, a["slope_diff"])):
        lr = stats.linregress(x, y)
        t = a["t_interval"][key]
        assert t["df"] == 5 and np.isclose(t["estimate"], pt) and np.isclose(t["estimate"], lr.slope)
        assert np.isclose(t["se"], lr.stderr)
    assert "conditional on the C sessions (C1-C3)" in b["bootstrap_scope"]
    q2 = stats.t.ppf(0.975, 2)
    for q in b["pairs"]:
        d0, d1 = q["pair"]
        dc = [-ps[s][d0]["mean_log_t"] + ps[s][d1]["mean_log_t"] for s in ("C1", "C2", "C3")]
        tc = q["t_closed"]
        assert tc["df"] == 2 and np.isclose(tc["estimate"], q["closed_diff"]) and np.isclose(tc["estimate"], np.mean(dc))
        se = np.std(dc, ddof=1) / np.sqrt(3)
        assert np.allclose(tc["ci95"], [np.mean(dc) - q2 * se, np.mean(dc) + q2 * se])
        assert q["t_offline"]["df"] == 2 and np.isclose(q["t_offline"]["estimate"], q["offline_diff"])
    md = (out / "report.md").read_text()
    assert "conditional on the C sessions (C1-C3)" in md and "df = 3 sessions − 1 = 2" in md and "df = 7 sessions − 2 = 5" in md
    assert "t 95% CI" in md and "bootstrap 95% CI (conditional on C1–C3)" in md
