"""analysis/figures.py (post-freeze, reporting only; decision log f893aa8): reads only final.py's
analysis.json, copies every interval from it, draws nothing unblinded from a blinded analysis, and
never writes under results/ from a non-results analysis. Synthetic sessions only."""
import json

import pytest

from analysis import figures, final
from sim import dryrun, schedule
from tests import synthetic_sessions as ss

OFF = {"Wiener": 0.55, "Kalman": 0.45, "GRU": 0.70}
MODES = {"H11a": "estimation", "H11b": "estimation"}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("figs")
    s, sc = ss.make(root / "syn", seed=3, trial_sd=0.2, slope={"fixed": 0.4, "adaptive": 0.0}, offline=OFF,
                    closed={"Wiener": 0.0, "Kalman": -0.3, "GRU": 0.3})
    final.run(s, sc, root / "analysis", unblind_now=True, n_boot=200, modes=MODES)
    r = figures.run(root / "analysis", root / "figures", s, sc)
    a = json.loads((root / "analysis" / "analysis.json").read_text())
    f = json.loads((root / "figures" / "figures.json").read_text())
    return root, r, a, f


def test_outputs_exist_and_open_with_the_statement(synthetic):
    root, r, _, f = synthetic
    for name in ("fig_h11a.png", "fig_h11b.png", "fig_usability.png", "figures.md", "figures.json"):
        assert (root / "figures" / name).stat().st_size > 0
    md = (root / "figures" / "figures.md").read_text()
    assert figures.SIMULATED in md.split("\n## ")[0] and f["statement"] == figures.SIMULATED
    assert f["source_sha256"] == r["source_sha256"]


def test_h11a_intervals_are_copied(synthetic):
    _, _, a, f = synthetic
    h, u = f["h11a"], a["unblinded"]["H11a"]
    rows = {r["name"]: r for r in h["slopes"]}
    for key, name in (("fixed", "fixed"), ("adaptive", "adaptive"), ("diff", "fixed - adaptive")):
        assert rows[name]["boot95"] == u[f"ci95_{key}"]
        assert rows[name]["t95"] == u["t_interval"][key]["ci95"] and rows[name]["t_df"] == 5
    assert rows["adaptive"]["boot90"] == u["ci90_adaptive"]
    assert h["means"]["fixed"] == u["cell_means_fixed"] and h["means"]["adaptive"] == u["cell_means_adaptive"]
    assert h["lines"]["fixed"]["slope"] == u["slope_fixed"]


def test_h11b_values_are_copied_in_log_t_units(synthetic):
    _, _, a, f = synthetic
    h, u = f["h11b"], a["unblinded"]["H11b"]
    for d in ("Wiener", "Kalman", "GRU"):
        assert h["decoders"][d]["mean_log_t"] == -u["closed_score"][d]
        assert h["decoders"][d]["offline_r2"] == u["offline_r2"][d]
        for s, v in h["decoders"][d]["per_session"].items():
            assert v["mean_log_t"] == -u["session_scores"][s]["closed"][d]
            assert v["mean_log_t"] == pytest.approx(a["unblinded"]["per_session"][s][d]["mean_log_t"])
    for p, q in zip(h["pairs"], u["pairs"]):
        assert p["pair"] == " - ".join(q["pair"])
        assert p["offline_boot95"] == q["ci_offline"] and p["offline_t95"] == q["t_offline"]["ci95"]
        assert p["log_t_diff"] == -q["closed_diff"]
        assert p["log_t_boot95"] == [-q["ci_closed"][1], -q["ci_closed"][0]]
        assert p["log_t_t95"] == [-q["t_closed"]["ci95"][1], -q["t_closed"]["ci95"][0]] and p["t_df"] == 2
    assert "conditional on the C sessions" in h["scope"]


def test_usability_from_the_blinded_stage(synthetic):
    _, _, a, f = synthetic
    rows = {r["session"]: r for r in f["usability"]}
    assert [r["session"] for r in f["usability"]] == ["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)]
    for s, blocks in a["blinded"].items():
        kept = [b for b in blocks.values() if not b["replaced"]]
        assert rows[s]["block_attempts"] == len(blocks) and rows[s]["analyzed_blocks"] == len(kept)
        assert rows[s]["excluded"] == sum(b["n_excluded"] for b in kept)


def test_blinded_analysis_gives_no_outcome_figure(tmp_path):
    s, sc = ss.make(tmp_path / "syn", seed=4)
    final.run(s, sc, tmp_path / "analysis", unblind_now=False)
    r = figures.run(tmp_path / "analysis", tmp_path / "figures", s, sc)
    assert r["files"] == ["fig_usability.png", "figures.md", "figures.json"]
    assert not (tmp_path / "figures" / "fig_h11a.png").exists() and not (tmp_path / "figures" / "fig_h11b.png").exists()
    f = json.loads((tmp_path / "figures" / "figures.json").read_text())
    assert f["h11a"] is None and f["h11b"] is None
    assert "Blinded analysis" in (tmp_path / "figures" / "figures.md").read_text()


def test_results_dir_refused_for_a_non_results_analysis(synthetic):
    root, *_ = synthetic
    target = figures.RESULTS_DIR / "figures-test-should-not-exist"
    with pytest.raises(SystemExit, match="scratch"):
        figures.run(root / "analysis", target)
    assert not target.exists()


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    """One full dry run (simulated user, synthetic drift, all 11 sessions), analysed blinded and unblinded
    (the frozen modes), with figures for each. Output in tmp only."""
    root = tmp_path_factory.mktemp("dry")
    path, recs = dryrun.run(root / "dr", seed=7)
    sd, sc = path / "sessions", path / "schedule"
    final.run(sd, sc, root / "blind", unblind_now=False)
    res = final.run(sd, sc, root / "unblind", unblind_now=True, n_boot=200, modes=final.load_modes())
    rb = figures.run(root / "blind", root / "fig_blind", sd, sc)
    ru = figures.run(root / "unblind", root / "fig_unblind", sd, sc)
    return root, sd, sc, recs, res, rb, ru


def _guard_totals(sd, s, pick):
    rec = json.loads((sd / s / "session.json").read_text())
    bl = [b for b in rec["blocks"] if pick(b)]
    return sum(b["n_ticks"] for b in bl), sum(b["encoder_guard"]["vel_clipped_ticks"] for b in bl)


def test_end_to_end_on_a_full_dry_run(dry):
    root, sd, sc, recs, res, rb, ru = dry
    assert [r["session"] for r in recs] == ["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)]
    assert res["integrity"]["sealed_key_matches"] is True     # (dirty-tree notes depend on where tests run)
    assert ru["files"] == ["fig_h11a.png", "fig_h11b.png", "fig_usability.png", "fig_guard_by_condition.png",
                           "figures.md", "figures.json"]
    f = json.loads((root / "fig_unblind" / "figures.json").read_text())
    assert len(f["h11a"]["sessions"]) == 7 and f["h11a"]["s8"] is not None
    assert f["h11b"]["sessions"] == ["C1", "C2", "C3"] and len(f["h11b"]["pairs"]) == 3
    assert len(f["usability"]) == 11


def test_blinded_guard_is_per_session_only(dry):
    root, sd, sc, *_ , rb, _ru = dry
    assert rb["files"] == ["fig_usability.png", "figures.md", "figures.json"]
    assert not (root / "fig_blind" / "fig_guard_by_condition.png").exists()
    f = json.loads((root / "fig_blind" / "figures.json").read_text())
    assert f["guard_by_code_post_hoc"] is None and f["h11a"] is None and f["h11b"] is None
    assert [g["session"] for g in f["guard_by_session"]] == ["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)]
    for g in f["guard_by_session"]:
        assert set(g) == {"session", "closed_loop", "hand"} and g["closed_loop"]["guard_logged"]
        n, v = _guard_totals(sd, g["session"], lambda b: "code" in b)
        assert (g["closed_loop"]["n_ticks"], g["closed_loop"]["vel_clipped_ticks"]) == (n, v)
        n, v = _guard_totals(sd, g["session"], lambda b: b["label"] in figures.HAND_BLOCKS)
        assert (g["hand"]["n_ticks"], g["hand"]["vel_clipped_ticks"]) == (n, v)
    # no block code appears anywhere in the blinded figure outputs
    text = (root / "fig_blind" / "figures.json").read_text() + (root / "fig_blind" / "figures.md").read_text()
    codes = {c for e in schedule.load(sc)["sessions"] for c in e["blocks"]}
    assert not [c for c in codes if f'"{c}"' in text or f"| {c} |" in text or f"_{c}" in text]
    for cond in ("Wiener", "Kalman", "GRU", "fixed", "adaptive"):
        assert cond not in (root / "fig_blind" / "figures.md").read_text().split("## (c)")[1]


def test_unblinded_guard_by_code_is_post_hoc_and_matches_the_key(dry):
    root, sd, sc, *_ = dry
    f = json.loads((root / "fig_unblind" / "figures.json").read_text())
    g = f["guard_by_code_post_hoc"]
    assert g["label"].startswith("POST HOC")
    sched = schedule.load(sc)
    assert len(g["rows"]) == sum(len(set(e["blocks"])) for e in sched["sessions"])
    for r in g["rows"]:
        assert r["condition"] == schedule.condition_of(r["session"], r["code"], sc)
    for s in ("C1", "S2"):
        n, v = _guard_totals(sd, s, lambda b: "code" in b)
        rows = [r for r in g["rows"] if r["session"] == s]
        assert sum(r["n_ticks"] for r in rows) == n and sum(r["vel_clipped_ticks"] for r in rows) == v
    assert set(g["by_condition"]) == {"Wiener", "Kalman", "GRU", "fixed", "adaptive"}
    assert "POST HOC" in (root / "fig_unblind" / "figures.md").read_text()


def test_guard_refuses_a_different_sessions_directory(dry, tmp_path):
    root, sd, sc, *_ = dry
    s2, sc2 = ss.make(tmp_path / "other", seed=5)
    with pytest.raises(SystemExit, match="not the directory this analysis read"):
        figures.run(root / "blind", tmp_path / "f", s2, sc2)


def test_aborted_attempts_are_listed_separately_never_pooled(dry, tmp_path):
    """Decision log 9dfea99 (implemented 2026-12-07): aborted attempts appear in the post hoc guard
    breakdown, labelled "aborted", outside by_condition; the blinded outputs do not show them."""
    import shutil
    root, sd, sc, *_ = dry
    sd2 = tmp_path / "sessions"
    shutil.copytree(sd, sd2)
    src = sorted((sd2 / "S2").glob("0[3-9]_block_*.json"))[0]
    att = sd2 / "_aborted" / "S2-a0"
    att.mkdir(parents=True)
    m = json.loads(src.read_text())
    m["meta"].update(completed=False, n_ticks=1000,
                     encoder_guard={"vel_clipped_ticks": 250, "ceiling_hit_ticks": 10, "ceiling_hit_channel_ticks": 12})
    (att / src.name).write_text(json.dumps(m))
    (att / "decoder-identity-sealed.json").write_text("not json: must never be read")
    ru = figures.run(root / "unblind", tmp_path / "fu", sd2, sc)
    g = json.loads((tmp_path / "fu" / "figures.json").read_text())["guard_by_code_post_hoc"]
    base = json.loads((root / "fig_unblind" / "figures.json").read_text())["guard_by_code_post_hoc"]
    assert g["by_condition"] == base["by_condition"] and g["rows"] == base["rows"]
    [r] = g["aborted_rows"]
    assert (r["attempt"], r["session"], r["status"], r["code"]) == ("S2-a0", "S2", "aborted", m["meta"]["code"])
    assert r["condition"] == schedule.condition_of("S2", r["code"], sc)
    assert (r["n_ticks"], r["vel_clipped_ticks"], r["all_blocks_completed"]) == (1000, 250, False)
    assert "| S2-a0 | aborted |" in (tmp_path / "fu" / "figures.md").read_text()
    assert "fig_guard_by_condition.png" in ru["files"]
    figures.run(root / "blind", tmp_path / "fb", sd2, sc)
    assert "S2-a0" not in (tmp_path / "fb" / "figures.json").read_text()
