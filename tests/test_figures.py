"""analysis/figures.py (post-freeze, reporting only; decision log f893aa8): reads only final.py's
analysis.json, copies every interval from it, draws nothing unblinded from a blinded analysis, and
never writes under results/ from a non-results analysis. Synthetic sessions only."""
import json

import pytest

from analysis import figures, final
from sim import dryrun
from tests import synthetic_sessions as ss

OFF = {"Wiener": 0.55, "Kalman": 0.45, "GRU": 0.70}
MODES = {"H11a": "estimation", "H11b": "estimation"}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("figs")
    s, sc = ss.make(root / "syn", seed=3, trial_sd=0.2, slope={"fixed": 0.4, "adaptive": 0.0}, offline=OFF,
                    closed={"Wiener": 0.0, "Kalman": -0.3, "GRU": 0.3})
    final.run(s, sc, root / "analysis", unblind_now=True, n_boot=200, modes=MODES)
    r = figures.run(root / "analysis", root / "figures")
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
    r = figures.run(tmp_path / "analysis", tmp_path / "figures")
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


def test_end_to_end_on_a_full_dry_run(tmp_path):
    """The whole chain on dry-run sessions (simulated user, synthetic drift, all 11 sessions):
    dry run -> final.py --unblind (the frozen modes) -> figures. Output in tmp only."""
    path, recs = dryrun.run(tmp_path / "dr", seed=7)
    assert [r["session"] for r in recs] == ["C1", "C2", "C3"] + [f"S{i}" for i in range(1, 9)]
    res = final.run(path / "sessions", path / "schedule", tmp_path / "analysis", unblind_now=True, n_boot=200,
                    modes=final.load_modes())
    assert res["integrity"]["sealed_key_matches"] is True
    r = figures.run(tmp_path / "analysis", tmp_path / "figures")
    assert r["files"] == ["fig_h11a.png", "fig_h11b.png", "fig_usability.png", "figures.md", "figures.json"]
    f = json.loads((tmp_path / "figures" / "figures.json").read_text())
    assert len(f["h11a"]["sessions"]) == 7 and f["h11a"]["s8"] is not None
    assert f["h11b"]["sessions"] == ["C1", "C2", "C3"] and len(f["h11b"]["pairs"]) == 3
    assert len(f["usability"]) == 11
