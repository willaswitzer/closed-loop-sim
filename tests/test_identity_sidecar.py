"""Amendment A1 (post-freeze, Willa 2026-11-13; decision log): no block JSON or session.json names a
decoder or carries a block-level fingerprint; the identities go to a gitignored sidecar whose sha256
is in session.json. Dry-run path (synthetic; simulated neural activity)."""
import hashlib
import json
import subprocess

import pytest

from sim import config, decoders, dryrun, protocol

NAMES = tuple(decoders.HYPER)            # Wiener, Kalman, GRU


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("a1") / "run"
    path, recs = dryrun.run(out, seed=11, sessions=["C1", "S1", "S2"])
    return path, {r["session"]: r for r in recs}


def test_no_block_json_or_session_json_names_a_decoder(run):
    path, recs = run
    assert set(recs) == {"C1", "S1", "S2"} and set(NAMES) == {"Wiener", "Kalman", "GRU"}
    files = list((path / "sessions").glob("*/*.json"))
    files = [p for p in files if p.name != protocol.IDENTITY_SIDECAR]
    assert any(p.name == "session.json" for p in files) and len(files) > 10
    for p in files:
        text = p.read_text()
        for n in NAMES:
            assert n not in text, (p, n)
        assert '"decoder_fingerprint"' not in text and '"decoder_fingerprints"' not in text, p


def test_sidecar_holds_the_identities_and_matches_its_hash(run):
    path, recs = run
    for s, rec in recs.items():
        side = path / "sessions" / s / protocol.IDENTITY_SIDECAR
        assert hashlib.sha256(side.read_bytes()).hexdigest() == rec["decoder_identity_sha256"]
        doc = json.loads(side.read_text())
        labels = [b["label"] for b in rec["blocks"]]
        assert sorted(doc["blocks"]) == sorted(labels)
        coded = [b["label"] for b in rec["blocks"] if "code" in b]
        assert coded and all(doc["blocks"][lab]["decoder"] in NAMES for lab in coded)
        assert all(doc["blocks"][lab]["decoder"] is None for lab in ("00_practice", "01_calibration"))
        if rec["kind"] == "h11b":
            assert set(doc["decoder_fingerprints"]) == set(NAMES)


def test_h11a_integrity_fingerprints_stay_in_session_json(run):
    """analysis/final.py reads them (no analysis change under A1)."""
    _, recs = run
    assert recs["S1"]["fixed_fingerprint"] == recs["S1"]["adaptive_fingerprint"]
    assert recs["S2"]["fixed_fingerprint"] == recs["S1"]["fixed_fingerprint"]


def test_sidecar_is_committed_after_unblinding():
    # 2026-12-07 (Willa, publication prep): was test_sidecar_is_gitignored. Before unblinding the sidecar
    # was gitignored; after unblinding (2026-12-07 02:03:27 -0500) the sidecars were committed (23b80ea)
    # and the ignore pattern removed. The sidecar must now be tracked and not ignored.
    p = f"sessions/C2/{protocol.IDENTITY_SIDECAR}"
    assert subprocess.run(["git", "check-ignore", "--no-index", "-q", p], cwd=config.ROOT).returncode == 1, p
    assert subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=config.ROOT,
                          capture_output=True).returncode == 0, p
