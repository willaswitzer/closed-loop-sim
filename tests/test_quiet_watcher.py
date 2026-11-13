"""The quiet-check watcher (decision log 175ae62): the 2026-11-12 watcher piped `sim.quiet` into a
second Python process, which the check flags (its own tree is itself, its parent and its
descendants, not its siblings), so it could never pass. The fixed path: `sim.quiet --exit-code`
and tools/when_quiet.sh, which never pipes the JSON into another process."""
import json
import os
import subprocess

from sim import config, quiet

WATCHER = config.ROOT / "tools" / "when_quiet.sh"


def test_a_sibling_python_process_is_outside_the_own_tree():
    rows = [(50, 1, 0.0, "zsh"), (100, 50, 0.0, "Python"), (101, 50, 0.0, "Python"),   # the bug: a sibling
            (102, 100, 0.0, "Python")]                                                 # a child is own tree
    mine = quiet.own_tree(rows, root=100)
    assert 102 in mine and 100 in mine and 101 not in mine


def test_exit_code_follows_the_check(tmp_path, monkeypatch):
    out = tmp_path / "q.json"
    monkeypatch.setattr(quiet, "check", lambda: {"quiet": True})
    assert quiet.main(["--exit-code", "--out", str(out)]) == 0 and json.loads(out.read_text())["quiet"] is True
    monkeypatch.setattr(quiet, "check", lambda: {"quiet": False})
    assert quiet.main(["--exit-code", "--out", str(out)]) == 1
    assert quiet.main(["--out", str(out)]) == 0                  # without --exit-code: always 0


def _watch(tmp_path, quiet_cmd, polls=3):
    marker = tmp_path / "ran"
    env = dict(os.environ, POLL_S="0.05", QUIET_CMD=quiet_cmd, QUIET_OUT=str(tmp_path / "q.json"))
    r = subprocess.run([str(WATCHER), "--polls", str(polls), "--", "touch", str(marker)], env=env,
                       capture_output=True, text=True, timeout=60)
    return r, marker.exists()


def test_watcher_starts_the_command_only_when_the_check_passes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    r, ran = _watch(tmp_path / "a", "true")
    assert r.returncode == 0 and ran and "quiet; starting" in r.stdout
    r, ran = _watch(tmp_path / "b", "false")
    assert r.returncode == 3 and not ran and "GAVE_UP" in r.stdout


def test_watcher_never_pipes_the_check_into_another_process():
    src = WATCHER.read_text()
    assert "sim.quiet --exit-code" in src and "python -c" not in src
    assert not any("| " in line and "python" in line for line in src.splitlines() if not line.lstrip().startswith("#"))
