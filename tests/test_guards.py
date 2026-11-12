import subprocess
import sys

import pytest

from sim import config, guards


def run_py(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=config.ROOT)


def test_write_guard_blocks_writes_under_motor_decoding():
    target = config.MD_ROOT / "scratch" / "SHOULD_NOT_EXIST.txt"
    r = run_py(f"from sim import guards; guards.install_write_guard(); open({str(target)!r}, 'w')")
    assert r.returncode != 0 and "write guard" in r.stderr
    assert not target.exists()


def test_write_guard_allows_reads_and_local_writes(tmp_path):
    r = run_py(f"from sim import guards; guards.install_write_guard(); "
               f"open({str(config.MD_ROOT / 'README.md')!r}).read(); open({str(tmp_path / 'x')!r}, 'w').write('ok')")
    assert r.returncode == 0, r.stderr


def test_write_guard_blocks_mkdir_and_remove():
    for call in ("import os; os.mkdir", "import os; os.remove"):
        r = run_py(f"from sim import guards; guards.install_write_guard(); {call}({str(config.MD_ROOT / 'zz_guard_test')!r})")
        assert "write guard" in r.stderr


def test_blind_guard_until_e_reports(monkeypatch):
    monkeypatch.setattr(config, "E_REPORTED_COMMIT", None)       # the pre-report state (E reported 3276336)
    guards.check_day(0)
    for d in (14, 32, 144, 303, 463, 508):
        with pytest.raises(PermissionError, match="blind guard"):
            guards.check_day(d)
    with pytest.raises(ValueError):
        guards.check_day(15)


def test_pilot_guard(tmp_path):
    with pytest.raises(PermissionError):
        guards.check_not_pilot(tmp_path / "pilot" / "x.json")
    guards.check_not_pilot(tmp_path / "sessions" / "x.json")


def test_smoke_dir_refused_like_pilot(tmp_path):
    """Willa 2026-11-12: the smoke test's output (smoke/) is never analysed."""
    from sim import logio
    for d in ("smoke", "pilot"):
        with pytest.raises(PermissionError, match=f"{d} guard"):
            guards.check_not_pilot(tmp_path / d / "run-1" / "hand.json")
        with pytest.raises(PermissionError):
            logio.load_block(tmp_path / d / "run-1" / "hand.json")
    guards.check_not_pilot(tmp_path / "sessions" / "smoke_notes.json")          # only a whole path component
