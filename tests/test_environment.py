"""Run environment for the gate and sessions (pre-registered 2026-11-12, decision log 175ae62)."""
import os
import subprocess
import sys

import pytest

from sim import config, environment


def test_claude_app_detection_reads_only_the_main_executable():
    ps = ("  12 /Applications/Claude.app/Contents/MacOS/Claude\n"
          "  13 /Applications/Claude.app/Contents/Frameworks/Claude Helper.app/Contents/MacOS/Claude Helper\n"
          "  14 /usr/local/bin/claude\n")
    assert environment.claude_app_running(ps) == [12]


def test_prepare_warns_when_the_claude_app_runs(monkeypatch):
    monkeypatch.setattr(environment, "begin_activity", lambda r: True)
    monkeypatch.setattr(environment, "start_caffeinate", lambda: 4242)
    monkeypatch.setattr(environment, "claude_app_running", lambda: [77])
    seen = []
    rec = environment.prepare("t", log=seen.append)
    assert rec["app_nap_activity"] and rec["caffeinate_pid"] == 4242 and rec["claude_app_pids"] == [77]
    assert any("Claude desktop app" in w for w in rec["warnings"]) and seen
    monkeypatch.setattr(environment, "claude_app_running", lambda: [])
    assert environment.prepare("t", log=seen.append)["warnings"] == []


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_activity_and_caffeinate_are_real_power_assertions():
    code = ("import os,subprocess,time; from sim import environment as e; r=e.prepare('jtest-activity', log=lambda m: None);"
            "time.sleep(0.5); out=subprocess.run(['pmset','-g','assertions'],capture_output=True,text=True).stdout;"
            "print(int(f'pid {os.getpid()}(' in out and 'jtest-activity' in out), int(f\"pid {r['caffeinate_pid']}(caffeinate)\" in out))")
    r = subprocess.run([sys.executable, "-c", code], cwd=config.ROOT, capture_output=True, text=True, timeout=60)
    assert r.stdout.split()[-2:] == ["1", "1"], r.stdout + r.stderr


def test_gate_session_and_practice_use_the_environment():
    gate = (config.ROOT / "checks" / "latency_gate.py").read_text()
    assert "environment.prepare(" in gate and "sampler.sh" in gate and "block_wall_start_epoch" in gate
    run = (config.ROOT / "sim" / "runner.py").read_text()
    for fn in ("def cmd_session(", "def cmd_practice("):
        body = run[run.index(fn):]
        body = body[:body.index("\ndef ", 1)]
        assert "environment.prepare(" in body and 'rec["environment"] = env_rec' in body, fn
