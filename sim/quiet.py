"""Quiet-machine check (Willa 2026-11-11): the latency gate and real sessions run only when
the 1-minute load average is < 1 and no other heavy Python process is running (CPU
contention would make latency measurements, and the loop's timing, meaningless).
"Heavy": any other process whose command mentions python using > HEAVY_PCT % CPU, or any
process matching a known training command (motor-decoding experiments, pytest)."""
import os
import subprocess

MAX_LOAD1 = 1.0
HEAVY_PCT = 20.0
TRAINING_PATTERNS = ("experiments/", "pytest", "train", "select_hyper.py", "power.py")


def check():
    load1 = os.getloadavg()[0]
    me = {os.getpid(), os.getppid()}
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,pcpu=,command="], capture_output=True, text=True).stdout
    heavy = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, pcpu, cmd = int(parts[0]), int(parts[1]), float(parts[2]), parts[3]
        if pid in me or ppid in me or "python" not in cmd.lower():
            continue
        if "sim/quiet.py" in cmd or "sim.tracking" in cmd:
            continue
        training = any(p in cmd for p in TRAINING_PATTERNS)
        if pcpu > HEAVY_PCT or training:
            heavy.append({"pid": pid, "pcpu": pcpu, "command": cmd[:160], "training_pattern": training})
    return {"load1": load1, "max_load1": MAX_LOAD1, "heavy_python": heavy,
            "quiet": load1 < MAX_LOAD1 and not heavy}


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=1))
