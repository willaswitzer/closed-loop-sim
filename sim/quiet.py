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


def _table():
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,pcpu=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append((int(parts[0]), int(parts[1]), float(parts[2]), parts[3]))
    return rows


def own_tree(rows, root=None):
    """This process, its parent, and ALL its descendants (children, grandchildren, ...), so the
    simulator's own processes (tracker, pool workers, their helpers) never count as load."""
    root = os.getpid() if root is None else root
    children = {}
    for pid, ppid, _, _ in rows:
        children.setdefault(ppid, []).append(pid)
    tree, stack = {root, os.getppid()}, [root]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in tree:
                tree.add(c)
                stack.append(c)
    return tree


def check():
    load1 = os.getloadavg()[0]
    rows = _table()
    mine = own_tree(rows)
    heavy = []
    for pid, ppid, pcpu, cmd in rows:
        if pid in mine or "python" not in cmd.lower():
            continue
        training = any(p in cmd for p in TRAINING_PATTERNS)
        if pcpu > HEAVY_PCT or training:
            heavy.append({"pid": pid, "pcpu": pcpu, "command": cmd[:160], "training_pattern": training})
    return {"load1": load1, "max_load1": MAX_LOAD1, "heavy_python": heavy, "excluded_own_pids": sorted(mine),
            "quiet": load1 < MAX_LOAD1 and not heavy}


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=1))
