"""Quiet-machine check (Willa 2026-11-11; rule amended 2026-11-12, pre-registered before any
latency-gate result). The latency gate (before and after) and every session preflight run only
when, over a 10 s window and excluding the simulator's own process tree:
  (1) no other heavy process: no process above 20% CPU sustained over the window (CPU time
      consumed in the window / window length), and no python or docker process at all;
      WindowServer (macOS's display compositor) is exempt from the 20% limit (amended
      2026-11-12, pre-registered) but still counts toward (2);
  (2) system CPU idle >= 70%: 1 - sum(CPU time of processes outside the tree) / (window x
      number of logical CPUs).
Load averages are recorded, not used to decide (the Mac's idle baseline sits near 1).
The own tree: this process, its parent, and all their descendants (tracker, pool workers)."""
import os
import subprocess
import time

WINDOW_S = 10.0
HEAVY_PCT = 20.0
MIN_IDLE = 0.70
NAMED = ("python", "docker")
# Willa 2026-11-12 (pre-registered): macOS's display compositor renders the simulator's own window;
# exempt from the per-process limit, still counted toward the idle requirement.
EXEMPT_FROM_HEAVY = ("windowserver",)


def _cputime(s):
    """ps 'time' ([[dd-]hh:]mm:ss.ss) -> seconds."""
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [float(p) for p in s.split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return days * 86400 + sec


def _sample():
    """{pid: (ppid, cpu_seconds, executable path)} for every process."""
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,time=,comm="], capture_output=True, text=True).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            try:
                rows[int(parts[0])] = (int(parts[1]), _cputime(parts[2]), parts[3])
            except ValueError:
                continue
    return rows


def _table():
    """[(pid, ppid, cpu_seconds, comm)] (kept for own_tree)."""
    return [(pid, ppid, cpu, comm) for pid, (ppid, cpu, comm) in _sample().items()]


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


def _named(comm):
    base = os.path.basename(comm).lower()
    return any(n in base for n in NAMED)


def check(window_s=WINDOW_S, sample=_sample, sleep=time.sleep, ncpu=None, root=None):
    ncpu = ncpu or os.cpu_count()
    a = sample()
    sleep(window_s)
    b = sample()
    rows = [(pid, ppid, cpu, comm) for pid, (ppid, cpu, comm) in b.items()]
    mine = own_tree(rows, root=root)
    heavy, named, busy = [], [], 0.0
    for pid, (ppid, cpu, comm) in b.items():
        if pid in mine:
            continue
        used = max(cpu - a[pid][1], 0.0) if pid in a else 0.0     # new processes: counted from the next check
        busy += used
        pct = 100.0 * used / window_s
        if pct > HEAVY_PCT and os.path.basename(comm).lower() not in EXEMPT_FROM_HEAVY:
            heavy.append({"pid": pid, "pcpu_window": round(pct, 1), "command": comm[:160]})
        if _named(comm):
            named.append({"pid": pid, "pcpu_window": round(pct, 1), "command": comm[:160]})
    idle = 1.0 - busy / (window_s * ncpu)
    return {"rule": "2026-11-12: no heavy (>20% over window; WindowServer exempt) or python/docker process outside "
                    "own tree; idle >= 0.70 (WindowServer counted)",
            "window_s": window_s, "ncpu": ncpu, "idle_excl_own": round(idle, 4), "min_idle": MIN_IDLE,
            "heavy": heavy, "python_or_docker": named, "excluded_own_pids": sorted(mine),
            "loadavg_recorded": list(os.getloadavg()),
            "quiet": idle >= MIN_IDLE and not heavy and not named}


def main(argv=None):
    """python -m sim.quiet [--exit-code] [--out FILE]. --exit-code: exit 0 if quiet, 1 if not, so a
    watcher never pipes the JSON into a second Python process (which this check would flag as an
    outside Python process: the 2026-11-12 watcher bug, decision log 175ae62)."""
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--exit-code", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = check()
    text = json.dumps(r, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        print(text)
    return (0 if r["quiet"] else 1) if a.exit_code else 0


if __name__ == "__main__":
    raise SystemExit(main())
