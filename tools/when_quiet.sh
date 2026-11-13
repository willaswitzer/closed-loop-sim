#!/bin/zsh
# Start a command once the machine is quiet (decision log 175ae62; replaces the 2026-11-12 watcher,
# whose JSON parser was a second Python process that the quiet check itself flagged).
#   tools/when_quiet.sh [--not-before EPOCH] [--expect-head SHA] [--require-clean] [--polls N] -- CMD ...
# Waits until EPOCH, then polls every $POLL_S seconds (default 60), at most N times (default 60):
# HEAD must equal SHA (if given), the tree must be clean (if --require-clean), and the quiet check
# must exit 0. Then it exec's CMD (same PID, so a bg.sh PID file names the command). The check is
# $QUIET_CMD (default: .venv/bin/python -m sim.quiet --exit-code --out $QUIET_OUT); its output is
# written to a file and never piped into another process. Keeps the Mac awake while waiting
# (caffeinate -is watching this PID; it ends with the command).
cd "$(dirname "$0")/.."
not_before=0; expect=""; clean=0; polls=60
while [[ $# -gt 0 ]]; do
  case $1 in
    --not-before) not_before=$2; shift 2 ;;
    --expect-head) expect=$2; shift 2 ;;
    --require-clean) clean=1; shift ;;
    --polls) polls=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[[ $# -gt 0 ]] || { echo "no command given"; exit 2; }
POLL_S=${POLL_S:-60}
QUIET_OUT=${QUIET_OUT:-scratch/when_quiet_last.json}
QUIET_CMD=${QUIET_CMD:-".venv/bin/python -m sim.quiet --exit-code --out $QUIET_OUT"}
caffeinate -is -w $$ &
while (( $(date +%s) < not_before )); do sleep 20; done
echo "$(date '+%F %T') waiting for quiet (expect HEAD ${expect:-any}, clean=$clean, polls=$polls)"
for i in $(seq 1 $polls); do
  ok=1; why=""
  if [[ -n $expect && $(git rev-parse --short HEAD) != $expect* ]]; then ok=0; why="HEAD $(git rev-parse --short HEAD) != $expect"; fi
  if (( clean )) && [[ -n $(git status --porcelain) ]]; then ok=0; why="$why dirty tree"; fi
  if (( ok )); then
    eval "$QUIET_CMD" > /dev/null 2>&1; rc=$?
    if (( rc == 0 )); then
      echo "$(date '+%F %T') poll $i: quiet; starting: $*"
      exec "$@"
    fi
    why="not quiet (exit $rc; see $QUIET_OUT)"
  fi
  echo "$(date '+%F %T') poll $i: $why"
  sleep $POLL_S
done
echo "$(date '+%F %T') GAVE_UP after $polls polls"
exit 3
