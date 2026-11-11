#!/bin/zsh
# Background jobs by PID file (standing rule, Willa 2026-11-11). Never pkill/pgrep by name.
#   tools/bg.sh start NAME CMD...     write scratch/pids/NAME.pid (this shell's PID), then exec CMD
#                                     (exec keeps the PID, so the file names the job itself)
#   tools/bg.sh stop NAME EXPECTED    kill the PID in NAME.pid only if `ps -p PID -o command=`
#                                     contains EXPECTED; otherwise refuse
#   tools/bg.sh status NAME           show the PID and its command (or "not running")
set -u
DIR="$(cd "$(dirname "$0")/.." && pwd)/scratch/pids"
mkdir -p "$DIR"
cmd=$1; name=$2; shift 2
f="$DIR/$name.pid"
case $cmd in
  start)
    echo $$ > "$f"
    echo "$*" > "$f.cmd"
    exec "$@" ;;
  stop)
    expected=$1
    [[ -f $f ]] || { echo "no PID file $f"; exit 1; }
    pid=$(<"$f")
    actual=$(ps -p "$pid" -o command= 2>/dev/null)
    if [[ -z $actual ]]; then echo "PID $pid ($name) not running"; rm -f "$f"; exit 0; fi
    if [[ $actual != *"$expected"* ]]; then
      echo "REFUSING: PID $pid runs '$actual', which does not contain '$expected'"; exit 2
    fi
    kill "$pid" && echo "stopped $name (PID $pid): $actual" && rm -f "$f" ;;
  status)
    [[ -f $f ]] || { echo "$name: no PID file"; exit 0; }
    pid=$(<"$f"); actual=$(ps -p "$pid" -o command= 2>/dev/null)
    echo "$name: PID $pid ${actual:-not running}" ;;
  *) echo "usage: bg.sh start|stop|status NAME ..."; exit 1 ;;
esac
