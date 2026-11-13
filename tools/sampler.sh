#!/bin/zsh
# External 1 s sampler for the latency gate (pre-registered 2026-11-12, decision log 175ae62).
# One line per second: wall time (epoch, ms), the frontmost app, and the top processes by CPU.
#   tools/sampler.sh OUTFILE [N_TOP]
# Started by checks/latency_gate.py as its own child (so the quiet check counts it as the gate's
# tree) and stopped by it at the end. Uses only ps and lsappinfo (no Python).
zmodload zsh/datetime
out=$1; ntop=${2:-6}
: > "$out"
parent=$PPID
while kill -0 $parent 2>/dev/null; do          # exits by itself if the gate dies
  t=$EPOCHREALTIME
  asn=$(lsappinfo front 2>/dev/null)
  front=$(lsappinfo info -only name "$asn" 2>/dev/null | sed -E 's/.*"LSDisplayName"="([^"]*)".*/\1/')
  top=$(ps -Ao pid=,%cpu=,comm= -r | head -n $ntop | awk '{c=$3; for(i=4;i<=NF;i++) c=c" "$i; n=split(c,a,"/"); printf "%s:%s:%s; ", $1, $2, a[n]}')
  printf "%.3f\tfront=%s\ttop=%s\n" $t "$front" "$top" >> "$out"
  sleep 1
done
