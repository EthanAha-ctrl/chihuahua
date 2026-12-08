#!/usr/bin/env bash
# Log, once a minute until the process exits, the summed resident memory of every process in the
# session led by <pid>, together with the host's available memory and used swap. Used for the peak
# memory of the optimize stage in section 2 of the README; start trial_compile.py under setsid so
# that its TensorFlow worker processes share its session.
#
# Usage:
#   setsid python trial_compile.py ... > optimize_compile.log 2>&1 &
#   src/components/f_inference_engine_trial_compile/memlog.sh $! > rss.log &
set -euo pipefail

(( $# == 1 )) || { echo "usage: $0 <session leader pid>" >&2; exit 1; }
pid="$1"
kill -0 "$pid" 2>/dev/null || { echo "FATAL: no process $pid" >&2; exit 1; }
while kill -0 "$pid" 2>/dev/null; do
  rss_mb=$(ps -s "$pid" -o rss= | awk '{sum += $1} END {print int(sum / 1024)}')
  avail_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  swap_mb=$(free -m | awk '/Swap/ {print $3}')
  echo "$(date +%H:%M:%S) sess_rss_mb=$rss_mb avail_mb=$avail_mb swap_used_mb=$swap_mb"
  sleep 60
done
