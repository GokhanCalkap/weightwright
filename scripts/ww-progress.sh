#!/usr/bin/env bash
# One-screen status of long jobs: running jobs, memory, GPU, the GPU lock, and the newest run's latest outputs.
# Usage: ww-progress.sh [NAME]   (NAME = a job started by ww-detached.sh; shows the end of its log)
DATA="${WEIGHTWRIGHT_DATA_DIR:-$HOME/weightwright-data}"
echo "--- $(date -u +%H:%M:%SZ) jobs"
for p in "$DATA"/logs/*.pid; do
  [ -f "$p" ] || continue
  n="$(basename "$p" .pid)"
  if kill -0 "$(cat "$p")" 2>/dev/null; then echo "$n: running (pid $(cat "$p"))"; else echo "$n: not running"; fi
done
echo "--- memory (MiB)"
free -m | head -3
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null
[ -f "$DATA/cache/gpu.lock" ] && echo "gpu.lock: $(cat "$DATA/cache/gpu.lock")"
RUN="$(ls -td "$DATA"/runs/*/ 2>/dev/null | head -1)"
if [ -n "$RUN" ]; then
  echo "--- newest run $(basename "$RUN")"
  for f in $(ls -t "$RUN"outputs/*.jsonl 2>/dev/null | head -3); do echo "$(wc -l < "$f") lines  $(basename "$f")"; done
  tail -n 3 "$RUN/events.log" 2>/dev/null | cut -c1-200
  grep -l run_failed "$RUN/events.log" >/dev/null 2>&1 && echo "!!! run_failed in events.log"
fi
if [ -n "${1:-}" ]; then echo "--- log $1"; tail -n 15 "$DATA/logs/$1.log" | cut -c1-300; fi
