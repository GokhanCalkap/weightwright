#!/usr/bin/env bash
# Watch a job started by ww-detached.sh and print one line per event, for an agent's monitor tool or a terminal:
# a status line every INTERVAL seconds (finished evaluations, current output rows, GPU memory/load/temperature/power),
# a line as soon as the log shows an error or the GPU runs hot or throttles, and a final line when the job ends.
# Usage: ww-watch.sh NAME [INTERVAL_S=720] [HOT_C=87]
# Only the log lines after the job's last "start:" line are read, so earlier attempts in the same log are ignored.
set -u
DATA="${WEIGHTWRIGHT_DATA_DIR:-$HOME/weightwright-data}"
NAME="$1"; INTERVAL="${2:-720}"; HOT="${3:-87}"
LOG="$DATA/logs/$NAME.log"; PID="$(cat "$DATA/logs/$NAME.pid")"
current() { awk '/=== .* start:/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$LOG"; }
last=0; err_seen=0; hot_seen=0
while true; do
  C="$(current)"
  if [ "$err_seen" = 0 ] && echo "$C" | grep -qE "Traceback|Killed|out of memory|OOM|run_failed"; then
    echo "ERROR in log: $(echo "$C" | grep -E "RuntimeError|WwError|Error:|OOM|Killed" | tail -n 2 | cut -c1-250 | tr '\n' ' ')"
    err_seen=1
  fi
  if ! kill -0 "$PID" 2>/dev/null || echo "$C" | grep -q "=== .* exit"; then
    echo "JOB ENDED: $(echo "$C" | grep '=== .* exit' | tail -1)"; exit 0
  fi
  T="$(nvidia-smi --query-gpu=temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null)"
  temp="${T%%,*}"
  if [ "$hot_seen" = 0 ] && { [ "${temp%.*}" -ge "$HOT" ] 2>/dev/null || echo "$T" | grep -q ", Active"; }; then
    echo "GPU HOT/THROTTLING: $T"; hot_seen=1
  fi
  now=$(date +%s)
  if [ $((now - last)) -ge "$INTERVAL" ]; then
    RUN="$(ls -td "$DATA"/runs/*/ 2>/dev/null | head -1)"
    n_done=$(ls "$RUN"outputs/*_graded.jsonl 2>/dev/null | wc -l)
    cur="$(ls -t "$RUN"outputs/*.jsonl 2>/dev/null | grep -v _graded | head -1)"
    rows=$([ -n "$cur" ] && wc -l < "$cur" || echo 0)
    gpu="$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null)"
    echo "$(date -u +%H:%M)Z $(basename "$RUN"): graded=$n_done current=$(basename "${cur:-none}") rows=$rows gpu=[$gpu]"
    last=$now
  fi
  sleep 30
done
