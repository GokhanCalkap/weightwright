#!/usr/bin/env bash
# Start a long `ww` job inside WSL, detached from the terminal that started it (setsid + nohup), so closing or
# killing the calling session (an agent's background shell, wsl.exe) does not stop it. Campaign steps resume where
# they stopped, so a job that dies anyway can be started again with the same command.
# Usage: ww-detached.sh NAME ww-arguments...      e.g. ww-detached.sh blind-1 campaign auto --campaign RUN_ID
# Log: <data_dir>/logs/NAME.log, pid: <data_dir>/logs/NAME.pid
set -euo pipefail
NAME="$1"
shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${WEIGHTWRIGHT_DATA_DIR:-$HOME/weightwright-data}"
mkdir -p "$DATA/logs"
LOG="$DATA/logs/$NAME.log"
PID="$DATA/logs/$NAME.pid"
if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
  echo "job $NAME is already running (pid $(cat "$PID"))" >&2
  exit 1
fi
export PATH="$HOME/.local/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/weightwright"
export UV_LINK_MODE=copy
cd "$REPO"
echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) start: ww $*" >> "$LOG"
rm -f "$PID"
# `setsid -f` forks and moves the child into a new session; the child writes its own pid, and this script waits
# for that before it exits. Exiting at once lost a race: wsl.exe kills the caller's process group when it returns,
# and sometimes did so before the child had left it (1 of 5 test starts died, with nothing in the log).
setsid -f nohup bash -c 'echo $$ > "$0"; uv run --frozen --extra gpu ww "$@"; echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) exit $?"' \
  "$PID" "$@" >> "$LOG" 2>&1 < /dev/null
for _ in $(seq 100); do
  [ -s "$PID" ] && break
  sleep 0.1
done
if ! { [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }; then
  echo "job $NAME did not start; see $LOG" >&2
  exit 1
fi
echo "started $NAME (pid $(cat "$PID"), session leader), log $LOG"
