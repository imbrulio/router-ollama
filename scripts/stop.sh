#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PID_FILE="${ROUTER_PID_FILE:-$PROJECT_DIR/router.pid}"
TIMEOUT_SECONDS="${ROUTER_SHUTDOWN_TIMEOUT_SECONDS:-15}"
HOST="${ROUTER_HOST:-0.0.0.0}"
PORT="${ROUTER_PORT:-40000}"

find_router_pid() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi

  pgrep -f "uvicorn app.main:app --workers 1 --host $HOST --port $PORT" | head -n 1 || true
}

kill_port_listeners() {
  local port_pid
  port_pid="$(lsof -t -i TCP:"$PORT" -s TCP:LISTEN 2>/dev/null || true)"
  if [[ -n "${port_pid:-}" ]]; then
    echo "Found process(es) listening on port $PORT: $port_pid"
    for p in $port_pid; do
      if [[ "${p}" != "${PID:-}" ]]; then
        echo "Killing stray listener PID $p on port $PORT"
        kill -9 "$p" 2>/dev/null || true
      fi
    done
  fi
}

PID="$(find_router_pid)"

if [[ -z "${PID:-}" ]]; then
  kill_port_listeners
  echo "Router is not running"
  rm -f "$PID_FILE"
  exit 0
fi

echo "Stopping router PID $PID"
kill "$PID" 2>/dev/null || true

for _ in $(seq 1 "$TIMEOUT_SECONDS"); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    kill_port_listeners
    echo "Router stopped"
    exit 0
  fi
  sleep 1
done

echo "Router did not stop after ${TIMEOUT_SECONDS}s, sending SIGKILL"
kill -9 "$PID" 2>/dev/null || true
sleep 1

# Kill any uvicorn processes matching our pattern as a safety net
pgrep -f "uvicorn app.main:app" | while read -r p; do
  if [ "$p" != "$PID" ]; then
    echo "Also stopping stray process $p"
    kill -9 "$p" 2>/dev/null || true
  fi
done

kill_port_listeners
rm -f "$PID_FILE"
echo "Router stopped"
