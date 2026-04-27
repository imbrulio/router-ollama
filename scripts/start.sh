#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PID_FILE="${ROUTER_PID_FILE:-$PROJECT_DIR/router.pid}"
LOG_FILE="${ROUTER_LOG_FILE:-$PROJECT_DIR/router.log}"
HOST="${ROUTER_HOST:-0.0.0.0}"
PORT="${ROUTER_PORT:-40000}"
MODE="${1:-}"

ENTRYPOINT="${ROUTER_ENTRYPOINT:-app.main:app}"

is_running() {
  local pid
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

cleanup_stale_pid() {
  if [[ -f "$PID_FILE" ]] && ! is_running; then
    rm -f "$PID_FILE"
  fi
}

start_foreground() {
  export ROUTER_GEMINI_TRIGGER_ENABLED=0
  export HF_HOME="${HF_HOME:-$PROJECT_DIR/models}"
  export ROUTER_HF_TOKENIZER_LOCAL_ONLY="${ROUTER_HF_TOKENIZER_LOCAL_ONLY:-0}"
  export ROUTER_HF_TOKENIZER_QWEN="${ROUTER_HF_TOKENIZER_QWEN:-Qwen/Qwen3-0.6B}"

  exec .venv/bin/python -m uvicorn "$ENTRYPOINT" --workers 1 --host "$HOST" --port "$PORT"
}

cleanup_stale_pid

if is_running; then
  echo "Router already running with PID $(cat "$PID_FILE")"
  exit 0
fi

# Check if something else is using our port
if ss -tlnp 2>/dev/null | grep -q ":$PORT "; then
  echo "WARNING: Port $PORT is already in use by another process."
  echo "Run ./stop.sh first, or use a different port."
  ss -tlnp 2>/dev/null | grep ":$PORT " || true
  exit 1
fi

if [[ "$MODE" == "--foreground" ]]; then
  start_foreground
fi

if [[ "$MODE" == "--help" ]]; then
  echo "Usage: $0 [--foreground]"
  echo "Default: start router in background and write PID to $PID_FILE"
  echo ""
  echo "Environment variables:"
  echo "  ROUTER_HOST          Listen host (default: 0.0.0.0)"
  echo "  ROUTER_PORT          Listen port (default: 40000)"
  echo "  ROUTER_PID_FILE      PID file path (default: $PROJECT_DIR/router.pid)"
  echo "  ROUTER_LOG_FILE      Log file path (default: $PROJECT_DIR/router.log)"
  echo "  ROUTER_ENTRYPOINT    Uvicorn entrypoint (default: app.main:app)"
  exit 0
fi

mkdir -p "$(dirname "$LOG_FILE")"
touch "$LOG_FILE"

setsid bash -c '
  cd "$1"
  exec .venv/bin/python -m uvicorn "$4" --workers 1 --host "$2" --port "$3"
' _ "$PROJECT_DIR" "$HOST" "$PORT" "$ENTRYPOINT" >>"$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

sleep 1
if kill -0 "$PID" 2>/dev/null; then
  echo "Router started"
  echo "PID: $PID"
  echo "Log: $LOG_FILE"
  echo "PID file: $PID_FILE"
  echo "Entry: $ENTRYPOINT"
else
  echo "Router failed to start. Check $LOG_FILE"
  rm -f "$PID_FILE"
  exit 1
fi
