#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

PID_FILE="${ROUTER_PID_FILE:-$PROJECT_DIR/router.pid}"
LOG_FILE="${ROUTER_LOG_FILE:-$PROJECT_DIR/router.log}"
HOST="${ROUTER_HOST:-127.0.0.1}"
PORT="${ROUTER_PORT:-40000}"
BASE_URL="${ROUTER_BASE_URL:-http://0.0.0.0:$PORT}"

find_router_pid() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi

  pgrep -f "uvicorn app.main:app --workers 1 --host 0.0.0.0 --port $PORT" | head -n 1 || true
}

PID="$(find_router_pid)"

if [[ -n "${PID:-}" ]]; then
  echo "Router process: running"
  echo "PID: $PID"
else
  echo "Router process: not running"
fi

echo "PID file: $PID_FILE"
echo "Log file: $LOG_FILE"
echo "Base URL: $BASE_URL"
echo "Entry: app.main:app"

if [[ -n "${PID:-}" ]]; then
  echo "Process command:"
  ps -p "$PID" -o args= || true
fi

python3 - <<'PY' "$BASE_URL"
import json
import sys
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

base = sys.argv[1].rstrip("/")

def fetch(path, timeout=5):
    req = Request(base + path, headers={"Accept": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))

try:
    status, root = fetch("/")
    print(f"HTTP check: ok ({status})")
    print(f"Service: {root.get('service', '-')}")
except (HTTPError, URLError, TimeoutError, ValueError) as e:
    print(f"HTTP check: failed ({e})")
    sys.exit(0)

try:
    _, health = fetch("/api/health", timeout=5)
    print(f"PID: {health.get('pid', '-')}")
    print(f"Hostname: {health.get('hostname', '-')}")
    print(f"Started: {health.get('started_at', '-')}")
    print(f"Version: {health.get('version', '-')}")
    print(f"Local backends: {', '.join(health.get('local_backends', []))}")
    print(f"Cloud model: {health.get('cloud_model', '-')}")
except Exception as e:
    print(f"Health check: failed ({e})")

try:
    _, metrics = fetch("/api/dashboard/metrics?window_minutes=5", timeout=8)
    totals = metrics.get("totals", {})
    cloud = metrics.get("cloud_model", {})
    backend = metrics.get("backend_health", [])
    unhealthy_stream = sum(1 for row in backend if row.get("mode") == "stream" and not row.get("healthy"))
    unhealthy_nonstream = sum(1 for row in backend if row.get("mode") == "nonstream" and not row.get("healthy"))
    print(f"Requests (5m): {totals.get('requests', 0)}")
    print(f"Errors (5m): {totals.get('errors', 0)}")
    print(f"Cloud model: {cloud.get('model_tag', '-')}")
    print(f"Cloud ready: {cloud.get('ok')}")
    if cloud.get("ok") is False:
      print(f"Cloud error: {str(cloud.get('error', ''))[:200]}")
    print(f"Unhealthy stream backends: {unhealthy_stream}")
    print(f"Unhealthy non-stream backends: {unhealthy_nonstream}")
except Exception as e:
    print(f"Metrics check: failed ({e})")
PY

if [[ -f "$LOG_FILE" ]]; then
  echo "Recent log tail:"
  tail -n 10 "$LOG_FILE" || true
fi
