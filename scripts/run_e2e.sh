#!/bin/bash
# Run end-to-end tests against the live router.
#
# Usage:
#   ./scripts/run_e2e.sh              # start router, run tests, stop router
#   ./scripts/run_e2e.sh --no-start   # assume router is already running
#   ./scripts/run_e2e.sh --no-stop    # leave router running after tests
#   ./scripts/run_e2e.sh --keep      # don't start or stop router
#
# Environment variables:
#   ROUTER_BASE_URL   Base URL (default: http://127.0.0.1:40000)
#   ROUTER_E2E_TIMEOUT  Per-request timeout in seconds (default: 30)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

START_ROUTER=true
STOP_ROUTER=true

for arg in "$@"; do
  case "$arg" in
    --no-start) START_ROUTER=false ;;
    --no-stop)  STOP_ROUTER=false ;;
    --keep)     START_ROUTER=false; STOP_ROUTER=false ;;
    --help|-h)
      echo "Usage: $0 [--no-start] [--no-stop] [--keep]"
      echo ""
      echo "  --no-start   Don't start the router (assume it's already running)"
      echo "  --no-stop    Don't stop the router after tests"
      echo "  --keep       Don't start or stop router"
      exit 0
      ;;
  esac
done

export ROUTER_BASE_URL="${ROUTER_BASE_URL:-http://127.0.0.1:40000}"
export ROUTER_E2E_TIMEOUT="${ROUTER_E2E_TIMEOUT:-30}"

# Start router if needed
if [[ "$START_ROUTER" == true ]]; then
  echo "Starting router..."
  "$SCRIPT_DIR/start.sh"
  sleep 2

  # Verify it's up
  if ! curl -sf --max-time 5 "$ROUTER_BASE_URL/" > /dev/null 2>&1; then
    echo "ERROR: Router did not start. Check $PROJECT_DIR/router.log"
    exit 1
  fi
  echo "Router is up at $ROUTER_BASE_URL"
fi

# Run the e2e tests
echo ""
echo "Running e2e tests against $ROUTER_BASE_URL ..."
echo ""

cd "$PROJECT_DIR"

EXIT_CODE=0
.venv/bin/python -m pytest tests/test_e2e.py -v --tb=short -m e2e "$@" || EXIT_CODE=$?

echo ""

# Stop router if we started it
if [[ "$START_ROUTER" == true && "$STOP_ROUTER" == true ]]; then
  echo "Stopping router..."
  "$SCRIPT_DIR/stop.sh"
fi

if [[ $EXIT_CODE -eq 0 ]]; then
  echo "✓ All e2e tests passed"
else
  echo "✗ Some e2e tests failed (exit code $EXIT_CODE)"
fi

exit $EXIT_CODE
