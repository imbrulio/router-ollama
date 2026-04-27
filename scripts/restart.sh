#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "Restarting router..."

# Stop the router (gracefully)
"$SCRIPT_DIR/stop.sh"

# Brief pause to let the port free up
sleep 1

# Start the router (in background by default)
"$SCRIPT_DIR/start.sh"

echo "Restart complete."
