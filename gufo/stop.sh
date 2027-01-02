#!/bin/bash
# stop.sh — stop the Gufo server and leave nothing behind.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=../scripts/common.sh
source "$REPO_ROOT/scripts/common.sh"

GUFO_HOME=${GUFO_HOME:-$NEMO_HOME/gufo}
GUFO_PORT=${GUFO_PORT:-8732}

# Bracket pattern so the pgrep/pkill pattern never matches this script's own
# command line (ssh-run scripts carry their text in argv).
PIDS=$(pgrep -f "gufo[-]build/gufo serve" || true)
if [ -z "$PIDS" ]; then
    if curl -sf -m 2 "http://localhost:$GUFO_PORT/v1/models" >/dev/null 2>&1; then
        warn "a server answers on :$GUFO_PORT but no gufo process was found — stop it manually"
        exit 1
    fi
    log "not running"
    exit 0
fi

log "stopping gufo (pid: $(echo "$PIDS" | tr '\n' ' '))"
kill $PIDS 2>/dev/null || true
for _ in $(seq 1 30); do
    pgrep -f "gufo[-]build/gufo serve" >/dev/null 2>&1 || break
    sleep 1
done
if pgrep -f "gufo[-]build/gufo serve" >/dev/null 2>&1; then
    warn "still running — forcing"
    pkill -9 -f "gufo[-]build/gufo serve" 2>/dev/null || true
fi
if curl -sf -m 2 "http://localhost:$GUFO_PORT/v1/models" >/dev/null 2>&1; then
    die "port :$GUFO_PORT still answers"
fi
log "stopped (log: $GUFO_HOME/serve.log)"
