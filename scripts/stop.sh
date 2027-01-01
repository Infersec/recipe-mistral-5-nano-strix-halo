#!/bin/bash
# stop.sh — stop the NemoChonk Nano server and leave nothing behind.
#
# The container runs with --rm, so `docker stop` removes it automatically;
# stop.sh additionally waits for the removal to complete, dumps the final
# server log to $LOG_DIR, verifies the port is closed and that no container
# with our name remains. Idempotent: stopping a stopped server exits 0.
# Some callers invoke this script as `sh scripts/<name>.sh` (dash), which
# bypasses the shebang — dash rejects BASH_SOURCE / `source` / arrays.
# Re-exec under bash before any bashism runs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi

set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

require_cmd docker
ensure_dirs

if ! container_exists; then
    if health_ok; then
        warn "a server answers on :$PORT but it is not container '$CONTAINER_NAME' — stop it manually."
        exit 1
    fi
    log "not running"
    exit 0
fi

state=$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME")
log "stopping container '$CONTAINER_NAME' (state: $state)"

# Capture the server log while the container still exists (--rm removes it
# on stop, after which `docker logs` is gone). Reuse the file start.sh chose.
if [ -f "$NEMO_HOME/current_log" ]; then
    LOG=$(cat "$NEMO_HOME/current_log")
else
    LOG="$LOG_DIR/serve_$(date +%Y%m%d_%H%M%S).log"
fi
docker logs "$CONTAINER_NAME" > "$LOG" 2>&1 || true
ln -sfn "$LOG" "$LOG_DIR/serve_latest.log"

docker stop -t 120 "$CONTAINER_NAME" >/dev/null &
stop_pid=$!

# --rm removal races with `docker stop` returning; wait for both.
wait "$stop_pid" || true
for _ in $(seq 1 30); do
    container_exists || break
    sleep 1
done

if container_exists; then
    warn "container still exists after stop — forcing removal"
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
fi

# Final verification.
if container_exists; then
    die "container '$CONTAINER_NAME' could not be removed"
fi
if health_ok; then
    die "port :$PORT still answers — another server is running"
fi
log "stopped and removed (log: $LOG)"
