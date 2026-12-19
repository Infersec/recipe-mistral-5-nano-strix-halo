#!/bin/bash
# suite.sh — run the test harness against a running server and store the
# output under results/.
#
# Usage:  eval/suite.sh
# Env:    NANO_URL (default http://localhost:8000)
#         CLIENTS=4            clients for the concurrency benchmark
#         NEEDLE=1 NEEDLE_TOKENS=32768   also run the retrieval test
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL=${NANO_URL:-http://localhost:8000}
OUT="$REPO_ROOT/results/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

log() { printf '%s\n' "$*"; }

if ! curl -sf -m 3 "$URL/health" >/dev/null; then
    echo "server not healthy at $URL — start it with scripts/start.sh"
    exit 1
fi

log "== smoke (functional checks) =="
python3 "$REPO_ROOT/eval/smoke.py" 2>&1 | tee "$OUT/smoke.log" || true

log ""
log "== bench (single stream: TTFT + decode) =="
python3 "$REPO_ROOT/eval/bench.py" --gen 192 --runs 3 2>&1 | tee "$OUT/bench.log"

log ""
log "== concurrency (${CLIENTS:-4} clients) =="
python3 "$REPO_ROOT/eval/concurrency.py" --clients "${CLIENTS:-4}" --gen 256 2>&1 \
    | tee "$OUT/concurrency.log"

if [ "${NEEDLE:-0}" = "1" ]; then
    log ""
    log "== needle retrieval =="
    python3 "$REPO_ROOT/eval/needle.py" --tokens "${NEEDLE_TOKENS:-32768}" 2>&1 \
        | tee "$OUT/needle.log" || true
fi

log ""
log "results written to $OUT"
