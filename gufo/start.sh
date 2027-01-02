#!/bin/bash
# start.sh — serve NemoChonk Nano via Gufo (GGML / ROCm HIP) on the Strix Halo.
#
# Knobs (environment):
#   SESSIONS   concurrent request sessions, 1-8 (default 4; the recipe's
#              multi-session patch lifts upstream's hard single session)
#   GUFO_CTX   per-session context length, <= 262144 (default 131072)
#   GUFO_PORT  OpenAI endpoint port (default 8732; vLLM owns :8000)
#   MTP        1 = MTP depth-3 speculative decoding (default), 0 = off
#
# The engine exposes an OpenAI-compatible /v1 API (chat completions, vision
# via image_url) — same surface the conduit already speaks.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=../scripts/common.sh
source "$REPO_ROOT/scripts/common.sh"

GUFO_HOME=${GUFO_HOME:-$NEMO_HOME/gufo}
SESSIONS=${SESSIONS:-4}
GUFO_CTX=${GUFO_CTX:-131072}
GUFO_PORT=${GUFO_PORT:-8732}
MTP=${MTP:-1}

[ -x "$GUFO_HOME/run-gufo.sh" ] || die "Gufo is not prepared — run gufo/prepare.sh first"
[ "$SESSIONS" -ge 1 ] && [ "$SESSIONS" -le 8 ] || die "SESSIONS must be 1-8 (multi-session patch limit)"
[ "$GUFO_CTX" -le 262144 ] || die "GUFO_CTX must be <= 262144 (upstream engine cap)"

health_ok() { curl -sf -m 3 "http://localhost:$GUFO_PORT/v1/models" >/dev/null 2>&1; }

if health_ok; then
    warn "a Gufo server already answers on :$GUFO_PORT"
    log "$(gufo_status 2>/dev/null || true)"
    exit 0
fi

# The vLLM engine and Gufo cannot share the GPU (each pins ~60-95 GiB GTT).
if curl -sf -m 3 "http://localhost:$PORT/health" >/dev/null 2>&1; then
    die "the vLLM server is still running on :$PORT — run scripts/stop.sh first (the two engines cannot share the GPU)"
fi

log "starting gufo: sessions=$SESSIONS ctx=$GUFO_CTX port=$GUFO_PORT mtp=$MTP"
( cd "$GUFO_HOME" && SESSIONS="$SESSIONS" GUFO_CTX="$GUFO_CTX" GUFO_PORT="$GUFO_PORT" MTP="$MTP" \
    nohup ./run-gufo.sh > serve.log 2>&1 & )

# Model load: ~8 min cold (first load after boot), ~70 s warm (page cache).
for i in $(seq 1 60); do
    sleep 10
    if health_ok; then
        log "ready on :$GUFO_PORT after ~$((i*10))s"
        log "  models: $(curl -s -m 5 "http://localhost:$GUFO_PORT/v1/models" | head -c 240)"
        log "  log:    $GUFO_HOME/serve.log"
        exit 0
    fi
    [ $((i % 6)) -eq 0 ] && log "  loading ($((i*10))s): $(tail -1 "$GUFO_HOME/serve.log" 2>/dev/null | cut -c1-100)"
done
die "gufo did not become ready within 10 minutes — check $GUFO_HOME/serve.log"
