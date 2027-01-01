#!/bin/bash
# start.sh — start NemoChonk Nano as a vLLM OpenAI server on :$PORT.
#
# Clean by construction: the container is `docker run -d --rm` (auto-removed
# on stop), start.sh removes any stale container with the name first, waits
# for /health, and on failure (or timeout) removes the container before
# exiting — nothing dangles, ever.
#
# Env overrides (see scripts/common.sh): PORT CTX GMU MAXSEQS MTP MTP_TOKENS
#   COMPILATION GRAPHS WAIT API_KEY SERVED_NAME CONTAINER_NAME IMAGE_NAME MODEL_DIR
#
# Extra `vllm serve` flags can be passed after `--`:
#   ./scripts/start.sh -- --enforce-eager
# Some callers invoke this script as `sh scripts/<name>.sh` (dash), which
# bypasses the shebang — dash rejects BASH_SOURCE / `source` / arrays.
# Re-exec under bash before any bashism runs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi

set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_dirs

# --- preflight ---------------------------------------------------------------
require_cmd docker

docker image inspect "$IMAGE_NAME" >/dev/null 2>&1 \
    || die "image $IMAGE_NAME not built — run scripts/prepare.sh first"

[ -f "$MODEL_DIR/params.json" ] && [ -f "$MODEL_DIR/tekken.json" ] \
    || die "checkpoint incomplete in $MODEL_DIR — run scripts/prepare.sh first"

# --- already running? (start.sh doubles as the status view) ---------------------
if health_ok; then
    if container_running; then
        log "already running: container '$CONTAINER_NAME' on :$PORT"
        models=$(curl -sf -m 3 "http://localhost:$PORT/v1/models" 2>/dev/null \
            | python3 -c 'import json,sys; print(", ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null || true)
        [ -n "$models" ] && log "models:    $models"
        gtt=$(gtt_total)
        [ "$gtt" -gt 0 ] && log "gtt:       $(human_bytes "$gtt")"
        cur_log=$(cat "$NEMO_HOME/current_log" 2>/dev/null || echo "$LOG_DIR/serve_latest.log")
        log "log:       $cur_log (tail:)"
        tail -n 8 "$cur_log" 2>/dev/null | sed 's/^/    /' || true
        log ""
        log "try it:    curl http://localhost:$PORT/v1/models"
        log "stop:      scripts/stop.sh"
        exit 0
    fi
    die "something else is serving on :$PORT (not container '$CONTAINER_NAME') — stop it manually."
fi
if container_exists; then
    log "container '$CONTAINER_NAME' exists but is not healthy yet."
    log "If it is still starting (first start: ~63 GB load + torch.compile, up to ~30 min),"
    log "give it time; otherwise stop it and try again. Last 15 log lines:"
    cur_log=$(cat "$NEMO_HOME/current_log" 2>/dev/null || echo "$LOG_DIR/serve_latest.log")
    tail -n 15 "$cur_log" 2>/dev/null | sed 's/^/    /' || true
    log ""
    die "stop it with: scripts/stop.sh"
fi

# GTT check: weights are ~59 GiB; vLLM sizes everything else from GMU * GTT.
gtt=$(gtt_total)
if [ "$gtt" -gt 0 ] && [ "$gtt" -lt $((GTT_MIN_GIB * 1024 * 1024 * 1024)) ]; then
    die "GPU sees only $(human_bytes "$gtt") of memory (GTT). The MXFP4/MXFP8 weights
alone need ~59 GiB. Raise GTT to ~124 GiB: scripts/prepare.sh --apply-gtt (then reboot)."
fi

# Weights must be disk-backed: GTT is the same physical DRAM as CPU RAM on
# this APU. A tmpfs checkpoint double-counts ~59 GiB — the GPU pins ~60 GiB
# for the model, the tmpfs copy holds ~59 GiB, and the host OOM-killer
# SIGKILLs the engine mid-startup (observed: EngineCore -9 right after
# torch.compile, with the allocator still reporting tens of GiB "free" GTT).
if is_ram_backed "$MODEL_DIR"; then
    die "weights are on a RAM-backed filesystem ($(fs_type_of "$MODEL_DIR")): $MODEL_DIR

GTT and CPU RAM are the same DRAM on Strix Halo: serving the ~59 GiB
checkpoint from tmpfs plus the ~60 GiB the GPU pins for the model exceeds
physical RAM, and the engine is OOM-killed during startup. Put the weights
on disk:

  MODEL_DIR=/path/on/disk scripts/prepare.sh

or unset MODEL_DIR and let the recipe pick a disk-backed default
(~/.local/share/nemochonk or /var/tmp/nemochonk when the repo is on tmpfs)."
fi

# vLLM pins up to GMU * GTT of the same DRAM the host uses — sanity-check
# that the host can actually back it before a multi-minute load.
if [ "$gtt" -gt 0 ]; then
    avail_ram_kb=$(awk '/^MemAvailable/ {print $2}' /proc/meminfo)
    need_ram_kb=$(awk -v g="$gtt" -v m="$GMU" 'BEGIN { printf "%.0f", g * m / 1024 }')
    if [ "${avail_ram_kb:-0}" -lt "$need_ram_kb" ]; then
        warn "only $((avail_ram_kb / 1024 / 1024)) GiB RAM available, but vLLM may pin up to $((need_ram_kb / 1024 / 1024)) GiB (GMU=$GMU of $(human_bytes "$gtt") GTT)."
        warn "Free RAM (tmpfs usage? other big processes?) or lower GMU — otherwise the engine will be OOM-killed mid-startup."
    fi
fi

# --- build the vllm serve command ---------------------------------------------
# (the image ENTRYPOINT is already `vllm serve` — pass only its arguments)
ARGS=(
    "$MODEL_MOUNT"
    --tokenizer-mode mistral --config-format mistral --load-format mistral
    --served-model-name "$SERVED_NAME"
    --host 0.0.0.0 --port "$PORT"
    --max-model-len "$CTX"
    --gpu-memory-utilization "$GMU"
    --max-num-seqs "$MAXSEQS"
    --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
)

if [ "$MTP" = "1" ]; then
    ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}")
fi
if [ "$COMPILATION" = "1" ]; then
    # torch.compile (mode 3) over the backbone as on the validated ROCm path
    # (vllm#75856), but PIECEWISE decode graphs instead of the PR's
    # FULL_DECODE_ONLY. gfx1151 has no graph-safe MQA-logits kernel for the
    # DSA indexer (AITER stays off — 4 heads; see Dockerfile), so the
    # PyTorch fallback's per-sequence host sync would abort a FULL capture
    # with hipErrorStreamCaptureUnsupported. PIECEWISE keeps the indexer /
    # attention ops (they are splitting_ops) eager between captured pieces;
    # the MTP drafter falls back to eager. Capture sizes cover decode batches.
    sizes="1"
    s=2
    while [ "$s" -le "$MAXSEQS" ]; do sizes="$sizes,$s"; s=$((s * 2)); done
    graph_mode="PIECEWISE"; [ "$GRAPHS" = "1" ] || graph_mode="NONE"
    ARGS+=(--compilation-config "{\"mode\":3,\"cudagraph_mode\":\"$graph_mode\",\"cudagraph_capture_sizes\":[$sizes]}")
else
    # COMPILATION=0 must actually go eager: merely omitting the compilation
    # config lets vLLM default to FULL graph capture, which dies at startup
    # on this APU (hipErrorStreamCaptureUnsupported in the indexer fallback).
    ARGS+=(--enforce-eager)
fi
[ -n "$API_KEY" ] && ARGS+=(--api-key "$API_KEY")

if [ "$#" -gt 0 ]; then
    if [ "$1" = "--" ]; then shift; fi
    ARGS+=("$@")
fi

# --- launch ---------------------------------------------------------------------
log "image:     $IMAGE_NAME"
log "model:     $MODEL_DIR (mounted read-only at $MODEL_MOUNT)"
log "context:   $CTX tokens, max $MAXSEQS concurrent sequences"
log "mtp:       $([ "$MTP" = "1" ] && echo "draft-mtp depth $MTP_TOKENS" || echo off)   compile: $([ "$COMPILATION" = "1" ] && echo "mode 3 + $([ "$GRAPHS" = "1" ] && echo piecewise || echo no) graphs" || echo eager)"
log "endpoint:  http://localhost:$PORT  (model id: $SERVED_NAME)"

# GPU access groups: docker resolves --group-add names against the CONTAINER's
# /etc/group, which does not always have 'render'/'video'. Resolve the host
# GIDs of the device nodes and pass them numerically.
GPU_GIDS=()
for dev in /dev/kfd /dev/dri/renderD128; do
    [ -e "$dev" ] || continue
    gid=$(stat -c %g "$dev" 2>/dev/null) || continue
    case " ${GPU_GIDS[*]:-} " in *" $gid "*) ;; *) GPU_GIDS+=("$gid") ;; esac
done
[ "${#GPU_GIDS[@]}" -ge 1 ] || die "no /dev/kfd or /dev/dri/renderD128 — is this an AMD GPU host?"

DOCKER_RUN_ARGS=(
    --device /dev/kfd
    --device /dev/dri
    --network host
    --ipc host
    --cap-add SYS_PTRACE
    --security-opt seccomp=unconfined
)
for g in "${GPU_GIDS[@]}"; do DOCKER_RUN_ARGS+=(--group-add "$g"); done

LOG="$LOG_DIR/serve_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$LOG" "$LOG_DIR/serve_latest.log"
echo "$LOG" > "$NEMO_HOME/current_log"

docker run -d --rm \
    --name "$CONTAINER_NAME" \
    "${DOCKER_RUN_ARGS[@]}" \
    -v "$MODEL_DIR":"$MODEL_MOUNT":ro \
    -v "$NEMO_HOME":/work \
    -e HF_HOME=/work/hf \
    -e VLLM_CACHE_ROOT=/work/cache/vllm \
    -e TORCHINDUCTOR_CACHE_DIR=/work/cache/inductor \
    -e TRITON_CACHE_DIR=/work/cache/triton \
    "$IMAGE_NAME" \
    "${ARGS[@]}" >/dev/null

log "container: $CONTAINER_NAME started; waiting for /health"
log "           (first start: ~63 GB load + torch.compile — up to ~30 min; warm cache: minutes)"

elapsed=0
interval=10
while [ "$elapsed" -lt "$WAIT" ]; do
    # Keep a host-side copy of the log: the container is --rm, so its log
    # store disappears with it (which can race the failure handler below).
    # Only replace the capture when docker logs succeeds — after death it
    # would otherwise clobber the last good log with an error message.
    if docker logs "$CONTAINER_NAME" > "$LOG.tmp" 2>&1; then
        mv -f "$LOG.tmp" "$LOG"
    else
        rm -f "$LOG.tmp"
    fi
    if health_ok; then
        log ""
        log "ready on :$PORT after ${elapsed}s"
        log "try it:"
        log "  curl http://localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"
        log "    \"model\": \"$SERVED_NAME\","
        log "    \"messages\": [{\"role\": \"user\", \"content\": \"How many primes are there below 100?\"}],"
        log "    \"reasoning_effort\": \"low\", \"temperature\": 1.0, \"top_p\": 1.0, \"min_p\": 0.005}'"
        log ""
        log "concurrency check:  python3 eval/concurrency.py --clients 4"
        log "stop with:         scripts/stop.sh"
        exit 0
    fi
    state=$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || echo gone)
    if [ "$state" != "running" ]; then
        log ""
        log "container died during startup ($state) — last 60 log lines:"
        tail -n 60 "$LOG" 2>/dev/null || true
        docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
        die "start failed (full log: $LOG)"
    fi
    sleep "$interval"
    elapsed=$((elapsed + interval))
done

log "not ready after ${WAIT}s — last 40 log lines:"
tail -n 40 "$LOG" 2>/dev/null || true
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
die "startup timed out; inspect $LOG, then retry (or raise WAIT=…)"
