#!/bin/bash
# common.sh — shared settings for the Strix Halo Mistral 5 Nano (NemoChonk) vLLM recipe.
# Sourced by every other script. Everything can be overridden from the environment.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Everything the recipe downloads or builds lives under NEMO_HOME (default: a
# gitignored `runtime/` directory inside this repo).
NEMO_HOME=${NEMO_HOME:-$REPO_ROOT/runtime}
MODEL_DIR=${MODEL_DIR:-$NEMO_HOME/models/NemoChonk-Nano-95B-A7B-Preview}
LOG_DIR=${LOG_DIR:-$NEMO_HOME/logs}
HF_CACHE=${HF_CACHE:-$NEMO_HOME/hf-cache}

# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------
CONTAINER_NAME=${CONTAINER_NAME:-nemochonk}
IMAGE_NAME=${IMAGE_NAME:-nemochonk-vllm:local}
BASE_IMAGE=${BASE_IMAGE:-vllm/vllm-openai-rocm:nightly}

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_REPO=${MODEL_REPO:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
SERVED_NAME=${SERVED_NAME:-nemochonk-nano}
# The host MODEL_DIR is mounted at this path inside the container.
MODEL_MOUNT=${MODEL_MOUNT:-/models}

# ---------------------------------------------------------------------------
# Serving (all forwarded to `vllm serve`)
# ---------------------------------------------------------------------------
PORT=${PORT:-8000}

# Context. 131072 matches the validated ROCm config; the KV pool is sized
# from whatever GTT is left after the weights, so 262144+ also works once
# GTT is raised (see scripts/prepare.sh --apply-gtt).
CTX=${CTX:-131072}

# Fraction of visible GPU memory (GTT) vLLM may use. Weights are ~59 GiB, so
# the default ~64 GiB GTT of an un-tuned host does not fit — the GTT raise
# is a hard prerequisite.
GMU=${GMU:-0.85}

# Continuous batching: max concurrent sequences in a decode batch. This is
# the parallelism knob — vLLM batches all running requests into one step.
MAXSEQS=${MAXSEQS:-16}

# MTP speculative decoding with the checkpoint's own draft layer (3 tokens,
# as validated on the ROCm path). Set MTP=0 to disable.
MTP=${MTP:-1}
MTP_TOKENS=${MTP_TOKENS:-3}

# torch.compile (mode 3) + FULL_DECODE_ONLY decode graphs: the 6.2x decode
# speedup of the ROCm port. COMPILATION=0 falls back to eager.
COMPILATION=${COMPILATION:-1}

# Seconds to wait for /health. First start = 63 GB load + Inductor compile of
# the 72-layer backbone; expect 15-40 minutes on the first run, ~5 after the
# compile cache is warm (the cache persists in $NEMO_HOME).
WAIT=${WAIT:-2700}

# Optional API key for the OpenAI endpoint.
API_KEY=${API_KEY:-}

# GTT floor for refusing to start (weights ~59 GiB). Override only on hosts
# that genuinely have less and you know why (e.g. testing).
GTT_MIN_GIB=${GTT_MIN_GIB:-72}

# Kernel boot arguments applied by `scripts/prepare.sh --apply-gtt`:
# ~124 GiB GTT on a 128 GiB Strix Halo (community-validated values).
GTT_MB=${GTT_MB:-126976}          # amdgpu.gttsize, MiB
TTM_PAGES=${TTM_PAGES:-32505856}  # ttm.pages_limit, 4 KiB pages
GTT_IOMMU_ARG=${GTT_IOMMU_ARG:-amd_iommu=off}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ensure_dirs() {
    mkdir -p "$MODEL_DIR" "$LOG_DIR" "$HF_CACHE"
}

log()  { printf '%s\n' "$*"; }
warn() { printf '\033[33mWARN\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31mERROR\033[0m %s\n' "$*" >&2; exit 1; }

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "required command '$1' not found in PATH"
}

human_bytes() {
    local b=${1:-0} mib=$((1024 * 1024)) gib=$((1024 * 1024 * 1024))
    if [ "$b" -ge "$gib" ]; then awk -v b="$b" -v g="$gib" 'BEGIN { printf "%.1f GiB", b / g }'
    elif [ "$b" -ge "$mib" ]; then awk -v b="$b" -v m="$mib" 'BEGIN { printf "%.1f MiB", b / m }'
    else printf '%d B' "$b"; fi
}

health_ok() {
    curl -sf -m 3 "http://localhost:$PORT/health" >/dev/null 2>&1
}

container_running() {
    [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" = "true" ]
}

container_exists() {
    docker inspect "$CONTAINER_NAME" >/dev/null 2>&1
}

gtt_total() {
    local f v=0
    for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
        [ -r "$f" ] || continue
        v=$(cat "$f"); [ "$v" -gt "${2:-0}" ] 2>/dev/null && echo "$v" && return 0
    done
    echo "$v"
}
