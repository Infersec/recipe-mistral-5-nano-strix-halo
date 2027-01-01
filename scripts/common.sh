#!/bin/bash
# common.sh — shared settings for the Strix Halo Mistral 5 Nano (NemoChonk) vLLM recipe.
# Sourced by every other script. Everything can be overridden from the environment.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Almost everything the recipe builds lives under NEMO_HOME — logs, HF cache
# and the Inductor compile cache; the default is a gitignored `runtime/`
# directory inside this repo. NEMO_HOME itself is resolved after
# is_ram_backed() is defined below: when the repo is RAM-backed (e.g. the
# Infersec conduit clones into /tmp, which systemd-tmpfiles wipes after ~10
# days) it relocates to a persistent root, so the compile cache survives the
# wipe — losing it turns a ~2 min warm start into a 15-40 min cold compile,
# and takes the logs and stamps with it. Set NEMO_HOME to override.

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
MODEL_STEM=NemoChonk-Nano-95B-A7B-Preview
SERVED_NAME=${SERVED_NAME:-nemochonk-nano}
# The host MODEL_DIR is mounted at this path inside the container.
MODEL_MOUNT=${MODEL_MOUNT:-/models}

# --- where the ~59 GiB checkpoint lives ---------------------------------------
# It MUST be on a disk-backed filesystem. Strix Halo has no dedicated VRAM:
# the GPU's memory (GTT) is the same physical DRAM the CPU uses, so a
# checkpoint on tmpfs (e.g. a repo cloned into /tmp) double-counts ~59 GiB.
# Together with the ~60 GiB the GPU pins for the model that exceeds the
# ~126 GiB of usable RAM, and the host OOM-killer SIGKILLs the engine during
# startup (observed: "Failed core proc(s): {'EngineCore': -9}" right after
# torch.compile, with the allocator still reporting ~47 GiB "free" GTT).
#
# Default: $NEMO_HOME/models — NEMO_HOME already relocates off RAM-backed
# repos (see above), so this is normally persistent; if an explicit NEMO_HOME
# is itself RAM-backed, the first disk-backed candidate below wins for the
# weights. Set MODEL_DIR to override; prepare.sh/start.sh refuse RAM-backed
# overrides either way.

fs_type_of() {   # fs type of $1 (nearest existing ancestor if not created yet)
    local p=${1:-/}
    while [ -n "$p" ] && [ ! -e "$p" ]; do p=${p%/*}; done
    stat -f -c %T "${p:-/}" 2>/dev/null || echo unknown
}
is_ram_backed() { case "$(fs_type_of "$1")" in tmpfs|ramfs) return 0 ;; *) return 1 ;; esac; }

# --- NEMO_HOME resolution (see the top of the file) ---------------------------
# The relocated root keeps the in-repo shape (logs/, hf-cache/, models/),
# so MODEL_DIR = $NEMO_HOME/models lands on the same path the old
# MODEL_DIR-only relocation used — existing verified checkpoints carry over
# without a re-download or migration.
if [ -z "${NEMO_HOME:-}" ]; then
    NEMO_HOME=$REPO_ROOT/runtime
    if is_ram_backed "$NEMO_HOME"; then
        for cand in "${HOME:-/root}/.local/share/nemochonk" "/var/tmp/nemochonk"; do
            if mkdir -p "$cand" 2>/dev/null && ! is_ram_backed "$cand"; then
                NEMO_HOME=$cand
                break
            fi
        done
    fi
fi
LOG_DIR=${LOG_DIR:-$NEMO_HOME/logs}
HF_CACHE=${HF_CACHE:-$NEMO_HOME/hf-cache}

WEIGHTS_DISK_ROOT=""
if [ -z "${MODEL_DIR:-}" ] && is_ram_backed "$NEMO_HOME"; then
    for cand in "${HOME:-/root}/.local/share/nemochonk" "/var/tmp/nemochonk"; do
        if mkdir -p "$cand" 2>/dev/null && ! is_ram_backed "$cand"; then
            free_kb=$(df -P -k "$cand" 2>/dev/null | tail -1 | awk '{print $4}' || true)
            if [ "${free_kb:-0}" -ge $((70 * 1024 * 1024)) ]; then
                WEIGHTS_DISK_ROOT=$cand
                break
            fi
        fi
    done
fi

if [ -n "${MODEL_DIR:-}" ]; then
    MODEL_DIR_SOURCE="env"        # explicit override — used as given (guards still apply)
elif [ -n "$WEIGHTS_DISK_ROOT" ]; then
    MODEL_DIR_SOURCE="relocated"  # repo is RAM-backed → weights go to disk
    LEGACY_MODEL_DIR=${LEGACY_MODEL_DIR:-$NEMO_HOME/models/$MODEL_STEM}
    MODEL_DIR=$WEIGHTS_DISK_ROOT/models/$MODEL_STEM
else
    # shellcheck disable=SC2034  # consumed by prepare.sh/start.sh, which source this
    MODEL_DIR_SOURCE="repo"       # default: inside NEMO_HOME
    MODEL_DIR=$NEMO_HOME/models/$MODEL_STEM
fi

# ---------------------------------------------------------------------------
# Serving (all forwarded to `vllm serve`)
# ---------------------------------------------------------------------------
PORT=${PORT:-8000}

# Context. The model's native window is 1M tokens; the KV pool (~3.6M
# tokens with the default GTT/GMU, see the startup log's "GPU KV cache
# size") holds a full 1M-token sequence with ~3x headroom, so serve the
# full window — this matches the context length the Infersec endpoint
# advertises for the model. Lower CTX to trade depth for concurrency:
# at 131072 the same pool gives ~28x. See prepare.sh --apply-gtt for GTT
# tuning.
CTX=${CTX:-1048576}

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

# torch.compile (mode 3) + PIECEWISE decode graphs. PIECEWISE was required
# on gfx1151 because the indexer's MQA logits ran the PyTorch fallback,
# which syncs to host per sequence — illegal inside a FULL graph capture
# (hipErrorStreamCaptureUnsupported, serve_20261220_145407.log). Hunk 7
# (2027-01-01) routes those logits to the sync-free Triton reader, which
# makes FULL capture theoretically legal again, but PIECEWISE stays the
# default: it is the validated configuration. PIECEWISE captures the
# compiled pieces and runs the indexer/attention splitting-ops eagerly
# between them; the MTP drafter falls back to eager. GRAPHS=0 disables
# graphs entirely (torch.compile stays on). COMPILATION=0 falls back to
# fully eager.
COMPILATION=${COMPILATION:-1}
GRAPHS=${GRAPHS:-1}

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
