#!/bin/bash
# prepare.sh — one-time preparation for the NemoChonk Nano vLLM server.
#
#   scripts/prepare.sh               everything: host check, build the serving
#                                    image, download + verify the 63.3 GB
#                                    checkpoint from Hugging Face
#   scripts/prepare.sh --apply-gtt   additionally raise GTT to ~124 GiB via
#                                    kernel boot args (sudo; reboot after)
#   scripts/prepare.sh --force       rebuild the image even if it is up to date
#                                    (it also rebuilds automatically whenever
#                                    Dockerfile or patches/* change)
#
# Every step is idempotent — re-running skips what is already done.
#
# Env: BASE_IMAGE (default vllm/vllm-openai-rocm:nightly; pin with
#      vllm/vllm-openai-rocm@sha256:…), IMAGE_NAME, MODEL_DIR, MODEL_REPO,
#      NEMO_HOME, HF_TOKEN (public repo; token optional)
# Some callers invoke this script as `sh scripts/<name>.sh` (dash), which
# bypasses the shebang — dash rejects BASH_SOURCE / `source` / arrays.
# Re-exec under bash before any bashism runs.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi

set -euo pipefail
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ensure_dirs

APPLY_GTT=0
FORCE_IMAGE=0
for arg in "$@"; do
    case "$arg" in
        --apply-gtt) APPLY_GTT=1 ;;
        --force)     FORCE_IMAGE=1 ;;
        *) die "unknown option: $arg (expected --apply-gtt or --force)" ;;
    esac
done

ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
warn2(){ printf '  \033[33mWARN\033[0m  %s\n' "$*"; }
miss() { printf '  \033[31mMISS\033[0m  %s\n' "$*"; }

# =============================================================================
log "== 1/3 host check =="
# =============================================================================
gpu_name="unknown"
for d in /sys/class/drm/card*/device; do
    [ -f "$d/uevent" ] || continue
    grep -q '^DRIVER=amdgpu' "$d/uevent" 2>/dev/null || continue
    [ -f "$d/product_name" ] && gpu_name=$(cat "$d/product_name") && break
done
if [ "$gpu_name" = "unknown" ] && command -v lspci >/dev/null 2>&1; then
    gpu_name=$(lspci 2>/dev/null | grep -iE 'vga|3d|display' | grep -i 'amd' | head -1 | sed 's/.*: //' || true)
    [ -n "$gpu_name" ] || gpu_name="unknown"
fi
if echo "$gpu_name" | grep -qiE '8060S|Ryzen AI Max|gfx1151'; then
    ok "GPU: $gpu_name (Strix Halo class, gfx1151)"
else
    warn2 "GPU: '$gpu_name' — expected 'AMD Radeon 8060S' (Ryzen AI Max, gfx1151)."
    warn2 "       The vllm-openai-rocm image also supports gfx1150/1152, gfx1100/1101,"
    warn2 "       gfx1200/1201 and the Instinct families."
fi

ram_gib=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1024 / 1024 ))
[ "$ram_gib" -ge 120 ] && ok "RAM: ${ram_gib} GiB" \
                        || warn2 "RAM: ${ram_gib} GiB — the default checkpoint wants 128 GiB."

gtt_total=0
for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
    [ -r "$f" ] || continue
    v=$(cat "$f"); [ "$v" -gt "$gtt_total" ] && gtt_total=$v
done
gtt_low=0
if [ "$gtt_total" -ge $((GTT_MIN_GIB * 1024 * 1024 * 1024)) ]; then
    ok "GTT: $(human_bytes "$gtt_total") visible to the GPU (weights ~59 GiB fit)"
else
    gtt_low=1
    miss "GTT: $(human_bytes "$gtt_total") visible — the server will refuse to start."
    warn2 "      Fix once with: scripts/prepare.sh --apply-gtt  (sudo, then reboot)"
fi

if command -v docker >/dev/null 2>&1; then
    ok "docker: $(docker --version | cut -d, -f1)"
    docker info >/dev/null 2>&1 && ok "docker daemon reachable" \
        || warn2 "docker daemon not reachable (service running? user in the 'docker' group?)"
else
    miss "docker not installed — the server runs in the official ROCm container."
fi

render_group=$(stat -c '%G' /dev/dri/renderD128 2>/dev/null || echo '?')
kfd_group=$(stat -c '%G' /dev/kfd 2>/dev/null || echo '?')
my_groups=$(id -nG)
for grp in $(echo "$render_group $kfd_group" | tr ' ' '\n' | sort -u); do
    case "$grp" in ''|'?') continue;; esac
    if echo " $my_groups " | grep -q " $grp "; then
        ok "user '$USER' is in group '$grp' (GPU node accessible)"
    else
        miss "user '$USER' is NOT in group '$grp' — run: sudo usermod -aG $grp $USER  (then log out/in)"
    fi
done
[ -e /dev/kfd ] && ok "/dev/kfd present (compute)" || warn2 "/dev/kfd missing."

# Weights location: must be disk-backed (RAM-backed = OOM-killed server at
# startup; see common.sh). MODEL_DIR_SOURCE=relocated means common.sh already
# moved the default off a RAM-backed repo; env means the user chose it, and we
# hold explicit overrides to the same standard.
if [ "$MODEL_DIR_SOURCE" = "relocated" ]; then
    ok "weights: repo is on $(fs_type_of "$REPO_ROOT") (RAM-backed) — default moved to $MODEL_DIR"
elif [ "$NEMO_HOME" != "$REPO_ROOT/runtime" ]; then
    ok "runtime: repo is on $(fs_type_of "$REPO_ROOT") (RAM-backed) — NEMO_HOME moved to $NEMO_HOME (compile cache and logs survive /tmp wipes)"
    ok "weights: $MODEL_DIR"
else
    ok "weights: $MODEL_DIR"
fi
if is_ram_backed "$MODEL_DIR"; then
    miss "weights dir is RAM-backed ($(fs_type_of "$MODEL_DIR")): $MODEL_DIR"
    die "On Strix Halo the GPU's memory (GTT) is the same physical DRAM as CPU RAM:
a ~59 GiB tmpfs checkpoint plus the ~60 GiB the GPU pins for the model exceeds
physical RAM — the host OOM-killer SIGKILLs the engine during startup. Put the
checkpoint on a disk-backed path: set MODEL_DIR, or drop the override and let
the recipe choose (tried: ~/.local/share/nemochonk, /var/tmp/nemochonk)."
fi
free_gib=$(( $(df -P -k "$MODEL_DIR" | tail -1 | awk '{print $4}') / 1024 / 1024 ))
[ "$free_gib" -ge 70 ] && ok "Disk: ${free_gib} GiB free for the checkpoint at $MODEL_DIR (needs ~63.3 GB; the image needs ~39 GB more in docker's own storage)" \
                      || warn2 "Disk: only ${free_gib} GiB free at $MODEL_DIR (checkpoint 63.3 GB)."

# --- optional: raise GTT via kernel boot args ----------------------------------
if [ "$APPLY_GTT" -eq 1 ]; then
    log ""
    log "== raising GTT to ~124 GiB via GRUB =="
    [ -f /etc/default/grub ] || die "/etc/default/grub not found (non-GRUB bootloaders: add these kernel args yourself: amdgpu.gttsize=$GTT_MB ttm.pages_limit=$TTM_PAGES $GTT_IOMMU_ARG)"
    command -v sudo >/dev/null 2>&1 || die "sudo is required for the GRUB change"

    want="amdgpu.gttsize=$GTT_MB ttm.pages_limit=$TTM_PAGES $GTT_IOMMU_ARG"
    tmp=$(mktemp /tmp/grub.nemo.XXXXXX)
    cp /etc/default/grub "$tmp"
    changed=0
    for arg in $want; do
        if ! grep -q -- "$arg" "$tmp"; then
            if grep -q '^GRUB_CMDLINE_LINUX_DEFAULT=' "$tmp"; then
                sed -i "s|^GRUB_CMDLINE_LINUX_DEFAULT=\"\(.*\)\"|GRUB_CMDLINE_LINUX_DEFAULT=\"\1 $arg\"|" "$tmp"
            else
                printf 'GRUB_CMDLINE_LINUX_DEFAULT="%s"\n' "$arg" >> "$tmp"
            fi
            changed=1
        fi
    done
    if [ "$changed" -eq 0 ]; then
        log "GRUB already carries the GTT arguments; nothing to do."
        rm -f "$tmp"
    else
        sudo cp -a /etc/default/grub /etc/default/grub.bak-nemochonk
        sudo install -m 644 "$tmp" /etc/default/grub
        rm -f "$tmp"
        log "Updated /etc/default/grub (backup: /etc/default/grub.bak-nemochonk)."
        if command -v update-grub >/dev/null 2>&1; then
            sudo update-grub
        elif command -v grub2-mkconfig >/dev/null 2>&1; then
            sudo grub2-mkconfig -o /boot/grub2/grub.cfg
        else
            warn "Regenerate the GRUB config with your distro's tool, then reboot."
        fi
        gtt_low=0
        log "Reboot to activate: GTT will grow to ~124 GiB."
    fi
fi

# =============================================================================
log ""
log "== 2/3 serving image ($IMAGE_NAME) =="
# =============================================================================
# The image bakes this repo's patches, so an existence check is not enough:
# a patch change must rebuild, or a fix silently never deploys (the 2027-01-01
# hunk-7 routing change would have needed a manual --force forever). Stamp the
# image with a hash of the build inputs (Dockerfile + patches/*) and rebuild
# whenever it changes; --force always rebuilds.
RECIPE_INPUTS_HASH=$( { cat "$REPO_ROOT/Dockerfile"; cat "$REPO_ROOT"/patches/* 2>/dev/null || true; } | sha256sum | cut -c1-16 )
baked_inputs=$(docker image inspect "$IMAGE_NAME" --format '{{index .Config.Labels "recipe.inputs"}}' 2>/dev/null || true)
image_present=0
if docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then image_present=1; fi

if [ "$image_present" -eq 1 ] && [ "$FORCE_IMAGE" -ne 1 ] && [ "$baked_inputs" = "$RECIPE_INPUTS_HASH" ]; then
    ok "image already built and up to date (recipe inputs $RECIPE_INPUTS_HASH)"
else
    if [ "$image_present" -eq 1 ] && [ "$FORCE_IMAGE" -ne 1 ]; then
        log "  recipe inputs changed (image has '${baked_inputs:-no stamp}', repo has '$RECIPE_INPUTS_HASH') — rebuilding"
    fi
    require_cmd docker
    log "  pulling base image (~39 GB, one-time): $BASE_IMAGE"
    docker pull "$BASE_IMAGE"
    digest=$(docker inspect -f '{{index .RepoDigests 0}}' "$BASE_IMAGE" 2>/dev/null || echo "$BASE_IMAGE")
    log "  base: $digest"
    log "  building (applies the Mistral 5 ROCm patch; fails loudly on drift)..."
    docker build --label "recipe.inputs=$RECIPE_INPUTS_HASH" --build-arg VLLM_IMAGE="$BASE_IMAGE" -t "$IMAGE_NAME" "$REPO_ROOT"
    log "  verifying..."
    docker run --rm --entrypoint python "$IMAGE_NAME" - <<'PY' >/dev/null
import vllm
import mistral_common  # tokenizer-mode mistral
import vllm.model_executor.layers.sparse_attn_indexer  # import-safe without a GPU
# (GPU-dependent modules cannot be imported here; verify the patch by text)
import pathlib
root = pathlib.Path(vllm.__file__).parent
rocm = (root / "platforms" / "rocm.py").read_text()
idx = (root / "models" / "mistral" / "mistral5" / "nvidia" / "indexer.py").read_text()
assert '"mistral5"' in rocm, "mistral5 not registered on ROCm"
assert "is_cuda_alike" in idx, "indexer not enabled on ROCm"
print(f"vLLM {vllm.__version__}: Mistral 5 ROCm path enabled, mistral_common OK")
PY
    echo "$digest" > "$NEMO_HOME/base-image.txt"
    ok "image built and verified"
fi

# =============================================================================
log ""
log "== 3/3 checkpoint ($MODEL_REPO, ~63.3 GB → $MODEL_DIR) =="
# =============================================================================
FILES=(
    consolidated-00001-of-00004.safetensors
    consolidated-00002-of-00004.safetensors
    consolidated-00003-of-00004.safetensors
    consolidated-00004-of-00004.safetensors
    consolidated.safetensors.index.json
    params.json
    tekken.json
)

verified_stamp() {   # manifest hash + size/mtime of every expected file in $1
    local d=$1 manifest_sha
    local -a files=(params.json tekken.json)
    manifest_sha=$(sha256sum "$REPO_ROOT/scripts/weights.sha256" | cut -d" " -f1)
    while read -r sha name; do
        case "$sha" in ""|"#"*) continue ;; esac
        files+=("$name")
    done < "$REPO_ROOT/scripts/weights.sha256"
    echo "$manifest_sha"
    (cd "$d" && stat -c "%s %Y %n" "${files[@]}" 2>/dev/null)
}
verify_weights_at() {   # → 0 if all files present + hashes ok in dir $1
    local d=$1
    [ -f "$d/params.json" ] || return 1
    [ -f "$d/tekken.json" ] || return 1
    # Fast path: the .verified stamp (written after the last successful full
    # verification) proves nothing changed since — skip re-hashing 59 GiB.
    if [ -f "$d/.verified" ] && [ "$(verified_stamp "$d")" = "$(cat "$d/.verified" 2>/dev/null)" ]; then
        return 0
    fi
    local failed=0 sha name
    while read -r sha name; do
        case "$sha" in ""|"#"*) continue ;; esac   # blank / comment lines
        [ -f "$d/$name" ] || { failed=1; continue; }
        echo "$sha  $d/$name" | sha256sum -c --status >/dev/null 2>&1 || failed=1
    done < "$REPO_ROOT/scripts/weights.sha256"
    if [ "$failed" = "0" ]; then
        verified_stamp "$d" > "$d/.verified" 2>/dev/null || true
    fi
    return "$failed"
}
verify_weights() { verify_weights_at "$MODEL_DIR"; }

# Older layouts kept the checkpoint inside the repo. If the weights default
# was relocated off a RAM-backed repo (see common.sh), carry an existing
# verified checkpoint over instead of re-downloading 63.3 GB.
relocate_legacy_checkpoint() {
    [ -n "${LEGACY_MODEL_DIR:-}" ] || return 1
    [ "$LEGACY_MODEL_DIR" != "$MODEL_DIR" ] || return 1
    verify_weights_at "$LEGACY_MODEL_DIR" 2>/dev/null || return 1
    log "  verified checkpoint found at $LEGACY_MODEL_DIR — moving it to $MODEL_DIR"
    log "  (cross-filesystem move: ~59 GiB copy, a few minutes; no re-download)"
    mkdir -p "$(dirname "$MODEL_DIR")"
    mv -T "$LEGACY_MODEL_DIR" "$MODEL_DIR" || return 1
    rmdir "$(dirname "$LEGACY_MODEL_DIR")" 2>/dev/null || true
    verify_weights || die "checkpoint damaged in transit — delete $MODEL_DIR and re-run scripts/prepare.sh"
    return 0
}

if verify_weights; then
    ok "checkpoint already present and verified at $MODEL_DIR"
elif relocate_legacy_checkpoint; then
    ok "checkpoint relocated and verified at $MODEL_DIR"
else
    # Any unverified leftovers from the legacy (possibly RAM-backed) location
    # would keep double-counting DRAM while serving — drop them.
    if [ -n "${LEGACY_MODEL_DIR:-}" ] && [ -e "$LEGACY_MODEL_DIR" ]; then
        warn "removing unverified checkpoint remains at $LEGACY_MODEL_DIR (RAM-backed)"
        rm -rf "$LEGACY_MODEL_DIR"
    fi
    log "  downloading into $MODEL_DIR ..."
    # downloader: hf CLI (auto-installed into a private venv) or curl
    HF_BIN=""
    if command -v hf >/dev/null 2>&1; then
        HF_BIN=$(command -v hf)
    elif [ -x "$NEMO_HOME/hf-venv/bin/hf" ]; then
        HF_BIN="$NEMO_HOME/hf-venv/bin/hf"
    elif command -v uv >/dev/null 2>&1; then
        log "  creating a small venv with the 'hf' CLI (huggingface_hub)"
        uv venv --python 3.12 "$NEMO_HOME/hf-venv" >/dev/null
        uv pip install --python "$NEMO_HOME/hf-venv/bin/python" \
            'huggingface_hub[cli,hf_xet]' >/dev/null
        HF_BIN="$NEMO_HOME/hf-venv/bin/hf"
    elif command -v python3 >/dev/null 2>&1; then
        log "  creating a small venv with the 'hf' CLI (huggingface_hub)"
        python3 -m venv "$NEMO_HOME/hf-venv" >/dev/null 2>&1 || true
        if [ -x "$NEMO_HOME/hf-venv/bin/pip" ]; then
            "$NEMO_HOME/hf-venv/bin/pip" install --quiet 'huggingface_hub[cli,hf_xet]' >/dev/null
            HF_BIN="$NEMO_HOME/hf-venv/bin/hf"
        fi
    fi
    if [ -n "$HF_BIN" ]; then
        for f in "${FILES[@]}"; do
            log "    $f"
            "$HF_BIN" download "$MODEL_REPO" "$f" --local-dir "$MODEL_DIR" \
                ${HF_TOKEN:+--token "$HF_TOKEN"}
        done
    else
        warn "no 'hf' CLI available — curl fallback (no resume metadata, slower)."
        require_cmd curl
        for f in "${FILES[@]}"; do
            log "    $f"
            curl -fL --retry 5 --retry-delay 5 -C - -o "$MODEL_DIR/$f" \
                "https://huggingface.co/$MODEL_REPO/resolve/main/$f"
        done
    fi

    log "  verifying sha256 against scripts/weights.sha256 ..."
    verify_failed=0
    while read -r sha name; do
        case "$sha" in ""|"#"*) continue ;; esac   # blank / comment lines
        if [ -f "$MODEL_DIR/$name" ]; then
            if echo "$sha  $MODEL_DIR/$name" | sha256sum -c --status >/dev/null 2>&1; then
                log "    ok       $name"
            else
                warn "sha256 MISMATCH for $name — delete it and re-run scripts/prepare.sh"
                verify_failed=1
            fi
        fi
    done < "$REPO_ROOT/scripts/weights.sha256"
    for f in "${FILES[@]}"; do
        [ -f "$MODEL_DIR/$f" ] || { warn "missing: $MODEL_DIR/$f"; verify_failed=1; }
    done
    [ "$verify_failed" = "0" ] || die "verification failed"
    ok "checkpoint downloaded and verified"
    verified_stamp "$MODEL_DIR" > "$MODEL_DIR/.verified" 2>/dev/null || true
fi

# huggingface_hub download scratch (xet chunks / resume metadata) inside the
# local dir is dead weight once the hashes check out — remove it so the
# checkpoint footprint stays a single verified copy.
rm -rf "$MODEL_DIR/.cache"

# =============================================================================
log ""
log "== ready =="
if [ "$gtt_low" = "1" ]; then
    miss "GTT is still too small — run: scripts/prepare.sh --apply-gtt  (sudo, then reboot)"
fi
log "start the server:  scripts/start.sh"
log "stop it:           scripts/stop.sh"
