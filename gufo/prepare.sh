#!/bin/bash
# prepare.sh — one-time setup of the Gufo (GGML / ROCm HIP) alternative engine
# for NemoChonk Nano on Strix Halo (gfx1151).
#
# Everything is user-scoped under GUFO_HOME (default: the persistent
# $NEMO_HOME/gufo): the ROCm 10.2 SDK arrives from AMD's pip index inside a
# venv, ICU/opus/nlohmann headers are extracted from downloaded .debs, and
# Rust comes via rustup. No system packages are installed and nothing needs
# sudo. The model GGUFs are converted from the checkpoint the vLLM recipe
# already downloaded (MODEL_DIR), so there is no large download.
#
# Idempotent: every stage checks its outputs and skips when present.
#
# Pinned upstreams (see gufo/README.md):
#   fakerybakery/llama.cpp @ f5881805dfc627e110bec0ace485bb3abc010efb
#   gufo-org/gufo          @ 4b866ba6c57a04895e23dd10a449fb7618edc2fb
#   boomskats/gufochonk    @ 928944dd158fa3ca5ac26203b2d3d8476f117d53
#   ROCm SDK 10.2.0        @ https://stable.repo.amd.com/rocm/whl-next/
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
# shellcheck source=../scripts/common.sh
source "$REPO_ROOT/scripts/common.sh"   # MODEL_DIR (checkpoint), NEMO_HOME, log/warn/die

GUFO_HOME=${GUFO_HOME:-$NEMO_HOME/gufo}
AMD_INDEX=https://stable.repo.amd.com/rocm/whl-next/
LLAMA_REV=f5881805dfc627e110bec0ace485bb3abc010efb
GUFO_REV=4b866ba6c57a04895e23dd10a449fb7618edc2fb
CHONK_REV=928944dd158fa3ca5ac26203b2d3d8476f117d53
NPROC=$(nproc)

ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
need() { printf '  \033[33mMISS\033[0m  %s\n' "$*"; }

log "gufo home: $GUFO_HOME"
log "checkpoint: $MODEL_DIR"
[ -f "$MODEL_DIR/consolidated.safetensors.index.json" ] || die "checkpoint not found at $MODEL_DIR — run scripts/prepare.sh first"
mkdir -p "$GUFO_HOME"

require_cmd curl
require_cmd git
require_cmd cmake
require_cmd python3
free_gib=$(df -P -k "$GUFO_HOME" | tail -1 | awk '{print int($4/1048576)}')
[ "$free_gib" -ge 130 ] && ok "Disk: ${free_gib} GiB free (needs ~130: 59 models + 7 SDK + builds)" \
    || warn "Disk: only ${free_gib} GiB free at $GUFO_HOME — the full setup needs ~130 GiB"

# =============================================================================
log ""
log "== 1/7 ROCm 10.2 SDK (isolated venv, no host changes) =="
# =============================================================================
if [ ! -x "$GUFO_HOME/sdk/bin/python" ]; then
    command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
    export PATH="$HOME/.local/bin:$PATH"
    # --seed installs pip: uv >= 0.14 rejects rocm-sdk-core's "amdclang++"
    # console-script entry point, so the AMD index packages go through pip.
    uv venv --seed --python 3.12 "$GUFO_HOME/sdk" 2>&1 | tail -1
    "$GUFO_HOME/sdk/bin/pip" -q install --index-url "$AMD_INDEX" \
        "rocm==10.2.0" rocm-sdk-core==10.2.0 rocm-sdk-devel==10.2.0 \
        rocm-sdk-libraries==10.2.0 rocm-sdk-device-gfx1151==10.2.0
    "$GUFO_HOME/sdk/bin/pip" -q install ninja
else
    ok "SDK venv already present"
fi

SITE="$GUFO_HOME/sdk/lib/python3.12/site-packages"
CORE="$SITE/_rocm_sdk_core"
DEV="$SITE/_rocm_sdk_devel"
LIBS="$SITE/_rocm_sdk_libraries"
[ -d "$CORE" ] || die "SDK layout unexpected — $CORE missing"

# The devel wheel ships as a tar payload; extract it once.
if [ ! -x "$DEV/llvm/bin/clang++" ]; then
    tar -xf "$SITE/rocm_sdk_devel/_devel.tar" -C "$SITE"
    ok "devel tree extracted"
else
    ok "devel tree already extracted"
fi

# CMake resolves the ROCm root via `hipconfig --rocmpath`, which reports the
# CORE tree — so the devel tree's cmake packages (hip-lang and friends) must
# be visible there. Symlinks must be ABSOLUTE (a relative target resolves
# from the link's own directory, not from the cwd).
mkdir -p "$CORE/lib/cmake"
for d in "$DEV"/lib/cmake/*; do
    name=$(basename "$d")
    [ -e "$CORE/lib/cmake/$name" ] || ln -s "$(readlink -f "$d")" "$CORE/lib/cmake/$name"
done
# hip-lang-targets references the versioned libamdhip64; link it into CORE.
for f in "$DEV"/lib/libamdhip64.so*; do
    base=$(basename "$f")
    [ -e "$CORE/lib/$base" ] || ln -s "$(readlink -f "$f")" "$CORE/lib/$base"
done
# rocBLAS looks for its per-arch Tensile data next to librocblas.so in the
# devel tree; the pip wheels keep it in the libraries package.
mkdir -p "$DEV/lib/rocblas"
[ -e "$DEV/lib/rocblas/library" ] || ln -s "$LIBS/lib/rocblas/library" "$DEV/lib/rocblas/library"
ok "SDK fixups in place (cmake packages, libamdhip64, rocBLAS Tensile)"

# =============================================================================
log ""
log "== 2/7 user-scoped build deps (ICU, opus, nlohmann, Rust) =="
# =============================================================================
DEPS="$GUFO_HOME/deps"; mkdir -p "$DEPS"
ICU_VER=$(ls /lib/x86_64-linux-gnu/libicuuc.so.* 2>/dev/null | sed 's/.*\.so\.//' | sort -V | tail -1)
if [ ! -e "$GUFO_HOME/icu-root/include/unicode/utypes.h" ]; then
    (cd "$DEPS" && apt-get download libicu-dev >/dev/null 2>&1 && dpkg -x libicu-dev*.deb icu/)
    mkdir -p "$GUFO_HOME/icu-root/lib"
    ln -sfn "$(readlink -f "$DEPS/icu/usr/include")" "$GUFO_HOME/icu-root/include"
    for l in icuuc icui18n icudata; do
        ln -sf "/lib/x86_64-linux-gnu/lib${l}.so.$ICU_VER" "$GUFO_HOME/icu-root/lib/lib${l}.so"
    done
    ok "ICU headers extracted (linked against system runtime $ICU_VER)"
else
    ok "ICU root already present"
fi
if [ ! -e "$GUFO_HOME/opus-root/lib/pkgconfig/opus.pc" ]; then
    (cd "$DEPS" && apt-get download libopus-dev >/dev/null 2>&1 && dpkg -x libopus-dev*.deb opus/)
    mkdir -p "$GUFO_HOME/opus-root/lib/pkgconfig"
    ln -sfn "$(readlink -f "$DEPS/opus/usr/include/opus")" "$GUFO_HOME/opus-root/include"
    OPUS_RT=$(ldconfig -p | awk '/libopus.so.0 /{print $NF; exit}')
    ln -sf "$OPUS_RT" "$GUFO_HOME/opus-root/lib/libopus.so"
    cat > "$GUFO_HOME/opus-root/lib/pkgconfig/opus.pc" <<PC
prefix=$GUFO_HOME/opus-root
includedir=\${prefix}/include
libdir=\${prefix}/lib

Name: opus
Description: Opus audio codec
Version: 1.5.2
Libs: -L\${libdir} -lopus
Cflags: -I\${includedir}
PC
    ok "opus root prepared"
else
    ok "opus root already present"
fi
if [ ! -e "$GUFO_HOME/nlohmann-root/include/nlohmann/json.hpp" ]; then
    (cd "$DEPS" && apt-get download nlohmann-json3-dev >/dev/null 2>&1 && dpkg -x nlohmann-json3-dev*.deb nlohmann/)
    mkdir -p "$GUFO_HOME/nlohmann-root"
    ln -sfn "$(readlink -f "$DEPS/nlohmann/usr/include")" "$GUFO_HOME/nlohmann-root/include"
    ok "nlohmann headers extracted"
else
    ok "nlohmann already present"
fi
if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable >/dev/null 2>&1
    ok "rustup installed (~/.cargo, user-scoped)"
else
    ok "cargo already present"
fi

# Environment used by every later stage (and by run-gufo.sh at serve time).
cat > "$GUFO_HOME/env.sh" <<EOF
export GUFO_HOME=$GUFO_HOME
export ROCM_PATH=$DEV
export HIP_PATH=\$ROCM_PATH HIP_PLATFORM=amd
export PATH="\$ROCM_PATH/llvm/bin:\$ROCM_PATH/bin:\$GUFO_HOME/sdk/bin:\$HOME/.cargo/bin:\$HOME/.local/bin:\$PATH"
export LD_LIBRARY_PATH="\$ROCM_PATH/lib:\$GUFO_HOME/hip/bin\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="\$ROCM_PATH"
export HIPCXX="\$ROCM_PATH/llvm/bin/clang++"
export PKG_CONFIG_PATH="$GUFO_HOME/opus-root/lib/pkgconfig\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}"
EOF
# shellcheck source=/dev/null
source "$GUFO_HOME/env.sh"
ok "env.sh written"

# =============================================================================
log ""
log "== 3/7 pinned sources + patches =="
# =============================================================================
SRC="$GUFO_HOME/src"; mkdir -p "$SRC"
if [ ! -d "$SRC/llama.cpp/.git" ]; then
    git init -q "$SRC/llama.cpp"
    git -C "$SRC/llama.cpp" fetch --depth 1 -q https://github.com/fakerybakery/llama.cpp "$LLAMA_REV"
    git -C "$SRC/llama.cpp" checkout -q FETCH_HEAD
    ok "llama.cpp fork @ $LLAMA_REV"
else
    ok "llama.cpp fork present ($(git -C "$SRC/llama.cpp" rev-parse --short HEAD))"
fi
if [ ! -d "$SRC/gufo/.git" ]; then
    git init -q "$SRC/gufo"
    git -C "$SRC/gufo" fetch --depth 1 -q https://github.com/gufo-org/gufo "$GUFO_REV"
    git -C "$SRC/gufo" checkout -q FETCH_HEAD
else
    ok "gufo present ($(git -C "$SRC/gufo" rev-parse --short HEAD))"
fi
if [ ! -d "$SRC/gufochonk/.git" ]; then
    git clone -q --depth 1 https://github.com/boomskats/gufochonk "$SRC/gufochonk"
    ok "gufochonk cloned @ $(git -C "$SRC/gufochonk" rev-parse --short HEAD)"
else
    ok "gufochonk present ($(git -C "$SRC/gufochonk" rev-parse --short HEAD))"
fi
# gufochonk's own patch against gufo (marker: the XRT module flag it adds).
if ! grep -rq "GUFO_BUILD_XRT_MODULE" "$SRC/gufo/CMakeLists.txt" 2>/dev/null; then
    (cd "$SRC/gufo" && git apply "$SRC/gufochonk/patches/gufo-nemochonk.patch")
    ok "gufo-nemochonk.patch applied"
else
    ok "gufo already patched"
fi
# OUR patch: 1-8 sessions instead of hard-coded one.
if ! grep -q "supports 1-8 sessions" "$SRC/gufochonk/provider.cpp"; then
    (cd "$SRC/gufochonk" && git apply "$REPO_ROOT/gufo/patches/0001-nemochonk-multi-session.patch")
    ok "multi-session patch applied (1-8 sessions)"
else
    ok "multi-session patch already applied"
fi

# =============================================================================
log ""
log "== 4/7 llama.cpp HIP shared libraries =="
# =============================================================================
if [ ! -e "$GUFO_HOME/hip/bin/libggml-hip.so" ]; then
    # --rocm-path: clang++ cannot find the ROCm device libraries by itself
    # in this split pip layout.
    cmake -G Ninja -S "$SRC/llama.cpp" -B "$GUFO_HOME/hip" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
        -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON \
        -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" \
        -DBUILD_SHARED_LIBS=ON \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF > "$GUFO_HOME/llama-config.log" 2>&1 \
        || { tail -20 "$GUFO_HOME/llama-config.log"; die "llama.cpp configure failed"; }
    cmake --build "$GUFO_HOME/hip" --target ggml ggml-base llama mtmd -j"$NPROC" > "$GUFO_HOME/llama-build.log" 2>&1 \
        || { tail -20 "$GUFO_HOME/llama-build.log"; die "llama.cpp build failed"; }
    ok "built libggml/libllama/libmtmd (HIP, gfx1151)"
else
    ok "HIP libraries already built"
fi

# =============================================================================
log ""
log "== 5/7 Gufo with the nemochonk extension =="
# =============================================================================
if [ ! -x "$GUFO_HOME/gufo-build/gufo" ]; then
    cmake -G Ninja -S "$SRC/gufo" -B "$GUFO_HOME/gufo-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGUFO_EXTENSIONS=nemochonk \
        -DGUFO_EXTENSION_DIRS="$SRC/gufochonk" \
        -DGUFO_EXTENSION_DIR_REVISIONS=unknown \
        -DNEMOCHONK_LLAMA_DIR="$SRC/llama.cpp" \
        -DNEMOCHONK_GGML_LIB_DIR="$GUFO_HOME/hip/bin" \
        -DBUILD_TESTING=OFF -DGUFO_BUILD_XRT_MODULE=OFF \
        -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" \
        -DICU_ROOT="$GUFO_HOME/icu-root" \
        -DCMAKE_CXX_FLAGS="-I$GUFO_HOME/nlohmann-root/include" > "$GUFO_HOME/gufo-config.log" 2>&1 \
        || { tail -20 "$GUFO_HOME/gufo-config.log"; die "gufo configure failed"; }
    cmake --build "$GUFO_HOME/gufo-build" --target gufo -j"$NPROC" > "$GUFO_HOME/gufo-build.log" 2>&1 \
        || { tail -20 "$GUFO_HOME/gufo-build.log"; die "gufo build failed"; }
    ok "gufo built"
else
    ok "gufo already built"
fi

# =============================================================================
log ""
log "== 6/7 model conversion (from the vLLM checkpoint) =="
# =============================================================================
MODELS="$GUFO_HOME/models"; mkdir -p "$MODELS"
if [ ! -x "$GUFO_HOME/cvenv/bin/python" ]; then
    export PATH="$HOME/.local/bin:$PATH"
    uv venv --seed --python 3.12 "$GUFO_HOME/cvenv" 2>&1 | tail -1
    uv pip install -q --python "$GUFO_HOME/cvenv/bin/python" \
        numpy gguf sentencepiece safetensors mistral-common transformers
    uv pip install -q --python "$GUFO_HOME/cvenv/bin/python" \
        torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
fi
if [ ! -s "$MODELS/NemoChonk-Nano-MXFP4-Q8_0.gguf" ]; then
    log "  converting trunk (MXFP4 experts preserved, dense -> Q8_0; ~7 min)..."
    "$GUFO_HOME/cvenv/bin/python" "$SRC/llama.cpp/convert_hf_to_gguf.py" --mistral-format --outtype q8_0 \
        --outfile "$MODELS/NemoChonk-Nano-MXFP4-Q8_0.gguf" "$MODEL_DIR" 2>&1 | tail -1
else
    ok "trunk GGUF present"
fi
if [ ! -s "$MODELS/NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf" ]; then
    "$GUFO_HOME/cvenv/bin/python" "$SRC/gufochonk/scripts/export_mtp.py" --llama-dir "$SRC/llama.cpp" \
        "$MODEL_DIR" "$MODELS/NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf" 2>&1 | tail -1
else
    ok "MTP sidecar present"
fi
if [ ! -s "$MODELS/mmproj-NemoChonk-Nano-BF16.gguf" ]; then
    # NOTE: bf16, not f16 — f16 overflows on gfx1151 (NaNs in embeddings).
    "$GUFO_HOME/cvenv/bin/python" "$SRC/llama.cpp/convert_hf_to_gguf.py" --mistral-format --mmproj --outtype bf16 \
        --outfile "$MODELS/mmproj-NemoChonk-Nano-BF16.gguf" "$MODEL_DIR" 2>&1 | tail -1
else
    ok "mmproj present"
fi

# =============================================================================
log ""
log "== 7/7 serve wrapper =="
# =============================================================================
cat > "$GUFO_HOME/run-gufo.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
SPEC=()
if [ "${MTP:-1}" = "1" ]; then
    SPEC=(--speculative mtp --mtp-model models/NemoChonk-Nano-MTP-MXFP4-Q8_0.gguf)
else
    SPEC=(--speculative off)
fi
MM=()
[ -s models/mmproj-NemoChonk-Nano-BF16.gguf ] && MM=(--mmproj models/mmproj-NemoChonk-Nano-BF16.gguf)
exec ./gufo-build/gufo serve llm \
    -m models/NemoChonk-Nano-MXFP4-Q8_0.gguf \
    "${MM[@]}" \
    --served-model-name "${SERVED_NAME:-nemochonk-nano}" \
    --host 127.0.0.1 --port "${GUFO_PORT:-8732}" \
    --sessions "${SESSIONS:-4}" --context "${GUFO_CTX:-131072}" \
    "${SPEC[@]}"
EOF
chmod +x "$GUFO_HOME/run-gufo.sh"

log ""
log "== ready =="
log "  start the server:  SESSIONS=4 GUFO_CTX=131072 gufo/start.sh"
log "  stop it:           gufo/stop.sh"
log "  logs:              $GUFO_HOME/serve.log"
