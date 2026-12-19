# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on AMD Strix Halo (gfx1151).
#
# Base: the official vLLM ROCm nightly image. Its build arch list includes
# gfx1151 (Ryzen AI Max) and, being built from vLLM main, it carries the
# Mistral 5 model implementations (mainline since 2026-12-17).
#
# The overlay patch enables the Mistral 5 ROCm path from
# vllm-project/vllm#75856 (arch-agnostic Triton fallbacks); see patches/.
#
# Build:  scripts/prepare.sh  (or: docker build -t nemochonk-vllm:local .)
# Pin the base (reproducible build) with:
#   BASE_IMAGE=vllm/vllm-openai-rocm@sha256:<digest> scripts/prepare.sh

ARG VLLM_IMAGE=vllm/vllm-openai-rocm:nightly
FROM ${VLLM_IMAGE}

COPY patches/apply.py /tmp/nemochonk/apply.py
RUN python /tmp/nemochonk/apply.py && rm -rf /tmp/nemochonk

# Nano's DSA indexer has 4 heads; AITER's fp8_mqa_logits variants need
# multiples of 16 (gfx942/gfx1151 alike). The self-contained Triton
# indexer path (the one #75856 validated) runs instead.
ENV VLLM_ROCM_USE_AITER=0

# The checkpoint is mounted read-only at /models; the runtime writes
# (HF cache, compile caches) go to /work.
VOLUME ["/work"]
WORKDIR /work
