# Patches

## apply.py — Mistral 5 (NemoChonk) ROCm enablement

`docker build` runs `patches/apply.py` against the vLLM inside the base
image. It is a transcription of the five code-file hunks of
[vllm-project/vllm#75856](https://github.com/vllm-project/vllm/pull/75856)
("[Model][ROCm] Enable Mistral 5 NemoChonk Nano on gfx942 (MI300X)",
by tao12345666333, co-authored with bradAGI — itself adapted from bradAGI's
RDNA4 branch of Mistral's preview fork), which is open at the time of
writing. If/when it merges, this patch becomes a no-op check and can be
dropped by bumping the base image.

What each edit does and why it is arch-agnostic:

| File | Change | Why it works on gfx1151 |
| --- | --- | --- |
| `vllm/platforms/rocm.py` | add `"mistral5"` to `supported_quantization` | removes a name-list gate; no code paths change |
| `vllm/model_executor/layers/sparse_attn_indexer.py` | engage `rocm_aiter_sparse_attn_indexer` on `current_platform.is_rocm()` instead of `on_gfx950()` | the op ships self-contained Triton/C++ fallbacks (cache insert, MQA logits, top-k) — no AITER, no arch-specific asm |
| `vllm/models/mistral/mistral5/nvidia/indexer.py` | `is_cuda()` → `is_cuda_alike()` (assert + `use_fused_fp8` gate), pass `cache_layout="NORMAL"` on ROCm | the fused FP8 indexer quantizer is Triton; the layout fix is how the ROCm-side cache reader expects the blocks |
| `vllm/models/mistral/mistral5/nvidia/sp_residual.py` | depth-guard the SP-residual `ContextVar` | prevents a stale copied value from routing to the fused SM100 GEMM+RS path (which cannot run on RDNA); SP residual is off at TP=1 anyway |
| `vllm/models/mistral/mistral5/nvidia/mtp.py` | skip `torch.compile` on the 1-layer MTP head on ROCm (`enable_if`) | avoids an Inductor/RCCL hang during `profile_run`; backbone compile + `FULL_DECODE_ONLY` decode graphs are unaffected |
| `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` | the AITER-off paged-MQA-logits fallback honors `cache_layout="NORMAL"` instead of unshuffling by `block_size` heuristic | **recipe fix beyond the PR (2026-12-21).** Hunk 3's fused FP8 writer stores indexer K block-flat (NORMAL) on ROCm; gfx942/gfx950 read such caches with a NORMAL-aware Triton kernel, but every other ROCm arch (gfx1151) fell to the PyTorch fallback, which unshuffled already-flat bytes → garbage indexer logits and top-k (numerically proven: top-64 overlap 8-9% vs ground truth, ~25× signal-scale logit error) → long-context retrieval failure and degenerate reasoning. With the fix the fallback reads NORMAL flat (exact match to reference) |
| `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` (2nd hunk) | explicit `cache_layout="NORMAL"` caches route to the in-tree Triton paged-MQA-logits kernel on **every** ROCm arch, not just gfx942/gfx950; C4A-by-ratio routing stays gfx-gated | **recipe fix beyond the PR (2027-01-01, hunk 7).** The Triton reader is flat-read, arch-agnostic, and host-sync-free — the same kernel gfx942/950 already use for NORMAL caches. Other archs (gfx1151) fell to the PyTorch fallback, which syncs to host per call: a decode-throughput cap (~8.5 tok/s single-stream when measured) and an illegal op under FULL graph capture. Hunk 7 removes both; PIECEWISE graphs remain the validated default. `patches/numtest.py` covers the Triton reader against ground truth |

The MoE experts need no patch: on ROCm the existing backend priority list
auto-selects the OCP-MX emulation Triton experts (JIT-compiled for the local
arch), and the GDP linear attention runs its FLA Triton kernels.

## rocm-mistral5-enable.patch

The reference diff from the PR (recipe-yaml hunks omitted — they are not part
of the installed package), kept for provenance and for regenerating
`apply.py` when the nightly image drifts.

## numtest.py — indexer K-cache layout regression test

Operator-level numerical check for the class of bug fixed by apply.py hunk 6:
it writes distinct synthetic K rows through the real
`indexer_k_quant_and_cache_triton` writer (both `NORMAL` and `SHUFFLE`
layouts), reads logits through the real `fp8_paged_mqa_logits_torch` fallback
(both `shuffled` settings) and through the in-tree Triton reader
`rocm_fp8_paged_mqa_logits_triton` (the hunk-7 routing target, called with
the dispatcher's exact shapes), and compares against an independent
dequantized ground truth, at block sizes 64/128 and next_n 1/4. Expect
`max|diff| = 0` (the Triton row may show fp32-reorder noise well below the
signal scale) and `top64 overlap = 1.00` for the layout-matched pairs.

Run it on a GPU host with the built image:

```bash
G1=$(stat -c %g /dev/kfd); G2=$(stat -c %g /dev/dri/renderD128)
docker run --rm --device /dev/kfd --device /dev/dri --group-add $G1 --group-add $G2 \
  --ipc host --security-opt seccomp=unconfined -v "$PWD/patches:/p:ro" \
  --entrypoint python nemochonk-vllm:local /p/numtest.py
```
