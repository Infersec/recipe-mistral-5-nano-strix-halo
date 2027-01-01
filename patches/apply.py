#!/usr/bin/env python3
"""Enable Mistral 5 (NemoChonk) on ROCm inside a vLLM install.

Applies the code changes of vllm-project/vllm#75856 ("[Model][ROCm] Enable
Mistral 5 NemoChonk Nano on gfx942 (MI300X)") in place against an installed
vLLM package:

  1. rocm platform: admit "mistral5" in supported_quantization.
  2. sparse_attn_indexer: engage the self-contained Triton/C++ indexer path on
     any ROCm arch (not just gfx950).
  3. mistral5/nvidia/indexer: allow the fused FP8 indexer on ROCm
     (is_cuda_alike) and pass cache_layout="NORMAL".
  4. mistral5/nvidia/sp_residual: depth-guard the SP-residual ContextVar so a
     value copied into another execution context cannot enable the fused SM100
     GEMM+RS path on ROCm.
  5. mistral5/nvidia/mtp: skip torch.compile on the 1-layer MTP head on ROCm
     (Inductor/RCCL hang during profile_run); the backbone keeps full compile
     and FULL_DECODE_ONLY decode graphs.
  6. rocm_aiter_mla_sparse: make the PyTorch paged-MQA-logits fallback honor
     an explicit cache_layout="NORMAL". Recipe fix beyond the PR: the fused
     FP8 indexer writer stores block-flat (NORMAL) K bytes on ROCm, and on
     non-gfx942/950 archs the fallback unshuffled them anyway, corrupting
     every indexer logit and top-k selection (numerically proven on gfx1151:
     top-k overlap 8-9% vs ground truth; retrieval failures beyond ~5K
     tokens, degenerate reasoning).
  7. rocm_aiter_mla_sparse: route an explicit cache_layout="NORMAL" cache to
     the in-tree Triton paged-MQA-logits kernel on every ROCm arch, not just
     gfx942/950. Other archs fell to the PyTorch fallback, which host-syncs
     per call (capping decode throughput and forbidding FULL graph capture);
     the Triton reader is arch-agnostic, reads block-flat (NORMAL) bytes
     natively, and never syncs. C4A-by-ratio caches stay gfx942/950-gated.

All gates are arch-agnostic (`is_rocm()` / `is_cuda_alike()`): the kernels
they select are the self-contained Triton fallbacks that the gfx942 and RDNA4
ports run with. Validated upstream on MI300X with real weights (GSM8K 97.12%,
needle 128K, MTP 2.58-2.9 acceptance); the same path is what gfx1151 selects.

The edits are idempotent and verified; a failure prints which file/hunk
failed so a drifted nightly can be diagnosed at image-build time.
Reference diff: patches/rocm-mistral5-enable.patch (from the PR).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


class HunkError(Exception):
    pass


def find_vllm_dir() -> Path:
    try:
        mod = importlib.import_module("vllm")
    except ImportError as e:  # pragma: no cover
        raise HunkError(f"vllm is not importable: {e}")
    return Path(mod.__file__).resolve().parent


def edit(path: Path, replacements: list[tuple[str, str]], name: str) -> None:
    """Apply exact (old -> new) replacements; idempotent; verified."""
    if not path.exists():
        raise HunkError(f"{name}: file not found: {path} "
                        f"(vLLM too old — needs main with Mistral 5, >= 2026-12-17)")
    text = path.read_text()
    for i, (old, new) in enumerate(replacements, 1):
        if new in text:
            continue  # already applied
        if old not in text:
            raise HunkError(
                f"{name}: hunk {i} context not found — the vLLM nightly has "
                f"drifted from vllm-project/vllm#75856. Re-generate the patch "
                f"against the current nightly and update patches/."
            )
        if text.count(old) != 1:
            raise HunkError(f"{name}: hunk {i} context is not unique")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"  patched {path.name} ({len(replacements)} hunk(s))")


def ensure_current_platform_import(text: str) -> str:
    if "from vllm.platforms import current_platform" in text:
        return text
    marker = "import torch"
    if marker not in text:
        raise HunkError("cannot find an import anchor for current_platform")
    return text.replace(marker, "import torch\nfrom vllm.platforms import current_platform", 1)


def main() -> int:
    vllm_dir = find_vllm_dir()
    print(f"vLLM package: {vllm_dir}")

    # Precondition: the installed vLLM must carry the Mistral 5 model code
    # (mainline since 2026-12-17, PR #75326 / rename #75716).
    probe = vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "indexer.py"
    if not probe.exists():
        raise HunkError(
            f"Mistral 5 model code not found ({probe}) — this vLLM "
            f"({getattr(importlib.import_module('vllm'), '__version__', '?')}) "
            f"predates Mistral 5 support. Use a vllm/vllm-openai-rocm:nightly "
            f"image built after 2026-12-17."
        )

    # 1. platforms/rocm.py — admit "mistral5" in supported_quantization.
    edit(
        vllm_dir / "platforms" / "rocm.py",
        [(
            '        "online",\n        "gpt_oss_mxfp4",\n        "inkling2",\n    ]',
            '        "online",\n        "gpt_oss_mxfp4",\n        "inkling2",\n        "mistral5",\n    ]',
        )],
        "rocm.py",
    )

    # 2. sparse_attn_indexer.py — Triton/C++ indexer path on any ROCm.
    edit(
        vllm_dir / "model_executor" / "layers" / "sparse_attn_indexer.py",
        [(
            """        from vllm.platforms.rocm import on_gfx950

        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            or on_gfx950()
        ):""",
            """        if (
            rocm_aiter_ops.is_enabled()
            or rocm_aiter_ops.is_rdna_aiter_enabled()
            # The so-called AITER sparse indexer op has a native gfx950 path:
            # its cache insert, MQA logits, and top-k fallbacks are implemented
            # by local Triton/C++ kernels and do not require the aiter package.
            # The ROCm sparse indexer op has self-contained Triton/C++
            # fallbacks for cache insert, MQA logits, and top-k without
            # requiring aiter.
            or current_platform.is_rocm()
        ):""",
        )],
        "sparse_attn_indexer.py",
    )
    # The hunk above removes the `from vllm.platforms.rocm import on_gfx950`
    # line and starts using `current_platform`; make sure it is imported.
    p = vllm_dir / "model_executor" / "layers" / "sparse_attn_indexer.py"
    p.write_text(ensure_current_platform_import(p.read_text()))

    # 3. mistral5/nvidia/indexer.py — fused FP8 indexer on ROCm + NORMAL cache.
    edit(
        vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "indexer.py",
        [
            (
                '''    """Fused Q head-pad + UE8M0 FP8 quant + weight scaling + topk buffer clear."""
    assert current_platform.is_cuda()''',
                '''    """Fused Q head-pad + UE8M0 FP8 quant + weight scaling + topk buffer clear."""
    assert current_platform.is_cuda_alike()''',
            ),
            (
                '''        self.use_fused_fp8 = (
            self.is_fp8
            and current_platform.is_cuda()
            and self.head_dim == 128''',
                '''        self.use_fused_fp8 = (
            self.is_fp8
            and current_platform.is_cuda_alike()
            and self.head_dim == 128''',
            ),
            (
                '''            topk_indices_buffer,
            skip_k_cache_insert=self.use_fused_fp8,
            skip_topk_buffer_clear=self.use_fused_fp8,
        )''',
                '''            topk_indices_buffer,
            skip_k_cache_insert=self.use_fused_fp8,
            skip_topk_buffer_clear=self.use_fused_fp8,
            cache_layout=(
                "NORMAL" if self.use_fused_fp8 and current_platform.is_rocm() else None
            ),
        )''',
            ),
        ],
        "mistral5/nvidia/indexer.py",
    )

    # 4. mistral5/nvidia/sp_residual.py — ContextVar depth guard.
    edit(
        vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "sp_residual.py",
        [
            (
                '''_active_sp: ContextVar["SPResidual | None"] = ContextVar(
    "mistral5_active_sp_residual", default=None
)''',
                '''_active_sp: ContextVar["SPResidual | None"] = ContextVar(
    "mistral5_active_sp_residual", default=None
)
# Treat SP residual as active only while active() is on the stack: the
# ContextVar value can be observed outside active() (e.g. via copied
# execution contexts), which would enable fused GEMM+RS spuriously.
_active_sp_depth: int = 0''',
            ),
            (
                '''    """Run `linear(x)`, or fused SM100 GEMM+RS when active in SP residual."""
    active = _active_sp.get()''',
                '''    """Run `linear(x)`, or fused SM100 GEMM+RS when active in SP residual."""
    active = _active_sp.get() if _active_sp_depth else None''',
            ),
            (
                '''    """Reduce-scatter `x` unless `module`'s output projection already fused GEMM+RS."""
    active = _active_sp.get()''',
                '''    """Reduce-scatter `x` unless `module`'s output projection already fused GEMM+RS."""
    active = _active_sp.get() if _active_sp_depth else None''',
            ),
            (
                '''        """Switch sublayers to fused GEMM+RS / partial-sum mode for one step."""
        token = _active_sp.set(self)''',
                '''        """Switch sublayers to fused GEMM+RS / partial-sum mode for one step."""
        global _active_sp_depth
        _active_sp_depth += 1
        token = _active_sp.set(self)''',
            ),
            (
                '''        finally:
            _active_sp.reset(token)''',
                '''        finally:
            _active_sp_depth -= 1
            _active_sp.reset(token)''',
            ),
        ],
        "mistral5/nvidia/sp_residual.py",
    )

    # 5. mistral5/nvidia/mtp.py — skip torch.compile on the MTP head on ROCm.
    mtp = vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "mtp.py"
    if not mtp.exists():
        raise HunkError(f"mtp.py not found: {mtp}")
    mtp_text = mtp.read_text()
    if "enable_if=lambda vllm_config: not current_platform.is_rocm()" not in mtp_text:
        mtp_text = ensure_current_platform_import(mtp_text)
    mtp.write_text(mtp_text)
    edit(
        mtp,
        [(
            '''@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    }
)''',
            '''# Skip torch.compile on the 1-layer MTP head on ROCm to avoid an
# Inductor/RCCL hang during profile_run. The backbone still uses full
# torch.compile + FULL_DECODE_ONLY graphs, and the MTP drafter still
# captures FULL graphs.
@support_torch_compile(
    enable_if=lambda vllm_config: not current_platform.is_rocm(),
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "hidden_states": 0,
        "inputs_embeds": 0,
    },
)''',
        )],
        "mistral5/nvidia/mtp.py",
    )

    # 6. v1/attention/ops/rocm_aiter_mla_sparse.py — the AITER-off paged-MQA
    #    logits fallback must not unshuffle a cache the fused FP8 writer
    #    stored block-flat (NORMAL). gfx942/gfx950 route NORMAL caches to
    #    their Triton reader above this call; other ROCm archs land here.
    edit(
        vllm_dir / "v1" / "attention" / "ops" / "rocm_aiter_mla_sparse.py",
        [(
            '''        return fp8_paged_mqa_logits_torch(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            shuffled=indexer_k_cache_is_shuffled(block_size),
        )''',
            '''        # Honor an explicit block-flat (NORMAL) layout: the fused FP8
        # indexer writer stores NORMAL when cache_layout="NORMAL"
        # (gfx942/gfx950 route such caches to the Triton reader above;
        # other ROCm arches land here). Unshuffling block-flat bytes would
        # corrupt every K row, the MQA logits, and the top-k selection.
        return fp8_paged_mqa_logits_torch(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            shuffled=(
                cache_layout != "NORMAL"
                and indexer_k_cache_is_shuffled(block_size)
            ),
        )''',
        )],
        "rocm_aiter_mla_sparse.py",
    )

    # 7. v1/attention/ops/rocm_aiter_mla_sparse.py — route an explicit
    #    cache_layout="NORMAL" cache to the in-tree Triton paged-MQA-logits
    #    kernel on every ROCm arch, not just gfx942/gfx950. Other archs fell
    #    through to the AITER module or the PyTorch fallback, which
    #    host-syncs per call — a decode-throughput cap and an illegal
    #    op inside FULL graph capture. The Triton kernel is arch-agnostic,
    #    reads block-flat bytes natively, and never syncs. C4A-by-ratio
    #    routing stays gfx942/950-gated.
    edit(
        vllm_dir / "v1" / "attention" / "ops" / "rocm_aiter_mla_sparse.py",
        [(
            '''    # Block-flat (NORMAL) caches take the Triton path: C4A by ratio, others
    # by explicit cache_layout. Flash/DSv3.2 also skip insert but write SHUFFLE.
    if (
        (_ON_GFX950 or _ON_GFX942)
        and block_size > 1
        and (cache_layout == "NORMAL" or _indexer_k_is_c4a_block_flat(compress_ratio))
    ):
        if block_size % 64 == 0:
            return rocm_fp8_paged_mqa_logits_triton(
                q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
            )
        # Non 64-aligned page size (not used in prod): eager torch ref.
        return fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
        )''',
            '''    # Block-flat (NORMAL) caches take the Triton path: C4A by ratio, others
    # by explicit cache_layout. Flash/DSv3.2 also skip insert but write SHUFFLE.
    # The Triton reader is arch-agnostic, flat-read, and host-sync-free, so
    # an explicit NORMAL layout routes here on any ROCm arch; C4A-by-ratio
    # stays gfx942/950-gated (recipe hunk 7: keeps gfx1151 off the
    # host-syncing PyTorch fallback that caps decode and forbids FULL
    # graph capture).
    if (
        block_size > 1
        and (
            cache_layout == "NORMAL"
            or (
                (_ON_GFX950 or _ON_GFX942)
                and _indexer_k_is_c4a_block_flat(compress_ratio)
            )
        )
    ):
        if block_size % 64 == 0:
            return rocm_fp8_paged_mqa_logits_triton(
                q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
            )
        # Non 64-aligned page size (not used in prod): eager torch ref.
        return fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
        )''',
        )],
        "rocm_aiter_mla_sparse.py",
    )

    # Post-checks: verify by text (several vLLM modules query the GPU at
    # import time — not available during docker build) and import only the
    # modules that are import-safe without a device.
    rocm_text = (vllm_dir / "platforms" / "rocm.py").read_text()
    if '"mistral5"' not in rocm_text:
        raise HunkError("post-check failed: 'mistral5' missing from platforms/rocm.py")
    idx_text = (vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "indexer.py").read_text()
    if "is_cuda_alike" not in idx_text or "cache_layout=" not in idx_text:
        raise HunkError("post-check failed: indexer.py edits missing")
    if "_active_sp_depth" not in (vllm_dir / "models" / "mistral" / "mistral5" / "nvidia" / "sp_residual.py").read_text():
        raise HunkError("post-check failed: sp_residual.py depth guard missing")
    mtp_text = mtp.read_text()
    if "enable_if=lambda vllm_config: not current_platform.is_rocm()" not in mtp_text:
        raise HunkError("post-check failed: mtp.py compile-skip missing")
    mla_text = (
        vllm_dir / "v1" / "attention" / "ops" / "rocm_aiter_mla_sparse.py"
    ).read_text()
    if 'cache_layout != "NORMAL"' not in mla_text:
        raise HunkError(
            "post-check failed: paged-MQA fallback does not honor cache_layout"
        )
    if "C4A-by-ratio" not in mla_text:
        raise HunkError(
            "post-check failed: NORMAL caches do not route to the Triton reader"
        )
    importlib.invalidate_caches()
    importlib.import_module("vllm.model_executor.layers.sparse_attn_indexer")
    print("Mistral 5 ROCm enablement applied and verified.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HunkError as e:
        print(f"PATCH FAILED: {e}", file=sys.stderr)
        sys.exit(1)
