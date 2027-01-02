import inspect, torch
from vllm.v1.attention.ops import rocm_aiter_mla_sparse as M

W = M.indexer_k_quant_and_cache_triton
R = M.fp8_paged_mqa_logits_torch
print("reader sig:", inspect.signature(R))
print("writer sig:", inspect.signature(W))
print("is_shuffled(64) =", M.indexer_k_cache_is_shuffled(64), "| is_shuffled(128) =", M.indexer_k_cache_is_shuffled(128))

FP8 = torch.float8_e4m3fn
dev, D, H, B, TOPK, MAXLEN = "cuda", 128, 4, 2, 64, 4096
cdiv = lambda a, b: -(-a // b)

def topk_idx(logits, n):
    return set(torch.topk(logits[:n], TOPK).indices.tolist())

def run(block_size, next_n):
    ctx = [1000, 777]
    total = sum(ctx)
    num_blocks = cdiv(total, block_size) + 8
    k = (torch.randn(total, D, device=dev, dtype=torch.float32) * 3).to(torch.bfloat16)
    pages0 = list(range(cdiv(ctx[0], block_size)))
    start = len(pages0)
    pages1 = list(range(start, start + cdiv(ctx[1], block_size)))
    maxp = max(len(pages0), len(pages1))
    bt = torch.zeros(B, maxp, dtype=torch.int32, device=dev)
    bt[0, :len(pages0)] = torch.tensor(pages0, dtype=torch.int32)
    bt[1, :len(pages1)] = torch.tensor(pages1, dtype=torch.int32)
    slots = torch.tensor(
        [pages[j // block_size] * block_size + j % block_size
         for s, pages in ((0, pages0), (1, pages1)) for j in range(ctx[s])],
        dtype=torch.int64, device=dev)
    q = (torch.randn(B * next_n, H, D, device=dev) * 10).clamp(-440, 440).to(FP8).view(B, next_n, H, D)
    w = (torch.rand(B * next_n, H, device=dev) + 0.5).float()
    cl = torch.tensor(ctx, dtype=torch.int32, device=dev)
    rows = B * next_n
    q2 = q.view(rows, 1, H, D)
    cl2 = cl.repeat_interleave(next_n).contiguous()
    bt2 = bt.repeat_interleave(next_n, dim=0).contiguous()

    kv_n = torch.zeros(num_blocks, block_size, D + 4, dtype=torch.uint8, device=dev)
    kv_s = torch.zeros(num_blocks, block_size, D + 4, dtype=torch.uint8, device=dev)
    W(k, kv_n, slots, 128, "ue8m0", cache_layout="NORMAL")
    W(k, kv_s, slots, 128, "cache_layout=None" and None)

    # ground truth: independent dequant math from raw cache bytes (NORMAL order)
    def truth(cache):
        flat = cache.view(num_blocks, -1).cpu()
        out = torch.zeros(rows, MAXLEN)
        for r in range(rows):
            s = r // next_n
            pages = bt[s, :cdiv(ctx[s], block_size)].to(torch.long).cpu()
            c = flat[pages].contiguous()
            vals = c[:, : block_size * D].contiguous().view(FP8).float().view(-1, D)
            scales = c[:, block_size * D:].contiguous().view(torch.float32).view(-1)
            q_i = q2[r, 0].cpu().float()
            sc = torch.relu(vals @ q_i.T) * w[r].cpu()[None, :]
            out[r, : ctx[s]] = (sc.sum(dim=1) * scales)[: ctx[s]]
        return out

    T = truth(kv_n)
    res = {}
    for name, cache, shuf in (("runtime(NORMAL cache, shuffled=True)", kv_n, True),
                              ("flat    (NORMAL cache, shuffled=False)", kv_n, False),
                              ("control (SHUFFLE cache, shuffled=True)", kv_s, True)):
        out = R(q2, cache, w, cl2, bt2, MAXLEN, shuffled=shuf).cpu()
        d = (out - T).abs()
        valid = torch.zeros_like(d, dtype=torch.bool)
        for r in range(rows):
            valid[r, : ctx[r // next_n]] = True
        maxd = d[valid].max().item()
        j = 0.0
        for r in range(rows):
            j += len(topk_idx(out[r], ctx[r // next_n]) & topk_idx(T[r], ctx[r // next_n])) / TOPK
        res[name] = (maxd, j / rows)
        print(f"  bs={block_size:3d} next_n={next_n} {name:42s} max|diff|={maxd:10.3f}  top{TOPK} overlap={j/rows:.2f}")

    # Hunk 7 routing target: the in-tree Triton paged-MQA reader — flat read,
    # host-sync-free, the same kernel gfx942/950 use for NORMAL caches.
    # Called with the dispatcher's exact shapes (4-D q, [B] block tables,
    # per-row context lens); must match the ground truth on a NORMAL cache.
    # The kernel allocates its output through vLLM's WorkspaceManager, which
    # the engine initializes at startup — a standalone run must init it too.
    if hasattr(M, "rocm_fp8_paged_mqa_logits_triton"):
        from vllm.v1.worker.workspace import init_workspace_manager
        try:
            init_workspace_manager(torch.device(dev))
        except Exception:
            pass  # already initialized (engine context)
        out = M.rocm_fp8_paged_mqa_logits_triton(q, kv_n, w, cl2, bt, MAXLEN).cpu()
        d = (out - T).abs()
        maxd = d[valid].max().item()
        j = 0.0
        for r in range(rows):
            j += len(topk_idx(out[r], ctx[r // next_n]) & topk_idx(T[r], ctx[r // next_n])) / TOPK
        res["triton(NORMAL cache)"] = (maxd, j / rows)
        print(f"  bs={block_size:3d} next_n={next_n} {'triton  (NORMAL cache, flat kernel)':42s} max|diff|={maxd:10.3f}  top{TOPK} overlap={j/rows:.2f}")
    base = (T.abs().mean().item())
    print(f"  (truth mean magnitude {base:.2f})")
    return res

print("\n== block_size=64 ==");  run(64, 1);  run(64, 4)
print("\n== block_size=128 =="); run(128, 1); run(128, 4)
