# Mistral 5 Nano (NemoChonk 95B-A7B) on one AMD Strix Halo — vLLM recipe

Serve [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B total / 6.7B active, 1M context, MXFP4/MXFP8) on a single
Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, 128 GB) with **vLLM**:
continuous batching, OpenAI API, tool calling, reasoning effort, MTP
speculative decoding and compile-accelerated decode — in the official
`vllm/vllm-openai-rocm` container plus a ~54-line patch that turns on the
Mistral 5 ROCm path ([vllm#75856](https://github.com/vllm-project/vllm/pull/75856),
validated upstream on MI300X: 127.7 tok/s single-stream, 439.6 tok/s at 16
concurrent, GSM8K 97.1%).

A recipe by [Infersec](https://infersec.ai).

## Requirements

- AMD Strix Halo, 128 GB (Ryzen AI Max+ 395 / Radeon 8060S, gfx1151)
- Linux with the amdgpu driver, Docker, ~105 GB free disk
- Your user in the `docker` group and the group owning `/dev/kfd`
  (usually `video`/`render`; the scripts check)

## Run it

```bash
git clone https://github.com/Infersec/recipe-mistral-5-nano-strix-halo.git
cd recipe-mistral-5-nano-strix-halo

scripts/prepare.sh               # once: host check, build the image, download 63.3 GB of weights
scripts/prepare.sh --apply-gtt   # only if prepare says so: raise GTT to ~124 GiB (sudo, reboot)
scripts/start.sh                 # serve on :8000, model id 'nemochonk-nano'
scripts/stop.sh                  # clean stop — container removed, verified
```

Cloned the repo under `/tmp` (or anywhere tmpfs)? The scripts notice and park
the ~59 GiB checkpoint on real disk automatically (`~/.local/share/nemochonk`
or `/var/tmp/nemochonk`) — on Strix Halo the GPU's memory and CPU RAM are the
same DRAM, so a tmpfs copy of the weights would double-count memory and get
the engine OOM-killed at startup. Logs and caches stay in `runtime/`.

First start takes up to ~30 min (63 GB load + torch.compile); warm restarts
are minutes. While running, `scripts/start.sh` doubles as a status view.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'
```

## Knobs (environment variables)

| Env | Default | |
| --- | --- | --- |
| `PORT` | `8000` | OpenAI endpoint |
| `CTX` | `131072` | context length (`--max-model-len`) |
| `MAXSEQS` | `16` | concurrent sequences — the parallelism knob |
| `GMU` | `0.85` | fraction of GPU memory vLLM may use |
| `MODEL_DIR` | (auto) | where the checkpoint lives — must be disk-backed; auto-moved off tmpfs repos |
| `MTP` | `1` | MTP speculative decoding (`0` to disable) |
| `COMPILATION` | `1` | torch.compile (`0` = eager) |
| `GRAPHS` | `1` | PIECEWISE decode CUDA graphs (`0` = compile only, no graphs) |
| `BASE_IMAGE` | `…rocm:nightly` | pin with `…@sha256:<digest>` |

## Test and measure

```bash
eval/suite.sh                          # smoke + single-stream bench + 4-client concurrency
CLIENTS=16 eval/suite.sh               # push the batch
python3 eval/concurrency.py --clients 16   # the headline number: aggregate tok/s
```

## Notes

- **What the patch does** (baked into the image at build time, verified,
  fails loudly on drift): registers the `mistral5` quantization on ROCm and
  routes the model's GDP attention, DSA sparse-MQA/indexer and MoE experts
  to their arch-agnostic Triton kernels — the same path validated on
  MI300X/gfx942, MI355X/gfx950 and R9700/gfx1201. See `patches/README.md`.
- **Status on gfx1151** (validated 2026-12-21 on one Radeon 8060S / 128 GB,
  GTT 112 GiB, weights on NVMe): `scripts/start.sh` reaches healthy in ~110 s,
  serves the full 131072-token context with 28x KV concurrency headroom, MTP
  speculative decoding on. **Long-context retrieval is exact** (needle test
  at 4.7K/32K/64K tokens, temperature 0 — matches a DGX Spark reference
  instance of the same model token-for-token), and agent-style tool calling
  at the card's recommended sampling (temp 1.0/min_p 0.005) is 3/3 exact.
  Decode: **~8.5 tok/s single-stream, ~16 tok/s at 4 clients, ~30 tok/s at
  16** — the AITER-less indexer fallback pays a host sync per sparse layer
  per step, so single-stream sits below the ~256 GB/s bandwidth-bound
  estimate; batching amortizes it. Record your own runs in `results/`.
- **2026-12-21 quality fix**: until `9cc7f40`, the DSA indexer's K-cache was
  written block-flat (`NORMAL`) but unshuffled again by the AITER-off ROCm
  fallback, silently corrupting all indexer logits and top-k — long-context
  retrieval failed beyond ~5K tokens and reasoning degenerated. Fixed in
  `patches/apply.py` (hunk 6); `patches/numtest.py` is the numerical
  writer/reader regression test that caught it.
- **Weights never live on tmpfs** (`MODEL_DIR`): GTT *is* system DRAM here, so a
  tmpfs checkpoint (~59 GiB) plus the ~60 GiB the GPU pins for the model
  exceeds physical RAM — the host OOM-killer SIGKILLs the engine mid-startup
  (`Failed core proc(s): {'EngineCore': -9}`) even though the allocator
  reports plenty of "free" GTT. Repos cloned onto tmpfs get their checkpoint
  stored and mounted from a disk-backed path instead; RAM-backed `MODEL_DIR`
  overrides are refused by `prepare.sh`/`start.sh`.
- **Decode graphs are PIECEWISE, not FULL**: with AITER off, the DSA indexer's
  MQA logits run a PyTorch fallback that syncs to host per sequence — illegal
  inside a FULL graph capture (`hipErrorStreamCaptureUnsupported`, engine dies
  at "Capturing CUDA graphs"). PIECEWISE keeps the indexer/attention
  splitting-ops eager between captured pieces (the MI300X PR ran FULL graphs
  because gfx942 selects a graph-safe kernel there). The MTP drafter serves
  eager in this mode. `GRAPHS=0` drops graphs but keeps torch.compile;
  `COMPILATION=0` goes fully eager.
- AITER stays off (`VLLM_ROCM_USE_AITER=0`): no `fp8_mqa_logits` variant for
  Nano's 4 indexer heads. Vision input works on this path (validated
  2026-12-20: correct reading of a four-quadrant color image via the standard
  `image_url` chat format; the vision encoder runs FlashAttention) — but it is
  less battle-tested than the text path, which is what the upstream ROCm port
  validated (GSM8K, needle, MTP).
- The container is `docker run -d --rm`; start/stop leave nothing behind.
  Server log: `runtime/logs/serve_latest.log`.
- Weights: Mistral 5 Ecosystem Open-Weight License (`MODEL_LICENSE.md`);
  this repo ships no weights. Scripts and patches: MIT.

---

More recipes and tooling from [Infersec](https://infersec.ai).
