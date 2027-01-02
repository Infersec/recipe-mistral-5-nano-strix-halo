# Gufo engine (GGML / ROCm HIP) — the fast alternative to vLLM on gfx1151

An alternative serving engine for the same checkpoint, built from
[boomskats/gufochonk](https://github.com/boomskats/gufochonk) (Gufo extension),
[fakerybakery/llama.cpp](https://github.com/fakerybakery/llama.cpp) (nemochonk
ops + Tekken v15 loader) and [gufo-org/gufo](https://github.com/gufo-org/gufo)
(HTTP server, tool grammar, prefix cache). Weights keep their native packed
**MXFP4 experts losslessly**; the dense trunk is converted to **Q8_0**
(-41% per-token weight traffic); MTP depth-3 speculative decoding and the
Pixtral vision encoder (BF16 mmproj) are supported.

## Why: measured on one Radeon 8060S (2027-01-01, same machine, MTP-3 + vision)

| | vLLM recipe (`scripts/`) | **Gufo (`gufo/`)** | DGX Spark vLLM (reference) |
|---|---|---|---|
| decode, short context | 9.1 tok/s | **35.7 tok/s** | 27.9 tok/s |
| decode @ 32K | 4.3 tok/s | **36.6 tok/s** | 26.9 tok/s |
| decode @ 128K | 3.7 tok/s | **24.5 tok/s** | 25.6 tok/s |
| prefill @ 32K | ~460 tok/s | ~615 tok/s | 3,282 tok/s |
| needle retrieval @ 4.7K/32K/64K | exact | **exact** | — |
| vision (chart OCR) | ✓ | ✓ | — |

Single-stream decode is ~4-8.5× the vLLM stack on the same silicon and beats
the Spark's vLLM at short/32K context; prefill stays ~7× behind the Spark
(that is the GB10 compute wall). The decode gap on the vLLM side is per-step
host overhead, not hardware — see the root README.

## Multi-session (this repo's patch)

Upstream gufochonk hard-codes **one** session. `patches/0001-nemochonk-multi-session.patch`
lifts that to **1-8** and makes it actually correct under concurrency:

- the runner accepts `--sessions N` (1-8) and scales its snapshot claim,
- each session owns a swap buffer (its KV + recurrent + indexer state), and
- every engine-touching call goes through `Cache::activate()` under a
  recursive mutex: the single engine holds at most one live session's state,
  and concurrent requests serialize on it with state saved/restored at
  round boundaries (the engine's snapshot/reload is MTP-safe by the
  upstream author's own verification).

Concurrent requests no longer corrupt each other (verified 8/8 needles at 8
simultaneous streams), but throughput is **time-sliced serial + swap-bound**:

| clients | CTX | per-user | aggregate |
|---|---|---|---|
| 1 | 131072 | 35.7 tok/s | 35.7 |
| 2 | 131072 | ~4.0 tok/s | 7.8 |
| 4 | 131072 | ~2.2 tok/s | 8.2 |
| 4 | 32768 | ~4.8 tok/s | 17.1 |
| 8 | 32768 | ~2-3 tok/s | 15.5 |

Each session switch pays a full state save+restore (~11.25 KB/token: ~0.4 GB
at 32K, ~1.5 GB at 131K), so `GUFO_CTX` is the main throughput lever under
load and aggregate settles near half the single-stream rate. Real batched
multi-sequence decode (one forward for all live sessions — the
[warpgrid](https://github.com/cglab-public/warpgrid/pull/182) c=4 HIP-graph
numbers show ~60 tok/s aggregate) remains upstream engine work.

- `SESSIONS` (default 4): concurrent request slots, 1-8
- `GUFO_CTX` (default 131072): per-session context, ≤ 262144
- `GUFO_PORT` (default 8732): vLLM owns :8000; the two engines cannot share
  the GPU — stop one before starting the other
- `MTP` (default 1): MTP depth-3 (measured ~61-66% acceptance)

**Prompt-shape caveat (single- and multi-session alike):** long-form or
multi-part requests can drive the model's reasoning to the token limit
without ever emitting content (verified reproducible solo; the story runs
inside `[THINK]`). Focused questions answer immediately — raise
`max_tokens` for essay-style tasks.

## Usage

```bash
gufo/prepare.sh                                   # one-time; converts the checkpoint
                                                  # already downloaded by scripts/prepare.sh
SESSIONS=4 GUFO_CTX=131072 gufo/start.sh          # serve on 127.0.0.1:8732
gufo/stop.sh
```

Everything lives under `GUFO_HOME` (default: the persistent `$NEMO_HOME/gufo`):
the ROCm 10.2 SDK venv, build deps, sources, builds, converted GGUFs and
serve log. No system packages are installed and nothing needs sudo — the SDK
comes from AMD's pip index (`https://stable.repo.amd.com/rocm/whl-next/`),
ICU/opus/nlohmann headers are extracted from downloaded .debs into
`GUFO_HOME`, and Rust arrives via rustup.

## Pinned upstreams

| Component | Revision | Applied patches |
|---|---|---|
| fakerybakery/llama.cpp | `f5881805dfc627e110bec0ace485bb3abc010efb` | — |
| gufo-org/gufo | `4b866ba6c57a04895e23dd10a449fb7618edc2fb` | `gufochonk/patches/gufo-nemochonk.patch` (upstream's) |
| boomskats/gufochonk | `928944dd158fa3ca5ac26203b2d3d8476f117d53` | `gufo/patches/0001-nemochonk-multi-session.patch` (ours) |
| ROCm SDK | 10.2.0 (pip index) | layout fixups baked into `prepare.sh` |

The pip-installed ROCm SDK needs three layout fixups (all in `prepare.sh`):
the devel wheel's tar payload must be extracted; its cmake packages must be
symlinked (absolutely!) into `_rocm_sdk_core`, because `hipconfig` reports
the core tree as the ROCm root; and the rocBLAS per-arch Tensile data is
linked into the devel tree. `clang++` also needs `--rocm-path` to find the
device libraries — passed via `CMAKE_HIP_FLAGS`.

## Known constraints

- **Context cap 262144** (upstream engine limit; the KV cache is F16).
- Per-session throughput scales down with simultaneously generating streams
  (serial execution + state swaps); see above.
- Multi-part vision questions can run reasoning to the token limit without
  emitting content (raise `max_tokens`; focused questions are fine — the
  model reads image text exactly).
- Tool calling: Gufo implements the Tekken v15 tool grammar (`nano-v15`
  dialect) — verify the conduit's tool-call round-trips before pointing
  production traffic at it.
- Model load: ~8 min cold, ~70 s warm (page cache).
- Reasoning is exposed via `reasoning_content` (OpenAI-style), matching the
  vLLM behaviour the conduit already parses.
