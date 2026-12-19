#!/usr/bin/env python3
"""concurrency.py — the headline benchmark: N parallel clients, vLLM
continuous batching, per-user and aggregate decode throughput.

Streams N chat completions in parallel (distinct prompts so prefix caching
does not merge them), then reports:
  - per-user decode tok/s (median over the N requests)
  - aggregate output tok/s (all completion tokens / wall time)
  - request wall times

Usage: python3 eval/concurrency.py [--clients N] [--gen N] [--runs N]
Env:   NANO_URL (default http://localhost:8000), MODEL_ID (default nemochonk-nano)
"""
import argparse
import json
import os
import statistics
import threading
import time
import urllib.request

URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL_ID", "nemochonk-nano")

FILLER = (
    "The archive team catalogued the shipments while the tide pulled the "
    "ferry away from the pier. "
)


def one_request(client_id: int, gen: int, out: list):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content":
                      FILLER * (2 + client_id) + f"\n\n(You are client {client_id}.) "
                      "Write a vivid 150-word story about a storm over a coastal village."}],
        "reasoning_effort": "low",
        "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
        "max_tokens": gen,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    tokens = 0
    t_first = None
    t_last = None
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}) or {}
                text = delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content") or ""
                if text:
                    if t_first is None:
                        t_first = time.time()
                    t_last = time.time()
                    tokens += 1
    total = usage.get("completion_tokens") or tokens
    out[client_id] = {
        "wall": time.time() - t0,
        "ttft": (t_first - t0) if t_first else 0.0,
        "decode": (total - 1) / (t_last - t_first) if t_first and t_last and total > 1 else 0.0,
        "tokens": total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args()

    for run in range(args.runs):
        out: list = [None] * args.clients
        threads = [threading.Thread(target=one_request, args=(i, args.gen, out))
                   for i in range(args.clients)]
        wall0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - wall0

        decodes = [r["decode"] for r in out if r and r["decode"] > 0]
        total_tokens = sum(r["tokens"] for r in out if r)
        agg = total_tokens / wall
        print(f"run {run + 1}: {args.clients} clients × {args.gen} tokens")
        print(f"  per-user decode:  {statistics.median(decodes):6.1f} tok/s (median)"
              f"  min {min(decodes):.1f} / max {max(decodes):.1f}" if decodes else "  no data")
        print(f"  aggregate output: {agg:6.1f} tok/s ({total_tokens} tokens in {wall:.1f}s)")
        ttfts = [r["ttft"] for r in out if r]
        if ttfts:
            print(f"  TTFT:             median {statistics.median(ttfts):.2f}s")
        print()


if __name__ == "__main__":
    main()
