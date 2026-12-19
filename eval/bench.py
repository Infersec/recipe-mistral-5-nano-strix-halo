#!/usr/bin/env python3
"""bench.py — single-stream decode speed and TTFT against the running server.

Streams a chat completion and measures, per run:
  - TTFT          : time to the first streamed token (reasoning or content)
  - prompt tok/s  : reported prompt tokens / TTFT (cold prefill throughput)
  - decode tok/s  : (completion tokens - 1) / (last token time - first token time)
Reasoning tokens count. Reports the median over N runs. Standard library only.

Usage: python3 eval/bench.py [--gen N] [--runs N] [--effort low|high|max] [--temp T]
Env:   NANO_URL (default http://localhost:8000), MODEL_ID (default nemochonk-nano)
"""
import argparse
import json
import os
import statistics
import time
import urllib.request

URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL_ID", "nemochonk-nano")

FILLER = (
    "The small harbor town woke slowly, gulls wheeling over the fish market while "
    "the last fog burned off the water. " * 24
)


def one_run(gen, effort, temp, idx=0):
    # The seed sentence varies per run so the prefix cache cannot serve the
    # prefill from memory (otherwise prompt tok/s is meaningless).
    seed = ["lighthouse", "clocktower", "orchard", "tram depot", "observatory",
            "fish market", "railway yard", "greenhouse"][idx % 8]
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": FILLER + f"\n\nNow write a 200-word story about a keeper of the {seed}."}],
        "reasoning_effort": effort,
        "temperature": temp,
        "max_tokens": gen,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.time()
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
                text = (delta.get("content") or delta.get("reasoning")
                        or delta.get("reasoning_content") or "")
                if text:
                    if t_first is None:
                        t_first = time.time()
                    t_last = time.time()
                    tokens += 1
    if tokens == 0 or t_first is None:
        return None
    total = usage.get("completion_tokens") or tokens
    prompt_tokens = usage.get("prompt_tokens") or 0
    return {
        "ttft": t_first - t_start,
        "decode": (total - 1) / (t_last - t_first) if total > 1 else 0.0,
        "prompt_tps": prompt_tokens / (t_first - t_start) if prompt_tokens else 0.0,
        "tokens": total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=192, help="max completion tokens")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--temp", type=float, default=0.0)
    args = ap.parse_args()

    runs = []
    for i in range(args.runs):
        r = one_run(args.gen, args.effort, args.temp, i)
        if r:
            runs.append(r)
            print(f"run {i + 1}: TTFT {r['ttft']:.2f}s, "
                  f"prompt {r['prompt_tps']:.0f} tok/s, decode {r['decode']:.1f} tok/s "
                  f"({r['tokens']} tokens)")
        else:
            print(f"run {i + 1}: no tokens streamed")
    if not runs:
        raise SystemExit("no successful runs")
    print()
    print(f"median over {len(runs)} run(s), effort={args.effort}, temp={args.temp}, gen={args.gen}:")
    print(f"  TTFT        {statistics.median(r['ttft'] for r in runs):6.2f} s")
    print(f"  prompt      {statistics.median(r['prompt_tps'] for r in runs):6.0f} tok/s")
    print(f"  decode      {statistics.median(r['decode'] for r in runs):6.1f} tok/s")
    print()
    print("parallel throughput:  python3 eval/concurrency.py --clients 4")


if __name__ == "__main__":
    main()
