#!/usr/bin/env python3
"""Concurrent streaming benchmark + correctness probe.

Spawns N clients; each streams a completion whose prompt embeds a distinct
needle code the model must repeat. Reports per-client decode rates, the
aggregate throughput and whether every stream stayed correct (no state bleed
between sessions). Works against any OpenAI-compatible endpoint (vLLM or
Gufo).

Usage:
    GW=http://localhost:8732/v1/chat/completions MODEL=nemochonk-nano \
        python3 eval/gufo-concurrent.py --clients 4 --gen 256
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request

WORDS = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel","india","juliet",
         "kilo","lima","mike","november","oscar","papa","quebec","romeo","sierra","tango",
         "uniform","victor","whiskey","xray","yankee","zulu","record","ledger","packet",
         "vector","signal","cipher","matrix","buffer","stream","cache","tensor","kernel","queue"]


def run_client(idx: int, gw: str, model: str, gen: int, filler_words: int,
               results: list, words: int = 0) -> None:
    rng = random.Random(1000 + idx)
    code = f"NEEDLE-{idx}-" + "".join(rng.choice("ABCDEF0123456789") for _ in range(6))
    filler = " ".join(rng.choice(WORDS) for _ in range(filler_words))
    if words:
        prompt = (f"{filler} The secret code is {code}. {filler}\n\n"
                  f"What is the secret code? State the code first, then write a "
                  f"~{words}-word story about a spy who uses it.")
    else:
        prompt = (f"{filler} The secret code is {code}. {filler}\n\n"
                  f"What is the secret code? Reply with only the code.")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low", "max_tokens": gen, "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(gw, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first = t_done = None
    ntok = 0
    content = []
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    d = json.loads(line[6:])
                except Exception:
                    continue
                ch = d.get("choices")
                if not ch:
                    continue
                delta = ch[0].get("delta", {}) or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if delta.get("content"):
                        content.append(delta["content"])
                    ntok += 1
                    if t_first is None:
                        t_first = time.time()
                if ch[0].get("finish_reason"):
                    t_done = time.time()
        t_done = t_done or time.time()
        text = "".join(content)
        rate = (ntok - 1) / (t_done - t_first) if t_first and t_done > t_first and ntok > 1 else 0.0
        results[idx] = {"ok": code in text, "rate": rate, "tokens": ntok,
                        "ttft": (t_first - t0) if t_first else -1,
                        "error": None if code in text else f"expected {code}, got {text[:60]!r}"}
    except Exception as e:  # noqa: BLE001
        results[idx] = {"ok": False, "rate": 0.0, "tokens": 0, "ttft": -1, "error": str(e)[:120]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--filler", type=int, default=400, help="filler words per prompt (~500 tok)")
    ap.add_argument("--gw", default="http://localhost:8732/v1/chat/completions")
    ap.add_argument("--model", default="nemochonk-nano")
    ap.add_argument("--words", type=int, default=0,
                    help="ask for a ~N-word story so generation runs long (throughput mode)")
    args = ap.parse_args()

    results: list = [None] * args.clients
    threads = [threading.Thread(target=run_client,
                                args=(i, args.gw, args.model, args.gen, args.filler, results,
                                      args.words))
               for i in range(args.clients)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0

    print(f"{args.clients} clients x {args.gen} max tokens (wall {wall:.1f}s):")
    total = 0.0
    for i, r in enumerate(results):
        if r is None:
            print(f"  client {i}: MISSING")
            continue
        flag = "PASS" if r["ok"] else "FAIL"
        err = f" — {r['error']}" if r["error"] else ""
        print(f"  client {i}: {flag:4s}  decode {r['rate']:5.1f} tok/s  "
              f"({r['tokens']:3d} tok, TTFT {r['ttft']:6.1f}s){err}")
        total += r["rate"]
    agg = sum((r or {}).get("tokens", 0) for r in results) / wall
    print(f"  per-user decode: {total / args.clients:5.1f} tok/s (mean of per-client rates)")
    print(f"  aggregate output: {agg:5.1f} tok/s (tokens / wall)")
    ok = all(r is not None and r["ok"] for r in results)
    print(f"  correctness: {sum(1 for r in results if r and r['ok'])}/{args.clients}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
