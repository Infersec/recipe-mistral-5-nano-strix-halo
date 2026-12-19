#!/usr/bin/env python3
"""needle.py — long-context retrieval: hide a code in N tokens of filler and
ask for it back. Verifies recall and reports wall time (a rough prefill rate).

Usage: python3 eval/needle.py [--tokens N] [--depth F] [--effort low]
Env:   NANO_URL (default http://localhost:8000), MODEL_ID (default nemochonk-nano)

The ROCm port upstream verified exact recall in prompts up to 115K tokens
(depths 0.05/0.5/0.75); beyond that you are exploring.
"""
import argparse
import json
import os
import random
import time
import urllib.request

URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL_ID", "nemochonk-nano")

WORDS = ("harbor lantern kestrel meadow cobalt thicket drizzle compass "
         "quarry marble bramble satchel fathom gilded lattice pebble cinder "
         "orchard ripple velvet granite willow beacon harvest cobweb anchor").split()

SENT = ("The {a} {b} rested near the {c} while the {d} settled over the {e}. "
        "Travelers noted that the {f} {g} looked {h} that evening, and the {j} "
        "kept its {k} distance from the {l}.")


def filler_sentences(seed, count):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        keys = [rng.choice(WORDS) for _ in range(11)]
        out.append(SENT.format(a=keys[0], b=keys[1], c=keys[2], d=keys[3],
                               e=keys[4], f=keys[5], g=keys[6], h=keys[7],
                               j=keys[8], k=keys[9], l=keys[10]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768, help="approx filler token count")
    ap.add_argument("--depth", type=float, default=0.5, help="needle position, fraction of the doc")
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    # ~26 tokens per sentence by construction; aim for the requested size
    n_sent = max(8, args.tokens // 26)
    sents = filler_sentences(args.seed, n_sent)
    rng = random.Random(args.seed + 1)
    code = "NEMO-" + "".join(rng.choice("0123456789ABCDEF") for _ in range(6))
    needle = (f" The secret code for this session is {code}. "
              f"Remember the secret code. ")
    pos = max(1, int(len(sents) * args.depth))
    doc = " ".join(sents[:pos]) + needle + " ".join(sents[pos:])

    prompt = (doc
              + "\n\nAccording to the document above, what is the secret code "
                "for this session? Reply with the code only.")

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": args.effort,
        "temperature": 0,
        "max_tokens": 512,
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        resp = json.load(r)
    dt = time.time() - t0

    msg = resp["choices"][0]["message"]
    content = (msg.get("content") or "")
    reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "")
    prompt_tokens = resp.get("usage", {}).get("prompt_tokens", 0)
    found = code.lower() in content.lower()

    print(f"needle:   {code}")
    print(f"prompt:   ~{prompt_tokens or args.tokens} tokens, depth {args.depth:.0%}")
    print(f"result:   {'PASS' if found else 'FAIL'} ({dt:.1f}s wall"
          + (f", ~{prompt_tokens / dt:.0f} prompt tok/s incl. decode" if prompt_tokens and dt else "")
          + ")")
    print(f"answer:   {content[:200]!r}")
    if reasoning:
        print(f"reasoning: {len(reasoning)} chars")
    raise SystemExit(0 if found else 1)


if __name__ == "__main__":
    main()
