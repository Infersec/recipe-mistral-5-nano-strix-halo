#!/usr/bin/env python3
"""quick.py — one chat request against the NemoChonk Nano server.

Prints the reasoning trace and the answer. Standard library only.

Usage: python3 eval/quick.py ["your prompt"]
Env:  NANO_URL (default http://localhost:8000), MODEL_ID (default nemochonk-nano)
"""
import json
import os
import sys
import urllib.request

URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL_ID", "nemochonk-nano")
EFFORT = os.environ.get("REASONING_EFFORT", "low")

prompt = " ".join(sys.argv[1:]) or "How many primes are there below 100? Explain briefly."

payload = {
    "model": MODEL,
    "messages": [{"role": "user", "content": prompt}],
    "reasoning_effort": EFFORT,
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "max_tokens": 2048,
}

req = urllib.request.Request(
    f"{URL}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as r:
    resp = json.load(r)

msg = resp["choices"][0]["message"]
usage = resp.get("usage", {})

print("== reasoning ==")
print(msg.get("reasoning") or msg.get("reasoning_content") or "(none)")
print("== answer ==")
print(msg.get("content") or "(empty)")
print(f"== usage: {usage.get('prompt_tokens', '?')} prompt / {usage.get('completion_tokens', '?')} completion ==")
