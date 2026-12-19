#!/usr/bin/env python3
"""smoke.py — functional checks against the running NemoChonk Nano server.

Checks: /health, /v1/models, chat (math), reasoning effort low (+ reasoning
field), tool calling, and vision (a generated PNG). Standard library only.

Usage: python3 eval/smoke.py
Env:   NANO_URL (default http://localhost:8000), MODEL_ID (default nemochonk-nano)
Exits non-zero if any hard check fails.
"""
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

URL = os.environ.get("NANO_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL_ID", "nemochonk-nano")

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(path, timeout=10):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return json.load(r)


def reasoning_of(msg):
    return msg.get("reasoning") or msg.get("reasoning_content") or ""


def make_png(width=128, height=96):
    """A tiny PNG with four colored quadrants (red, green, blue, yellow)."""
    rows = []
    half_w, half_h = width // 2, height // 2
    for y in range(height):
        row = bytearray()
        if y < half_h:
            colors = [(220, 30, 30), (30, 200, 60)]
        else:
            colors = [(30, 60, 220), (230, 220, 40)]
        for x in range(width):
            row += bytes(colors[0] if x < half_w else colors[1])
        rows.append(b"\x00" + bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    # 1. health + models -------------------------------------------------------
    try:
        get("/health")
        check("GET /health", True)
    except Exception as e:
        check("GET /health", False, str(e))
        print("server not reachable — nothing more to test")
        sys.exit(1)

    try:
        models = [m["id"] for m in get("/v1/models")["data"]]
        check("GET /v1/models lists the model", MODEL in models, ", ".join(models))
    except Exception as e:
        check("GET /v1/models", False, str(e))

    # 2. chat --------------------------------------------------------------------
    try:
        t0 = time.time()
        resp = post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
            "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
            "max_tokens": 1024,
        })
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = reasoning_of(msg)
        dt = time.time() - t0
        check("chat: math answer", bool(content), f"'{content[:60]}...' in {dt:.1f}s")
        check("chat: answer says 25", "25" in content, content[:80])
        check("chat: reasoning in its own field", bool(reasoning), f"{len(reasoning)} reasoning chars")
    except Exception as e:
        check("chat request", False, str(e))

    # 3. tool calling --------------------------------------------------------------
    try:
        resp = post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}],
            "reasoning_effort": "low", "temperature": 0, "max_tokens": 1024,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"},
                                       "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                        "required": ["city"],
                    },
                },
            }],
            "tool_choice": "auto",
        })
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        ok = bool(calls) and calls[0]["function"]["name"] == "get_weather"
        detail = ""
        if calls:
            detail = calls[0]["function"]["name"] + " " + calls[0]["function"]["arguments"]
        check("tool call: get_weather", ok, detail)
    except Exception as e:
        check("tool call", False, str(e))

    # 4. vision (soft: not exercised on the ROCm path upstream yet) ----------------
    try:
        import base64
        png_b64 = base64.b64encode(make_png()).decode()
        resp = post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this image. Name the four colors of the quadrants, top-left first. Answer in one short sentence."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                ],
            }],
            "reasoning_effort": "low", "temperature": 0, "max_tokens": 1024,
        })
        content = resp["choices"][0]["message"].get("content") or ""
        check("vision: image accepted", True, f"{len(content)} chars")
        check("vision: four colors named",
              all(c in content.lower() for c in ("red", "green", "blue", "yellow")),
              content[:120])
    except urllib.error.HTTPError as e:
        check("vision", False, f"HTTP {e.code} — the ROCm path has not exercised vision yet (see README)")
    except Exception as e:
        check("vision", False, str(e))

    # summary ---------------------------------------------------------------------
    failed = [n for n, ok in RESULTS if not ok]
    print()
    print(f"{sum(1 for _, ok in RESULTS if ok)}/{len(RESULTS)} checks passed")
    if failed:
        print("failed:", ", ".join(failed))
        sys.exit(1)
    print("all green")


if __name__ == "__main__":
    main()
