#!/usr/bin/env python3
"""Bench prefill largo (TTFT / prefill tok/s) en 1Cat-vLLM :8001."""
import json, time, urllib.request, random

MODEL = "qwen3.8-35b-a3b-nvfp4"
URL = "http://127.0.0.1:8001/v1/chat/completions"

def first_token_ttft(content, max_tokens=8):
    body = json.dumps({"model": MODEL,
        "messages": [{"role":"user","content":content}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type":"application/json"})
    t0 = time.time(); first=None; usage={}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]": continue
            c = json.loads(line[6:])
            if c.get("usage"): usage = c["usage"]
            for ch in c.get("choices", []):
                if ch.get("delta",{}).get("content") and first is None:
                    first = time.time()-t0
    pt = usage.get("prompt_tokens",0)
    return first, pt

for items in (300, 700, 1400, 2800):
    nonce = random.randrange(10**9)
    filler = " ".join(f"item {i} costs {(i*7+nonce)%97} dollars;" for i in range(items))
    # primera llamada descarta warmup de ruta (JIT); la segunda mide
    first_token_ttft(filler)  # warmup
    ttft, pt = first_token_ttft(filler)
    rate = pt/ttft if ttft and ttft>0 else 0
    print(f"prompt {items:5d} items -> {pt:7d} tok | TTFT {ttft:6.2f}s | prefill {rate:8.0f} tok/s")