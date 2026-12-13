#!/usr/bin/env python3
"""Prefill en ninfer: mismos prompts que RS, max_tokens=1, mide wall y prompt_tokens."""
import json, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:8090/v1/chat/completions"
KEY = "ninfer"

def gpu():
    o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return o

def probe(nchars, tag):
    parts, i = [], 0
    while len("\n".join(parts)) < nchars:
        parts.append(f"Row {i}: shard {i*31%977} routes expert {i*13%4093} of layer {i*7%41} "
                     f"through stage {i*29%101} at latency {i%17} us, batch {i*11%7919}, margin {i*3%53}.")
        i += 1
    prompt = "\n".join(parts)
    body = json.dumps({"model": "qwen4-35b-a3b",
                       "messages": [{"role": "user", "content": prompt + "\n\nAnswer with OK."}],
                       "max_tokens": 1, "temperature": 0}).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    g0 = gpu(); t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            d = json.loads(r.read())
        ok = True
    except Exception as e:
        d, ok = {"error": str(e)[:200]}, False
    wall = time.time() - t0
    pt = d.get("usage", {}).get("prompt_tokens") if ok else None
    return {"tag": tag, "ok": ok, "wall_s": round(wall, 2), "prompt_tokens": pt,
            "prefill_tok_s": round(pt / wall, 1) if pt and wall else None,
            "gpu_before": g0, "gpu_after": gpu(),
            "err": None if ok else d}

for nchars, tag in [(12000, "5k"), (48000, "21k"), (192000, "84k")]:
    print(json.dumps(probe(nchars, tag), ensure_ascii=False), flush=True)
