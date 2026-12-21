#!/usr/bin/env python3
import json, subprocess, sys, time
sys.path.insert(0, "/home/arkantu/.hermes/cache/scratch")
import bench_models as B

for cname, prompt, mt in [
    ("short", "Escribe un ensayo de unas 300 palabras sobre la costa cantábrica en invierno. Responde directamente, sin razonar.", 320),
    ("long8k", B.make_long_prompt(0xC0FFEE, 6500), 64),
]:
    time.sleep(2)
    up = f"[bench qwen4 {cname} {time.time_ns()}] " + prompt
    t0 = time.time()
    r = B.stream_request("qwen4-35b-a3b", up, mt)
    time.sleep(1.5)
    jl = B.parse_reqdone(B.journal_since("ninfer-qwen4", t0 - 0.5))
    print(cname, "client:", r["ttft_s"], r["total_s"], r["usage"])
    for l in jl:
        if " done" in l:
            print("  J:", l)
