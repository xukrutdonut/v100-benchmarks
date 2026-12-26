#!/usr/bin/env python3
"""Bench OpenAI-compatible para NInfer / ninfer-volta / RustingStrata en la V100.

Prefill: prompts sintéticos deterministas (5k/21k/84k) con prefijo único, max_tokens=1,
          tok/s = prompt_tokens / wall.
Decode:  400 tokens, temperature 0.7, tok/s efectivo = completion_tokens / wall.
Uso: bench_openai_probe.py --engine ninfer --url http://127.0.0.1:8090 --model qwen4-35b-a3b --out json
"""
import argparse, json, time, urllib.request, urllib.error, uuid, subprocess, sys


def gpu():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def chat(url, model, prompt, max_tokens, temperature, timeout=1800):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        ok = True
    except Exception as e:  # noqa: BLE001
        d, ok = {"error": str(e)[:300]}, False
    wall = time.time() - t0
    return ok, d, wall


def synthetic(nchars, tag):
    parts, i = [], 0
    while len("\n".join(parts)) < nchars:
        parts.append(f"Row {i}: shard {i*31%977} routes expert {i*13%4093} of layer {i*7%41} "
                     f"through stage {i*29%101} at latency {i%17} us, batch {i*11%7919}, margin {i*3%53}.")
        i += 1
    return f"[specimen {tag} {uuid.uuid4().hex[:8]}]\n" + "\n".join(parts) + "\n\nAnswer with OK."


DECODE_PROMPTS = [
    ("prosa_ferrocarril", "Escribe un ensayo de unas 400 palabras sobre la historia del ferrocarril en España. Responde en español."),
    ("codigo_lru", "Escribe en Python una implementación completa de una caché LRU con tests unitarios. Solo código."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefill", default="5k,21k,84k")
    ap.add_argument("--decode-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--skips", default="")
    a = ap.parse_args()
    skip = set(x for x in a.skips.split(",") if x)
    res = {"engine": a.engine, "url": a.url, "model": a.model, "tests": []}

    sizes = {"5k": 12000, "21k": 48000, "84k": 192000}
    for tag in a.prefill.split(","):
        if f"prefill_{tag}" in skip:
            continue
        prompt = synthetic(sizes[tag], tag)
        g0 = gpu()
        ok, d, wall = chat(a.url, a.model, prompt, 1, 0.0)
        pt = d.get("usage", {}).get("prompt_tokens") if ok else None
        comp = d.get("usage", {}).get("completion_tokens") if ok else None
        row = {"test": f"prefill_{tag}", "ok": ok, "wall_s": round(wall, 2),
               "prompt_tokens": pt, "completion_tokens": comp,
               "prefill_tok_s": round(pt / wall, 1) if pt and wall else None,
               "gpu_before": g0, "gpu_after": gpu(),
               "err": None if ok else d.get("error")}
        res["tests"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    for name, prompt in DECODE_PROMPTS:
        if f"decode_{name}" in skip:
            continue
        g0 = gpu()
        ok, d, wall = chat(a.url, a.model, prompt, a.decode_tokens, a.temperature)
        u = d.get("usage", {}) if ok else {}
        ct = u.get("completion_tokens")
        row = {"test": f"decode_{name}", "ok": ok, "wall_s": round(wall, 2),
               "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": ct,
               "decode_tok_s_effective": round(ct / wall, 1) if ct and wall else None,
               "finish_reason": (d.get("choices", [{}])[0].get("finish_reason") if ok else None),
               "gpu_before": g0, "gpu_after": gpu(),
               "text_head": ((d.get("choices", [{}])[0].get("message", {}).get("content") or "")[:100] if ok else None),
               "err": None if ok else d.get("error")}
        # extras que algunos motores devuelven
        for k in ("timings",):
            if ok and d.get(k):
                row[k] = d[k]
        res["tests"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
