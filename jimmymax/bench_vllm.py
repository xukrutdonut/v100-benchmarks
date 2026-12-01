#!/usr/bin/env python3
"""Bench 1Cat-vLLM qwen3.8-35b-a3b-nvfp4 en :8001. Mide TTFT (prefill) y decode tok/s."""
import json, time, urllib.request, sys

API = "http://127.0.0.1:8001/v1/chat/completions"

def bench(prompt, max_tokens, label):
    body = json.dumps({"model": "qwen3.8-35b-a3b-nvfp4",
        "messages": [{"role":"user","content":prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(API, body, {"Content-Type":"application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    t_total = time.time() - t0
    usage = resp.get("usage", {})
    pt = usage.get("prompt_tokens", 0); ct = usage.get("completion_tokens", 0)
    ttft = resp.get("timings", {}).get("time_to_first_token", None)
    print(f"[{label}] prompt={pt} tok | completion={ct} tok | total={t_total:.2f}s")
    if pt:
        print(f"  -> prefill: {pt/t_total:.1f} tok/s aggregate ({pt} tok en {t_total:.2f}s)")
    if ct:
        print(f"  -> decode generado: {ct:.0f} tok en {t_total:.2f}s = {ct/t_total:.1f} tok/s (E2E incluye prefill)")
    if ttft: print(f"  -> TTFT (first token): {ttft:.3f}s")
    # completion-only estimación: restar tiempo de 1 token
    return resp

# 1) Prefill corto + decode largo (caso chat típico)
short_prompt = "Explica en detalle qué es la neurorrehabilitación infantil y sus principales técnicas, en español, con ejemplos."
bench(short_prompt, 256, "chat corto (prefill+decode)")

# 2) Prefill largo (contexto largo) + decode corto
para = ("La epilepsia es un trastorno neurológico caracterizado por una predisposición duradera a generar crisis epilépticas y "
        "por las consecuencias neurobiológicas, cognitivas, psicológicas y sociales de esta condición. El diagnóstico se establece "
        "con criterios clínicos y electroencefalográficos, y el tratamiento de primera línea son los fármacos antiepilépticos, "
        "ajustados según el síndrome y la edad del paciente. En la infancia, la presentación de las crisis difiere de la del adulto "
        "y requiere un enfoque multidisciplinar que integre neurología, neuropsicología y rehabilitación. ") * 40
bench(para, 128, "prefill largo ~" + str(len(para)//4) + " chars")

# 3) Decode puro largo (caso generación cuya prefill es minúscula)
bench(short_prompt, 512, "decode largo")