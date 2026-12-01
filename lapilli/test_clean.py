#!/usr/bin/env python3
"""Batería limpia Lapilli: cada caso con warmup propio y pausa, como servicio real (1 stream).
Mide decode/TTFT de corto/largo/código con y sin thinking, y tool-calling.
"""
import json, time, sys, urllib.request, argparse
from datetime import datetime

BASE = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "Qwen3.8-Fn-IQ3_XXS"

TESTS = [
    ("corto", "Explica en 5 frases qué es la resonancia magnética funcional (fMRI) y para qué se usa en neuropediatría.", 250, None),
    ("largo", ("Escribe un ensayo de 400 palabras sobre la evolución de la epilepsia como disciplina médica, "
               "desde Hipócrates hasta la genética moderna: fármacos, EEG, cirugía, canales iónicos. "
               "Da un ejemplo concreto por párrafo y termina con los nuevos horizontes."), 450, None),
    ("codigo", ("Escribe en Python una función que dada una lista de enteros devuelva las tres sublistas contiguas "
                "de mayor suma y cuánto suman cada una (variante de kadane). Añade un test con [1,-2,5,7,-3,4,9,-1,2] "
                "y muestra la salida."), 400, None),
    ("corto_th_med", "Explica en 5 frases qué es la resonancia magnética funcional (fMRI) y sus usos en neuropediatría.", 250, "medium"),
    ("largo_th_med", ("Escribe un ensayo de 300 palabras sobre la historia de la cartografía desde Babilonia hasta "
                      "los satélites, mencionando a Ptolomeo y Mercator."), 400, "medium"),
]


def comp(prompt, max_tokens, thinking=None, timeout=600, label=""):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True}
    if thinking:
        payload["thinking"] = {"type": "enabled", "effort": thinking, "budget_tokens": 1024}
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; toks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode()
            if not line.strip(): continue
            d = line[5:].strip() if line.startswith("data:") else line
            if d == "[DONE]": break
            try: c = json.loads(d)
            except json.JSONDecodeError: continue
            if ttft is None:
                d0 = (c.get("choices") or [{}])[0].get("delta") or {}
                if d0.get("content"): ttft = time.time() - t0
            d0 = (c.get("choices") or [{}])[0].get("delta") or {}
            if d0.get("content"): toks += 1
    dt = time.time() - t0
    print(f"  [{label}] toks={toks} decode={toks/(dt or 1):.1f}/s ttft={ttft or 0:.1f}s")
    return toks, toks / (dt or 1), ttft, dt


def run_case(name, prompt, mt, th):
    print(f"== {name} ==", flush=True)
    comp(prompt, 40, timeout=900, label="warmup")   # warmup del modelo/expertos
    comp(prompt, 40, timeout=900, label="warmup2")  # segunda pasada caliente
    time.sleep(2)
    n = 2
    res = [comp(prompt, mt, th, timeout=900, label=f"med{i}") for i in range(n)]
    return name, th, res


def tools():
    payload = {"model": MODEL,
               "messages": [{"role": "user", "content": "¿Qué tiempo hace en Valencia ahora? Usa la herramienta."}],
               "tools": [{"type": "function", "function": {
                   "name": "get_weather", "description": "Tiempo en una ciudad",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
               "tool_choice": "auto", "max_tokens": 200, "stream": True}
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); calls = []; text = ""
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode()
            if not line.strip(): continue
            d = line[5:].strip() if line.startswith("data:") else line
            if d == "[DONE]": break
            try: c = json.loads(d)
            except json.JSONDecodeError: continue
            d0 = (c.get("choices") or [{}])[0].get("delta") or {}
            for t in d0.get("tool_calls") or []:
                calls.append(t.get("function") or {})
            if d0.get("content"): text += d0["content"]
    dt = time.time() - t0
    names = [c.get("name") for c in calls if c.get("name")]
    args = "".join(c.get("arguments") or "" for c in calls)
    ok = "get_weather" in names
    print(f"== tool_calling == calls={len(calls)} ok={ok} total={dt:.1f}s args={args[:80]}")
    return ok, args, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/arkantu/produccion/lapilli-stack/results/lapilli_batt_clean.md")
    a = ap.parse_args()
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    results = {}
    for name, prompt, mt, th in TESTS:
        try:
            results[name] = run_case(name, prompt, mt, th)
        except Exception as e:
            print(f"  [{name}] ERROR {e}")
            results[name] = (name, th, str(e))
        time.sleep(3)
    try:
        results["tool_calling"] = tools()
    except Exception as e:
        results["tool_calling"] = ("ERR", str(e), 0)

    lines = [f"# Lapilli batería limpia — {ts}", "",
             "cada caso: 2 warmups + 2 mediciones (mediana). Contexto Flash IQ3_XXS, resident+mmap experts.",
             "", "| caso | decode_med_tok/s | ttft_med_s | notas |", "|---|---|---|---|"]
    for name in [t[0] for t in TESTS]:
        v = results[name]
        if isinstance(v[2], str):
            lines.append(f"| {name} | ERROR | | {v[2]} |")
            continue
        name_, th, runs = v
        decs = sorted(r[1] for r in runs); ttfts = sorted((r[2] or 0) for r in runs)
        med_d = decs[len(decs)//2]; med_t = ttfts[len(ttfts)//2]
        lines.append(f"| {name_} (thinking={th or 'off'}) | {med_d:.1f} | {med_t:.1f} | 2 runs |")
    if isinstance(results["tool_calling"], tuple) and results["tool_calling"][0] == "get_weather":
        ok, args, dt = results["tool_calling"]
        lines.append(f"| tool_calling | n/a | n/a | ok={ok} args={args} total={dt:.1f}s |")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print(f"\nEscrito {a.out}")


if __name__ == "__main__":
    sys.exit(main())
