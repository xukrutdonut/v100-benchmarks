#!/usr/bin/env python3
"""Bench Qwen4 de tu flujo de trabajo: análisis PDF Zotero + edición repos GitHub.
Mide en un serve OpenAI-compatible los 3 casos reales. Lo mismo correrá contra ninfer."""
import json, time, sys, urllib.request

ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080/v1/chat/completions"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "x"

def call(prompt, max_tokens=600):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    out = d["choices"][0]["message"]["content"]
    u = d.get("usage", {})
    return dt, out, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)

def load(path):
    with open(path) as f:
        return f.read()

# Base dir del CLI: ejecutar desde workflow/ (ruta relativa) o apuntar con WF_BASE
import os
BASE = os.environ.get("WF_BASE", os.path.dirname(os.path.abspath(__file__)))

print(f"# Bench Qwen4 flow de trabajo — endpoint {ENDPOINT}")

# ---- CASO 1: análisis clínico largo (prefill pesado, carga de biblioteca PDF) ----
# Texto de un manual de referencia de dismorfología (~93k chars ~ 24k tokens). Tramo de ~16k tokens.
clinico = load(os.path.join(BASE, "clinico_largo.txt"))
# recorta a ~64k chars para ~16k tokens de prefill
clinico = clinico[:64000]
p1 = ("Eres genetista clínico. Del siguiente texto de un manual de síndromes clínicos, "
      "extrae en JSON estricto una lista de síndromes con: nombre, rasgos "
      "dismórficos clave, herencia si se menciona. Devuelve SOLO el JSON.\n\nTEXTO:\n" + clinico)
try:
    dt, out, pt, ct = call(p1, 800)
    print(f"\n[CASO1 - analisis clinico largo ~{pt} tok prefill]")
    print(f"  latencia total: {dt:.1f}s | completion {ct} tok | valido JSON: {json.loads(out) is not None if out.strip().startswith('[') or out.strip().startswith('{') else False}")
    print("  in-body:", (out[:150] + "...") if len(out) > 150 else out)
except Exception as e:
    print(f"\n[CASO1] FALLO: {e}")

# ---- CASO 2: edición de repo existente (código + tarea de cambio) ----
codigo = load(os.path.join(BASE, "codigo_muestra.py"))
tarea = load(os.path.join(BASE, "tarea_edicion.md"))
p2 = f"{tarea}\n\nAQUI ESTA EL CODIGO DEL REPO:\n```python\n{codigo}\n```"
try:
    dt, out, pt, ct = call(p2, 900)
    print(f"\n[CASO2 - edicion repo existente, {pt} tok prefill]")
    print(f"  latencia total: {dt:.1f}s | completion {ct} tok")
    print("  contiene '+def' o patch:", ('+def' in out) or ('\n\n```python' in out) or ('diff' in out.lower()))
    print("  in-body:", (out[:180] + "...") if len(out) > 180 else out)
except Exception as e:
    print(f"\n[CASO2] FALLO: {e}")

# ---- CASO 3: consulta clínica puntual (decode corto, algo de prefill) ----
p3 = ("Eres genetista clínico. Un paciente presenta estatura muy baja de inicio prenatal, "
      "retraso en la edad ósea y rasgos dismórficos. ¿Qué síndromes del espectro debería "
      "considerar y qué hallazgo radiológico/sistémico diferenciaría cada uno? Responde "
      "conciso en español.")
try:
    dt, out, pt, ct = call(p3, 500)
    print(f"\n[CASO3 - consulta clinica puntual, {pt} tok prefill]")
    print(f"  latencia total: {dt:.1f}s | decode {ct} tok = {ct/max(dt,0.001):.1f} tok/s")
    print("  in-body:", (out[:250] + "...") if len(out) > 250 else out)
except Exception as e:
    print(f"\n[CASO3] FALLO: {e}")

print("\n# fin bench")