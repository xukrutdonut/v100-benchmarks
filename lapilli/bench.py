#!/usr/bin/env python3
"""Bench diferencial Lapilli (:8080, sin auth) vs ninfer (:8090, Bearer ninfer).
Mide decode, prefill (1er token) y total. Espera warmup (503 -> reintenta).
Usa los modelos que /v1/models reporta (no barre el filesystem).
Escribe results/bench_<ts>.md y .json.
"""
import json, time, sys, argparse, urllib.request, os
from datetime import datetime

PROMPT_P = ("Escribe un ensayo de 300 palabras sobre la fascinante historia de la cartografía: "
            "desde las tablillas babilónicas hasta los mapas por satélite. Menciona a Ptolomeo, Mercator "
            "y cómo la proyección influyó en quién dibuja el mundo. Se cálido y concreto, no abstrato.")
PROMPT_S = ("Explica en 5 frases qué es la resonancia magnética funcional (fMRI) y para qué se usa en "
            "neuropediatría.")


def list_models(base, headers):
    url = base.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, headers=headers)
    for i in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode()).get("data", [])
        except urllib.error.HTTPError as e:
            if e.code == 503:
                time.sleep(10); continue
            raise
        except Exception:
            time.sleep(10); continue
    return []


def completion(base, headers, model, prompt, max_tokens=256):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True}
    url = base.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    t0 = time.time()
    ttft = None
    toks = 0
    text = ""
    for attempt in range(12):
        try:
            resp = urllib.request.urlopen(req, timeout=900)
            break
        except urllib.error.HTTPError as e:
            if e.code == 503:
                time.sleep(20); continue
            raise
        except Exception as e:
            raise
    else:
        raise RuntimeError("warmup timeout (503 persistente)")
    for raw in resp:
        line = raw.decode()
        if not line.strip():
            continue
        d = line[5:].strip() if line.startswith("data:") else line
        if d == "[DONE]":
            break
        try:
            chunk = json.loads(d)
        except json.JSONDecodeError:
            continue
        if ttft is None:
            d0 = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if d0.get("content"):
                ttft = time.time() - t0
        if chunk.get("usage"):
            toks = max(toks, chunk["usage"].get("completion_tokens") or 0)
        else:
            d0 = (chunk.get("choices") or [{}])[0].get("delta") or {}
            c = d0.get("content") or ""
            if c:
                toks += 1
                text += c
    dt = time.time() - t0
    return dt, ttft, toks, (toks / dt if dt > 0 else 0), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lapilli", default="http://127.0.0.1:8080")
    ap.add_argument("--ninfer", default="http://127.0.0.1:8090")
    ap.add_argument("--ninfer-key", default="ninfer")
    ap.add_argument("--out-dir", default="/home/arkantu/produccion/lapilli-stack/results")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    hl = {"Content-Type": "application/json"}
    hn = {"Content-Type": "application/json", "Authorization": "Bearer " + a.ninfer_key}

    lapilli_models = [m["id"] for m in list_models(a.lapilli, hl)]
    ninfer_models = [m["id"] for m in list_models(a.ninfer, hn)
                     if m.get("status", {}).get("value") == "loaded"]

    report = {"ts": ts, "date": datetime.now().isoformat(),
              "lapilli_base": a.lapilli, "ninfer_base": a.ninfer,
              "lapilli_models": lapilli_models, "ninfer_models_loaded": ninfer_models,
              "hits": []}
    lines = [f"# Bench diferencial Lapilli vs ninfer — {ts}", "",
             "| engine | modelo | prompt | total_s | ttft_s | decode_tok/s | toks |", "|---|---|---|---|---|---|---|"]

    targets = [(a.lapilli, hl, m, k) for m in lapilli_models for k in ("p", "s")] + \
              [(a.ninfer, hn, m, k) for m in ninfer_models for k in ("p", "s")]

    for base, hdrs, model, kind in targets:
        prompt = PROMPT_P if kind == "p" else PROMPT_S
        engine = "lapilli" if "8080" in base else "ninfer"
        label = f"{engine} model={model[:38]} [{kind}]"
        try:
            dt, ttft, toks, decode, text = completion(base, hdrs, model, prompt)
            row = {"engine": engine, "model": model, "kind": kind, "total_s": round(dt, 2),
                   "ttft_s": round(ttft, 2) if ttft else None,
                   "decode_toks": toks, "decode_ps": round(decode, 1), "ok": True}
            lines.append(f"| {engine} | {model[:38]} | {kind} | {row['total_s']} | {row['ttft_s'] if row['ttft_s'] is not None else '-'} | {row['decode_ps']} | {toks} |")
            print(f"OK  {label} decode={decode:.1f} tok/s ttft={ttft}")
        except Exception as e:
            row = {"engine": engine, "model": model, "kind": kind, "ok": False, "error": str(e)}
            lines.append(f"| {engine} | {model[:38]} | {kind} | ERROR | | | |")
            print(f"ERR {label}: {e}")
        report["hits"].append(row)

    mp = os.path.join(a.out_dir, f"bench_{ts}.md")
    jp = os.path.join(a.out_dir, f"bench_{ts}.json")
    open(mp, "w").write("\n".join(lines) + "\n")
    open(jp, "w").write(json.dumps(report, indent=2))
    print(f"\nEscrito {mp}\nEscrito {jp}")


if __name__ == "__main__":
    sys.exit(main())
