#!/usr/bin/env python3
"""Mide prefill (tok/s hasta el 1er token) en Lapilli con prompts de tamaño escalonado.
Cada caso: warmup corto + 1 medición del prompt grande. Lee el serve log para el pp real.
"""
import json, time, urllib.request, re, subprocess, random, string

BASE = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "Qwen3.8-Fn-IQ3_XXS"

def long_prompt(n_chars):
    # texto denso ~4 chars/token => n_chars/4 tokens
    para = ("La epilepsia es un trastorno neurológico crónico caracterizado por crisis recurrentes "
            "no provocadas. Su estudio abarca desde la genética de los canales iónicos y sinapsis hasta "
            "la semiología clínica, el EEG y la neuroimagen funcional. El diagnóstico diferencial incluye "
            "síncopes, eventos paroxísticos no epilépticos y trastornos del movimiento. El tratamiento se "
            "basa en fármacos antiepilépticos, cirugía de epilepsia, estimulación y dieta cetogénica, "
            "siempre con un enfoque multidisciplinario en la edad pediátrica. ")
    reps = max(1, n_chars // len(para))
    return (para * reps)[:n_chars]

def ttft_and_pp(prompt, timeout=900):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 30, "stream": True}   # pocos tokens de salida: mide solo el prefill
    req = urllib.request.Request(BASE, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; first_s = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode()
            if first: break
            if not line.strip(): continue
            d = line[5:].strip() if line.startswith("data:") else line
            if d == "[DONE]": break
            try: c = json.loads(d)
            except: continue
            d0 = (c.get("choices") or [{}])[0].get("delta") or {}
            if d0.get("content"):
                first = time.time() - t0
                first_s = d0["content"]
    return first, first_s

def read_serve_pp(n_back=8):
    """Toma la última línea 'sN done pp=...  Mt/s' del serve log."""
    try:
        out = subprocess.run(["docker","logs","--tail","40","lapilli-serve"],
                             capture_output=True, text=True, timeout=20).stdout
        for line in reversed(out.splitlines()):
            m = re.search(r"pp=(\d+)/(\d+)c (\d+\.\d+)s [\d.]+t/s", line)
            if m:
                in_tok = int(m.group(1)); cached = int(m.group(2)); secs = float(m.group(3))
                rate = in_tok / secs if secs > 0 else 0
                return in_tok, cached, secs, rate
    except Exception as e:
        pass
    return None

SIZES = ["2k", "8k", "20k", "40k"]

def main():
    print("calentando...", flush=True)
    ttft_and_pp(long_prompt(1000), timeout=300)
    print("warm done\n", flush=True)
    results = []
    for lbl in SIZES:
        chars = int(lbl[:-1]) * 1000 * 4   # ~ x4 tokens
        prompt = long_prompt(chars)
        ntok = chars // 4
        print(f"== {lbl} tok (~{ntok}) ==", flush=True)
        try:
            ttft, s = ttft_and_pp(prompt, timeout=900)
            time.sleep(1.5)
            r = read_serve_pp(8)
            if r:
                in_tok, cached, secs, rate = r
                print(f"  pp={in_tok} tok ({cached}c) en {secs:.1f}s => {rate:.0f} tok/s  ttft={ttft:.1f}s")
                results.append((lbl, in_tok, rate, ttft))
            else:
                print(f"  no pude leer pp; ttft={ttft:.1f}s")
                results.append((lbl, ntok, None, ttft))
        except Exception as e:
            print(f"  ERROR {e}")
            results.append((lbl, ntok, None, None))
    print("\n=== PREFILL ===")
    for lbl, ntok, rate, ttft in results:
        print(f"prompt {lbl}: prefill={'%.0f'%rate if rate else 'n/a'} tok/s  ttft={'%.1f'%ttft if ttft else '-'}s")

if __name__ == "__main__":
    main()
