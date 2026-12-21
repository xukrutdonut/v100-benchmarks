#!/usr/bin/env python3
"""Head-to-head V100: Mistral 5 Nano 95B-A7B vs Qwen4-35B-A3B, ambos con ninfer-all 2026-12-21.1.

Mismo probe para los dos brazos (prefijo unico por peticion -> cache 0, greedy, streaming):
short (320 tok), arith (192), long ~12.5k (64 tok). Para ninfer-qwen4 (produccion :8090)
y restaura al final. JSONL + resultados.md en data/, commit+push al repo.
"""
import json, os, re, signal, subprocess, sys, time

REPO = "/home/arkantu/v100-benchmarks/mistral5-nano-muse"
sys.path.insert(0, REPO)
import bench_models as B

B.ENG = "/home/arkantu/modelos-local/ninfer/bin/ninfer-all-2026-12-21.1/ninfer-serve"
OUTDIR = "/home/arkantu/v100-benchmarks/ninfer-all-211-head2head/data"
B.OUT = os.path.join(OUTDIR, "bench-head2head-2026-12-21.jsonl")

QWEN4_DIR = "/home/arkantu/modelos-local/ninfer/qwen4-q4km-v3"
QWEN4_FILE = QWEN4_DIR + "/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer"
QWEN4_NGRAM = QWEN4_DIR + "/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"

ARMS = [
    dict(name="nano211", model_id="mistral5-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
                "--spec", "mtp", "--draft-tokens", "2", "--max-concurrency", "1"]),
    dict(name="qwen4211", model_id="qwen4-35b-a3b", wd=QWEN4_DIR, model=QWEN4_FILE,
         extra=["--ngram-table", QWEN4_NGRAM, "--max-context", "262144",
                "--prefill-chunk", "4096", "--prefill-cublas", "--no-thinking",
                "--reasoning-loop", "conclude", "--max-concurrency", "4",
                "--spec", "mtp", "--draft-tokens", "3"]),
]

CASES = [
    ("short", "Escribe un ensayo de unas 300 palabras sobre la costa cantábrica en invierno. Responde directamente, sin razonar.", 320),
    ("arith", "Calcula 17 × 23 + 5 y responde solo con el resultado.", 192),
    ("long8k", None, 64),  # relleno con make_long_prompt(0xC0FFEE, 6500)
]

def _g(pat, text):
    m = re.search(pat, text)
    return m.group(1) if m else "?"


def summarize():
    rows = []
    with open(B.OUT) as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec:
                rows.append((rec["arm"], rec.get("case", "-"), "ERROR: " + rec["error"][:80]))
                continue
            j = "\n".join(rec.get("journal", []))
            done = next((l for l in rec.get("journal", []) if " done | " in l), "")
            u = rec["request"].get("usage", {})
            ttft = _g(r"TTFT ([\d.,]+ ?(?:ms|s))", done)
            total = _g(r"total ([\d.,]+ ?(?:ms|s))", done)
            prefill = _g(r"prefill ([\d.,]+k?) tok/s", done)
            decode = _g(r"decode ([\d.,]+) tok/s", done)
            mtp = _g(r"mtp accepted ([\d]+/[\d]+ \([\d.]+%\))", done)
            rows.append((rec["arm"], rec["case"],
                         f"TTFT {ttft} | prefill {prefill} tok/s | decode {decode} tok/s"
                         f" | mtp {mtp} | out {u.get('completion_tokens')} tok,"
                         f" cache {u.get('prompt_tokens_details', {}).get('cached_tokens')}"))
    lines = ["# Head-to-head ninfer-all 2026-12-21.1 — Mistral 5 Nano vs Qwen4-35B-A3B (V100)",
             "",
             f"Generado {time.strftime('%Y-%m-%d %H:%M:%S %Z')} por bench_head2head.py "
             "(mismo probe: prefijo unico -> cache 0, greedy, streaming, 1 peticion en vuelo).",
             "",
             "| arm | caso | métricas (journal req#done) |",
             "|---|---|---|"]
    lines += [f"| {a} | {c} | {m} |" for a, c, m in rows]
    lines += ["",
              "Flags: nano = host experts, ctx 32768, MTP 2, conc 1 (mejor config del barrido 21.1);",
              "qwen4 = flags de producción (ngram table, ctx 262144, MTP 3, conc 4) sobre 21.1.",
              ""]
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "resultados.md"), "w") as f:
        f.write("\n".join(lines))
    B.log("resultados.md escrito")


def publish():
    repo = "/home/arkantu/v100-benchmarks"
    subprocess.run(["git", "add", "-A"], cwd=repo, capture_output=True)
    r = subprocess.run(["git", "commit", "-m",
                        "bench: head-to-head ninfer-all 21.1 Mistral5-Nano vs Qwen4-35B-A3B (V100)"],
                       cwd=repo, capture_output=True, text=True)
    B.log("git commit: " + (r.stdout + r.stderr).strip().splitlines()[0] if (r.stdout + r.stderr).strip() else "git commit: nada")
    p = subprocess.run(["git", "push"], cwd=repo, capture_output=True, text=True)
    B.log("git push rc=" + str(p.returncode) + " " + (p.stderr or "").strip()[:200])


def main():
    signal.signal(signal.SIGTERM, B.on_signal)
    signal.signal(signal.SIGINT, B.on_signal)
    os.makedirs(OUTDIR, exist_ok=True)
    time.sleep(60)  # dar tiempo al turno de Hermes a terminar antes de tumbar :8090
    B.log(f"parando qwen4; VRAM antes={B.vram_used()}")
    B.stop_unit("ninfer-qwen4")
    if not B.wait_vram_below(800, 120):
        B.log(f"AVISO VRAM={B.vram_used()}")
    B.wait_free_port()
    for arm in ARMS:
        B.log(f"=== ARM {arm['name']} ===")
        ok, msg = B.launch(arm)
        if not ok:
            B.log("FALLO launch: " + msg[:400])
            with open(B.OUT, "a") as f:
                f.write(json.dumps({"arm": arm["name"], "error": "launch: " + msg[:500]}) + "\n")
            continue
        t_launch = time.time()
        ready, dt = B.wait_ready(900)
        if not ready:
            j = B.run(["journalctl", "--user", "-u", B.UNIT, "--no-pager", "-o", "cat"]).stdout
            B.log("FALLO no ready:\n" + "\n".join(j.splitlines()[-15:]))
            with open(B.OUT, "a") as f:
                f.write(json.dumps({"arm": arm["name"], "error": "not ready"}) + "\n")
            B.stop_unit(B.UNIT)
            B.wait_vram_below(1500, 120)
            continue
        vram = B.vram_used()
        B.log(f"READY {dt:.0f}s VRAM={vram}")
        time.sleep(2)
        for cname, prompt, mt in CASES:
            if prompt is None:
                prompt = B.make_long_prompt(0xC0FFEE, 6500)
            time.sleep(2)
            up = f"[bench {arm['name']} {cname} {time.time_ns()}] " + prompt
            t_req = time.time()
            try:
                r = B.stream_request(arm["model_id"], up, mt)
                r["ok"] = True
            except Exception as e:
                r = {"ok": False, "error": str(e)[:300]}
            time.sleep(1.5)
            jl = B.parse_reqdone(B.journal_since(B.UNIT, t_req - 0.5))
            rec = {"arm": arm["name"], "case": cname, "ready_s": round(dt, 1),
                   "vram_mib": vram, "request": r, "journal": jl}
            B.log(f"  {cname}: ttft={r.get('ttft_s')} total={r.get('total_s')} usage={str(r.get('usage'))[:120]}")
            for l in jl:
                if " done" in l:
                    B.log("   J: " + l)
            with open(B.OUT, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        B.stop_unit(B.UNIT)
        B.wait_vram_below(1500, 180)
        time.sleep(2)
    summarize()
    publish()
    B.restore()


if __name__ == "__main__":
    main()
