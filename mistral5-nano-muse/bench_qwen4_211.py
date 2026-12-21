#!/usr/bin/env python3
"""Bench Qwen4-35B-A3B con ninfer-all 2026-12-21.1 vs datos del build 2026-12-13."""
import json, signal, sys, time
sys.path.insert(0, "/home/arkantu/.hermes/cache/scratch")
import bench_models as B

B.ENG = "/home/arkantu/modelos-local/ninfer/bin/ninfer-all-2026-12-21.1/ninfer-serve"
B.OUT = "/home/arkantu/modelos-local/ninfer/bench-qwen4-211-2026-12-21.jsonl"
QDIR = "/home/arkantu/modelos-local/ninfer/qwen4-q4km-v3"
QMODEL = QDIR + "/Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer"
QNG = QDIR + "/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"
COMMON = ["--ngram-table", QNG, "--max-context", "262144", "--prefill-chunk", "4096",
          "--prefill-cublas", "--no-thinking", "--reasoning-loop", "conclude", "--max-concurrency", "4"]
ARMS = [
    dict(name="q211-prodlike", model_id="qwen4-35b-a3b", wd=QDIR, model=QMODEL,
         extra=COMMON + ["--spec", "mtp", "--draft-tokens", "3"]),
    dict(name="q211-nospec", model_id="qwen4-35b-a3b", wd=QDIR, model=QMODEL,
         extra=COMMON + ["--spec", "none"]),
]


def main():
    signal.signal(signal.SIGTERM, B.on_signal)
    signal.signal(signal.SIGINT, B.on_signal)
    arms = ARMS
    if len(sys.argv) > 1:
        arms = [a for a in ARMS if a["name"] in sys.argv[1:]]
    B.log(f"parando qwen4; VRAM={B.vram_used()}")
    B.stop_unit("ninfer-qwen4")
    if not B.wait_vram_below(800, 120):
        B.log(f"AVISO VRAM={B.vram_used()}")
    B.wait_free_port()
    for arm in arms:
        B.log(f"=== ARM {arm['name']} ===")
        ok, msg = B.launch(arm)
        if not ok:
            B.log("FALLO launch: " + msg[:400]); continue
        t_launch = time.time()
        ready, dt = B.wait_ready(900)
        if not ready:
            j = B.run(["journalctl", "--user", "-u", B.UNIT, "--no-pager", "-o", "cat"]).stdout
            B.log("FALLO no ready:\n" + "\n".join(j.splitlines()[-15:]))
            B.stop_unit(B.UNIT); B.wait_vram_below(1500, 120); continue
        vram = B.vram_used()
        startup = [l for l in B.journal_since(B.UNIT, t_launch)
                   if any(k in l.lower() for k in ("cache", "experts", "kv", "context", "host", "pinned", "mib", "gib"))][:40]
        B.log(f"READY {dt:.0f}s VRAM={vram}")
        time.sleep(3)
        cases = [
            ("short", "Escribe un ensayo de unas 300 palabras sobre la costa cantábrica en invierno. Responde directamente, sin razonar.", 320),
            ("arith", "Calcula 17 × 23 + 5 y responde solo con el resultado.", 192),
            ("long13k", B.make_long_prompt(0xC0FFEE, 6500), 64),
            ("long84k", B.make_long_prompt(0xBEEF, 43500), 24),
        ]
        for cname, prompt, mt in cases:
            time.sleep(3)
            up = f"[bench {arm['name']} {cname} {time.time_ns()}] " + prompt
            t_req = time.time()
            try:
                r = B.stream_request(arm["model_id"], up, mt, timeout=1200); r["ok"] = True
            except Exception as e:
                r = {"ok": False, "error": str(e)[:300]}
            time.sleep(1.5)
            jl = B.parse_reqdone(B.journal_since(B.UNIT, t_req - 0.5))
            rec = {"arm": arm["name"], "case": cname, "ready_s": round(dt, 1), "vram_mib": vram,
                   "request": r, "journal": jl, "startup": startup}
            B.log(f"  {cname}: ttft={r.get('ttft_s')} total={r.get('total_s')} usage={str(r.get('usage'))[:140]}")
            for l in jl:
                if " done" in l:
                    B.log("   J: " + l)
            with open(B.OUT, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        B.stop_unit(B.UNIT); B.wait_vram_below(1500, 180); time.sleep(2)
    B.restore()


if __name__ == "__main__":
    main()
