#!/usr/bin/env python3
"""Barrido de configuracion de Mistral 5 Nano (host experts) en V100, ninfer-all 2026-12-21.1."""
import json, os, signal, sys, time
sys.path.insert(0, "/home/arkantu/.hermes/cache/scratch")
import bench_models as B

B.ENG = "/home/arkantu/modelos-local/ninfer/bin/ninfer-all-2026-12-21.1/ninfer-serve"
B.OUT = "/home/arkantu/modelos-local/ninfer/bench-nano-opt-2026-12-21.jsonl"
BASE = ["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
        "--spec", "mtp", "--draft-tokens", "2", "--max-concurrency", "1"]
ARMS = [
    dict(name="n211-base", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE, extra=BASE),
    dict(name="n211-ctx64", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=["--max-context", "65536", "--no-thinking", "--expert-residency", "host",
                "--spec", "mtp", "--draft-tokens", "2", "--max-concurrency", "1"]),
    dict(name="n211-nospec", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
                "--spec", "none", "--max-concurrency", "1"]),
    dict(name="n211-mtp3", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
                "--spec", "mtp", "--draft-tokens", "3", "--max-concurrency", "1"]),
    dict(name="n211-dma0", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=BASE + ["--expert-dma-share", "0"]),
    dict(name="n211-dma1", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=BASE + ["--expert-dma-share", "1"]),
    dict(name="n211-adaptive", model_id="nemochonk-nano", wd=B.NANO_DIR, model=B.NANO_FILE,
         extra=BASE + ["--expert-cache-adaptive"]),
]


def main():
    signal.signal(signal.SIGTERM, B.on_signal)
    signal.signal(signal.SIGINT, B.on_signal)
    arms = ARMS
    if len(sys.argv) > 1:
        arms = [a for a in ARMS if a["name"] in sys.argv[1:]]
    B.log(f"parando qwen4; VRAM antes={B.vram_used()}")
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
            with open(B.OUT, "a") as f:
                f.write(json.dumps({"arm": arm["name"], "error": "not ready"}) + "\n")
            B.stop_unit(B.UNIT); B.wait_vram_below(1500, 120); continue
        vram = B.vram_used()
        startup = [l for l in B.journal_since(B.UNIT, t_launch)
                   if any(k in l.lower() for k in ("cache", "experts", "kv", "context", "host", "pinned", "mib", "gib"))][:40]
        B.log(f"READY {dt:.0f}s VRAM={vram}")
        time.sleep(2)
        cases = [
            ("short", "Escribe un ensayo de unas 300 palabras sobre la costa cantábrica en invierno. Responde directamente, sin razonar.", 320),
            ("arith", "Calcula 17 × 23 + 5 y responde solo con el resultado.", 192),
            ("long8k", B.make_long_prompt(0xC0FFEE, 6500), 64),
        ]
        for cname, prompt, mt in cases:
            time.sleep(2)
            up = f"[bench {arm['name']} {cname} {time.time_ns()}] " + prompt
            t_req = time.time()
            try:
                r = B.stream_request(arm["model_id"], up, mt); r["ok"] = True
            except Exception as e:
                r = {"ok": False, "error": str(e)[:300]}
            time.sleep(1.5)
            jl = B.parse_reqdone(B.journal_since(B.UNIT, t_req - 0.5))
            rec = {"arm": arm["name"], "case": cname, "ready_s": round(dt, 1), "vram_mib": vram,
                   "request": r, "journal": jl, "startup": startup}
            B.log(f"  {cname}: ttft={r.get('ttft_s')} total={r.get('total_s')} usage={str(r.get('usage'))[:120]}")
            for l in jl:
                if " done" in l:
                    B.log("   J: " + l)
            with open(B.OUT, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        B.stop_unit(B.UNIT); B.wait_vram_below(1500, 180); time.sleep(2)
    B.restore()


if __name__ == "__main__":
    main()
