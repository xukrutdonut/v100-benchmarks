#!/usr/bin/env python3
"""Bench V100 NInfer-all: Muse Glimmer 1.5 30B NVFP4 vs Mistral 5 Nano 95B-A7B MXFP4 (host experts).

- Para ninfer-qwen4 (produccion :8090), lanza cada brazo con systemd-run --user (MemoryMax=infinity),
  espera /v1/models, mide con streaming (prompt corto + prompt largo ~8k tokens, prefijo unico,
  greedy, cache 0) y recoge la linea req#N done del journal.
- Restaura ninfer-qwen4 al final (tambien con SIGTERM/SIGINT).
Resultados: JSONL en /home/arkantu/modelos-local/ninfer/bench-mistral5-muse-2026-12-21.jsonl
"""
import json, os, random, re, signal, subprocess, sys, time, urllib.request

ENG = "/home/arkantu/modelos-local/ninfer/bin/ninfer-all-2026-12-19.9/ninfer-serve"
MUSE_DIR = "/home/arkantu/modelos-local/ninfer/muse-glimmer-30b-nvfp4-v4"
MUSE_FILE = MUSE_DIR + "/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer"
NANO_DIR = "/home/arkantu/modelos-local/ninfer/mistral5-nano-95b-mxfp4-v4"
NANO_FILE = NANO_DIR + "/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer"
OUT = "/home/arkantu/modelos-local/ninfer/bench-mistral5-muse-2026-12-21.jsonl"
URL = "http://127.0.0.1:8090/v1/chat/completions"
KEY = "ninfer"
UNIT = "ninfer-bench-run"

ARMS = [
    dict(name="muse-default", model_id="muse-glimmer-1.5", wd=MUSE_DIR, model=MUSE_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--vision", "--spec", "dflash2",
                "--draft-tokens", "7", "--lookup-ngram", "8", "--max-concurrency", "1"]),
    dict(name="muse-nospec", model_id="muse-glimmer-1.5", wd=MUSE_DIR, model=MUSE_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--vision", "--spec", "none",
                "--max-concurrency", "1"]),
    dict(name="nano-default", model_id="nemochonk-nano", wd=NANO_DIR, model=NANO_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
                "--spec", "mtp", "--draft-tokens", "2", "--max-concurrency", "1"]),
    dict(name="nano-nospec", model_id="nemochonk-nano", wd=NANO_DIR, model=NANO_FILE,
         extra=["--max-context", "32768", "--no-thinking", "--expert-residency", "host",
                "--spec", "none", "--max-concurrency", "1"]),
]

WORDS = ("celula neurona axon dendrita sinapsis genoma variante proteina enzima receptor "
         "canal membrana nucleo mitocondria ribosoma transcripcion traduccion epigenetica "
         "fenotipo genotipo cobertura exon intron promotor enhancer regulacion").split()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def vram_used():
    o = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).stdout.strip()
    return int(o.splitlines()[0])


def wait_vram_below(limit, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if vram_used() < limit:
            return True
        time.sleep(2)
    return False


def stop_unit(name):
    run(["systemctl", "--user", "stop", name])
    time.sleep(1)


def wait_free_port(timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        o = run(["ss", "-Htn", "state", "established", "( sport = :8090 )"]).stdout
        if not o.strip():
            return True
        time.sleep(0.5)
    return False


def make_long_prompt(seed, n_words=6500):
    rng = random.Random(seed)
    ws = []
    for i in range(n_words):
        ws.append(rng.choice(WORDS))
        if i % 12 == 11:
            ws.append(".")
    return f"[espécimen {seed & 0xffffffff:08x}] " + " ".join(ws) + "\n\nResume el texto en una sola frase."


def stream_request(model_id, prompt, max_tokens, timeout=900):
    body = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    tlast = None
    ntok = 0
    usage = None
    text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c or r:
                    if ttft is None:
                        ttft = time.time() - t0
                    tlast = time.time() - t0
                    if c:
                        text.append(c)
                    ntok += 1
    total = time.time() - t0
    return dict(ttft_s=round(ttft, 3) if ttft else None,
                total_s=round(total, 3),
                last_token_s=round(tlast, 3) if tlast else None,
                chunk_tokens=ntok, usage=usage, sample="".join(text)[:200])


def launch(arm):
    cmd = ["systemd-run", "--user", "--unit=" + UNIT, "--collect",
           "--working-directory=" + arm["wd"],
           "--setenv=CUDA_VISIBLE_DEVICES=0", "--setenv=NINFER_LOG_LEVEL=info", ENG, arm["model"],
           "--model-id", arm["model_id"], "--host", "127.0.0.1", "--port", "8090",
           "--api-key", KEY, "--stats-port", "8091"] + arm["extra"]
    r = run(cmd)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        act = run(["systemctl", "--user", "is-active", UNIT]).stdout.strip()
        if act != "active":
            return False, time.time() - t0
        try:
            req = urllib.request.Request("http://127.0.0.1:8090/v1/models",
                                         headers={"Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=5) as r:
                if b'"id"' in r.read():
                    return True, time.time() - t0
        except Exception:
            pass
        time.sleep(3)
    return False, time.time() - t0


def journal_since(unit, since_epoch):
    o = run(["journalctl", "--user", "-u", unit, "--since", "@%d" % int(since_epoch), "--no-pager", "-o", "cat"])
    return [l for l in o.stdout.splitlines()]


def parse_reqdone(lines):
    res = []
    for l in lines:
        if "req#" in l and " done" in l:
            res.append(l.split("INFO", 1)[-1].strip())
        elif " req#" in l and " started" in l:
            res.append(l.split("INFO", 1)[-1].strip())
        elif "loaded" in l.lower() or "ready" in l.lower() or "weights" in l.lower():
            res.append(l.strip()[:220])
    return res


def restore():
    log("RESTORE qwen4...")
    stop_unit(UNIT)
    wait_vram_below(1500, 120)
    run(["systemctl", "--user", "start", "ninfer-qwen4"])
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            req = urllib.request.Request("http://127.0.0.1:8090/v1/models",
                                         headers={"Authorization": "Bearer ninfer"})
            with urllib.request.urlopen(req, timeout=5) as r:
                if b'"id"' in r.read():
                    log(f"qwen4 OK en {time.time()-t0:.0f}s")
                    return
        except Exception:
            pass
        time.sleep(5)
    log("qwen4 NO respondio en 10 min")


def on_signal(signum, frame):
    restore()
    sys.exit(130)


def main():
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    arms = ARMS
    if len(sys.argv) > 1:
        arms = [a for a in ARMS if a["name"] in sys.argv[1:]]
    log(f"parando ninfer-qwen4; VRAM antes={vram_used()} MiB")
    stop_unit("ninfer-qwen4")
    if not wait_vram_below(800, 120):
        log(f"AVISO: VRAM sigue en {vram_used()} MiB")
    wait_free_port()
    log(f"VRAM libre={vram_used()} MiB")

    for arm in arms:
        log(f"=== ARM {arm['name']} ===")
        ok, msg = launch(arm)
        if not ok:
            log(f"FALLO launch: {msg[:500]}")
            with open(OUT, "a") as f:
                f.write(json.dumps({"arm": arm["name"], "error": "launch: " + msg[:500]}) + "\n")
            continue
        t_launch = time.time()
        ready, dt = wait_ready(900)
        if not ready:
            j = run(["journalctl", "--user", "-u", UNIT, "--no-pager", "-o", "cat"]).stdout
            log(f"FALLO no ready ({dt:.0f}s). Journal:\n" + "\n".join(j.splitlines()[-25:]))
            with open(OUT, "a") as f:
                f.write(json.dumps({"arm": arm["name"], "error": "not ready",
                                    "journal_tail": j.splitlines()[-25:]}) + "\n")
            stop_unit(UNIT)
            wait_vram_below(1500, 120)
            continue
        vram_after_load = vram_used()
        log(f"READY en {dt:.0f}s, VRAM={vram_after_load} MiB")
        time.sleep(2)

        cases = [
            ("short", "Escribe un ensayo de unas 300 palabras sobre la costa cantábrica en invierno. Responde directamente, sin razonar.", 320),
            ("long8k", make_long_prompt(0xC0FFEE, 6500), 64),
        ]
        for cname, prompt, mt in cases:
            time.sleep(2)
            # prefijo unico para cache 0
            up = f"[bench {arm['name']} {cname} {time.time_ns()}] " + prompt
            t_req = time.time()
            try:
                r = stream_request(arm["model_id"], up, mt)
                r["ok"] = True
            except Exception as e:
                r = {"ok": False, "error": str(e)[:400]}
            time.sleep(1.5)
            lines = journal_since(UNIT, t_req - 0.5)
            jl = parse_reqdone(lines)
            rec = {"arm": arm["name"], "model_id": arm["model_id"], "case": cname,
                   "launch_ready_s": round(dt, 1), "vram_load_mib": vram_after_load,
                   "request": r, "journal": jl}
            log(f"  {cname}: ttft={r.get('ttft_s')} total={r.get('total_s')} usage={r.get('usage')}")
            for l in jl:
                if "done" in l:
                    log("   J: " + l)
            with open(OUT, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stop_unit(UNIT)
        wait_vram_below(1500, 180)
        time.sleep(2)
    restore()


if __name__ == "__main__":
    main()
