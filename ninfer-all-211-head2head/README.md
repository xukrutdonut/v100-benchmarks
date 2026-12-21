# ninfer-all 21.1 — head-to-head Mistral 5 Nano vs Qwen4-35B-A3B (V100)

Bench limpio (2026-12-21) con el motor **ninfer-all 2026-12-21.1** y el mismo probe para los dos
brazos: prefijo único por petición (cache 0), greedy, streaming, 1 petición en vuelo.

| brazo | modelo | flags |
|---|---|---|
| `nano211` | Mistral 5 Nano 95B-A7B MXFP4 (v4) | `--expert-residency host --max-context 32768 --no-thinking --spec mtp --draft-tokens 2 --max-concurrency 1` |
| `qwen4211` | Qwen4-35B-A3B UD-Q4_K_M (v3) | flags de producción: ngram table, `--max-context 262144 --prefill-chunk 4096 --prefill-cublas --no-thinking --reasoning-loop conclude --spec mtp --draft-tokens 3 --max-concurrency 4` |

Casos: `short` (320 tok), `arith`, `long8k` (~12,5k tokens de prompt, 64 tok de salida).

Resultados en [data/resultados.md](data/resultados.md); JSONL crudo (con journal del engine y startup)
en `data/bench-head2head-2026-12-21.jsonl`. Script: `bench_head2head.py` (orquestador systemd-run:
para `ninfer-qwen4`, lanza cada brazo, mide y restaura producción al final).
