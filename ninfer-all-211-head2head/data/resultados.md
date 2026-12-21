# Head-to-head ninfer-all 2026-12-21.1 — Mistral 5 Nano vs Qwen4-35B-A3B (V100)

Generado 2026-12-21 18:35:27 CET por bench_head2head.py (mismo probe: prefijo unico -> cache 0, greedy, streaming, 1 peticion en vuelo).

| arm | caso | métricas (journal req#done) |
|---|---|---|
| nano211 | short | TTFT 2.2s | prefill 25.5 tok/s | decode 51.6 tok/s | mtp 126/322 (39.1%) | out 320 tok, cache 0 |
| nano211 | arith | TTFT 1.9s | prefill 24.3 tok/s | decode 54.5 tok/s | mtp 15/26 (57.7%) | out 28 tok, cache 0 |
| nano211 | long8k | TTFT 8.8s | prefill 1.43k tok/s | decode 48.1 tok/s | mtp 29/66 (43.9%) | out 64 tok, cache 0 |
| qwen4211 | short | TTFT 203 ms | prefill 406.2 tok/s | decode 68.4 tok/s | mtp 115/597 (19.3%) | out 320 tok, cache 0 |
| qwen4211 | arith | TTFT 179 ms | prefill 408.4 tok/s | decode 74.6 tok/s | mtp 2/6 (33.3%) | out 4 tok, cache 0 |
| qwen4211 | long8k | TTFT 6.7s | prefill 2.03k tok/s | decode 107.8 tok/s | mtp 35/81 (43.2%) | out 64 tok, cache 0 |

Flags: nano = host experts, ctx 32768, MTP 2, conc 1 (mejor config del barrido 21.1);
qwen4 = flags de producción (ngram table, ctx 262144, MTP 3, conc 4) sobre 21.1.
