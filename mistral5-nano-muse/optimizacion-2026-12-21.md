# Optimización de Mistral 5 Nano y re-bench de Qwen4 con ninfer-all 2026-12-21.1

Mismo protocolo que el bench inicial (greedy, streaming con usage, prefijo único, `cache 0`, una
petición a la vez, reproducción `ninfer-qwen4` parada durante cada brazo). Motor nuevo:
**ninfer-all 2026-12-21.1** (`7de0de8`, CUDA 12.9 sm60-89; sha256 del paquete
`f81d188f…605dce3`). Casos: `short` (ensayo ~300 palabras, 320 tok), `arith` (17×23+5, 192 tok),
`long8k`/`long13k` (documento único de 6.500 palabras, 64 tok), `long84k` (~90k tok, 24 tok).

## Mistral 5 Nano 95B-A7B (host experts) — barrido de flags

| Brazo | Extra sobre host/MTP/ctx 32768 | short decode | arith decode | long8k decode | long8k prefill |
|---|---|---:|---:|---:|---:|
| **n211-base** | — (`--spec mtp --draft-tokens 2`) | **53,3** | **50,0** | 45,2 | 1,36k |
| n211-ctx64 | `--max-context 65536` | 50,2 | 39,6 | 43,3 | 1,36k |
| n211-nospec | `--spec none` | 45,6 | 40,3 | 39,7 | 1,43k |
| n211-mtp3 | `--draft-tokens 3` | 44,3 | 46,2 | 41,6 | 1,37k |
| n211-dma0 | `--expert-dma-share 0` | 48,5 | 47,9 | 47,7 | 1,36k |
| n211-dma1 | `--expert-dma-share 1` | 30,7 | 18,5 | 21,3 | 1,35k |
| n211-adaptive | `--expert-cache-adaptive` | no arranca | — | — | — |

- Mejor config práctica: **`--expert-residency host --max-context 32768 --no-thinking --spec mtp --draft-tokens 2 --max-concurrency 1`**
  (sin `--vision`). El motor 21.1 da ~+13 % sobre 19.9 (46,9→53,3 short; 39,5→45,2 long).
- MTP 2 sí aporta con 21.1 (+17 % sobre `--spec none`); mtp 3 empeora (aceptación 30-36 %).
  `--expert-dma-share 0` sube el prompt largo (47,7) pero baja el corto; `1` es desastroso (GPU
  hace toda la transferencia, CPU ociosa). ctx 65536 no compensa (menos caché de expertos).
- Sigue por debajo del autor (V100 SXM2 300 W, 19.10, ctx 65536: 64,8 sin draft / 78,7 con 2
  drafts): tarjeta PCIe 250 W, ECC activo (~12 % de banda) y prompt con razonamiento.

## Qwen4-35B-A3B con ninfer-all 2026-12-21.1 (flags de producción)

| Brazo | short (TTFT · prefill · decode) | long13k (TTFT · prefill · decode) | long84k (90,6k: TTFT · prefill · decode) |
|---|---|---|---|
| q211-prodlike (`--spec mtp --draft-tokens 3`) | 203 ms · 410 · 95,3 | 6,4 s · **2,11k** · 99,2 | 46,5 s · 1,95k · 84,6 |
| q211-nospec | 197 ms · 422 · 89,1 | 6,1 s · **2,23k** · 82,4 | 43,1 s · 2,10k · 74,2 |
| build 2026-12-13 (referencia misma sonda) | 340 ms · 233 · 97,6 | 7,5 s · 1,82k · 99,9 | — (84k previo MTP3: 2,02-2,07k) |

- 21.1 mejora el prefill a 13,5k (~+16 %), el TTFT corto (203 vs 340 ms) y empatan decode y el
  prefill a 90k. Sin petición de actualizar producción; `ninfer-qwen4` sigue en 12-13.
