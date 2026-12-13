# Prefill: RustingStrata 1.8.4 vs NInfer (ninfer-all 2026-12-04.2) — 13-dic-2026

Misma tarjeta (Tesla V100-PCIE-32GB, OCuLink), mismo modelo base (Qwen4-35B-A3B, GGUF
UD-Q4_K_M), mismos prompts sintéticos deterministas, `max_tokens=1`, `temperature=0`.

## Artefactos y arranque

- RS: contenedor `rs-serve`, `--ctx 262144 --kv f16 --cache-ram 24576 --mtp 2 --spec-type suffix`,
  antiloop `--presence-penalty 1.5 --repeat-penalty 1.1 --penalty-last-n -1 --dry-multiplier 0.8 --max-tokens 16384`.
- NInfer: `ninfer-linux-x64-cuda12.9-sm70-75-80-86-89-e6260205932d/ninfer-serve` con
  `Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer` + `Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer`
  (`--ngram-table`, sha256 `3e80ff27…`; sin ella el motor **falla al arrancar**),
  `--max-context 262144 --prefill-chunk 4096 --prefill-cublas --spec none --no-thinking`.

## Prefill (tok/s)

| Prompt | RS 1.8.4 | NInfer | Delta |
|---|---:|---:|---:|
| 5.148 tok | 1.534,7 | 1.698-1.734 | +11-13 % |
| 20.874 tok | 1.551,9 | 2.261-2.350 | +46-51 % |
| 84.092 tok | 936,4 | 2.313-2.345 | **+147-150 % (2,5×)** |

Barrido de `--prefill-chunk` (NInfer): 4096 = 1.734/2.350/2.339 · 8192 = 1.713/2.283/2.345 ·
16384 = 1.724/2.274/2.313. Todo dentro del ruido: el techo es del kernel, no del troceado.

## Decode

Medido con el servicio tal cual, 400 tokens por petición, `temperature 0.7`, leyendo el
`decode tok/s` y la aceptación que reporta el propio motor.

**Sin especulación (`--spec none`, lookup n-gram activo):**

| Tarea | decode |
|---|---:|
| prosa (ensayo, explicación) | 71,2 / 72,7 tok/s |
| código (parser, LRU con docstrings) | 57,3 / 73,1 tok/s |

**Con el bloque MTP del artefacto (`--spec mtp --draft-tokens 3`):**

| Tarea | decode | MTP aceptado |
|---|---:|---:|
| prosa (ferrocarril) | 84,7 | 198/603 (32,8 %) |
| prosa (ADN) | 93,0 | 214/555 (38,6 %) |
| código (parser) | 116,7 | 251/444 (56,5 %) |
| código (LRU + tests) | **131,0** | 265/399 (66,4 %) |

MTP sube el decode un 20-80 % y **supera a RS** (84-96) en todas las tareas. El n-gram lookup
queda inactivo con MTP ("copy proposals are not available for it"), así que la tabla solo sirve
en modo `--spec none`.

**DFlash2 no es aplicable a este artefacto**: el `conversion.json` declara componentes
`text, ngram, vision, mtp` (sin drafter), y este build limita `--spec dflash2` a Flash-Next e
Inkling 2 "whose artifact has that drafter". Para Qwen4 el camino especulativo es MTP.

Reparto final: **prefill 2,5× para NInfer** (2.313-2.345 vs 936 a 84k) y **decode también para
NInfer con MTP** (85-131 vs 84-96 de RS).

## Temperatura y potencia

Cerrando el run de 84k: RS **81 °C / 930 MHz / 84 W** (PL 120 W, guardián recortando);
NInfer **75-77 °C / 1.230-1.275 MHz / 63-66 W**. Más trabajo con menos vatios.

## Trampas encontradas

- El artefacto **exige la tabla n-gram** (`--ngram-table`); sin ella el arranque aborta. La que
  empareja con este Q4_K_M es la **IQ4_NL** (10,7 GiB), no BF16 ni Q8_0 (comparar el sha del
  `conversion.json`).
- El binario 0.23.0 asha **no arranca en el host** (`libavformat.so.60`); el build de
  `ninfer-all` (2026-12-04.2, shared-runtime-v1) sí, sin librerías faltantes.
- Sin `--no-thinking` todo el presupuesto se va en `reasoning_content` y `content` sale vacío.
- `--reasoning-loop off|stop|conclude` existe en NInfer (cada 512 tokens de pensamiento comprueba
  si repite pasajes). RS no lo tiene; su equivalente es DRY + presence penalty.

## Versiones del motor (A/B, mismos flags `--spec mtp 3`)

| | `2026-12-04.2` | `2026-12-13.5` |
|---|---:|---:|
| prefill 5,1k | 1.591 | 1.497 |
| prefill 20,9k | 2.053 | 2.075 |
| prefill 84,1k | 2.022 | 2.068 |
| decode prosa 1 | 84,7 | **94,7** |
| decode prosa 2 | 93,0 | **111,8** |
| decode código 1 | 116,7 | **120,3** |
| decode código 2 | 131,0 | **136,4** |

Prefill empata y decode sube en las cuatro: `2026-12-13.5` (release del 13-dic) es el que
sirve. Nota: **MTP cuesta ~10 % de prefill** (84k: 2.02-2.07k con MTP frente a 2.31k con
`--spec none`).

## Pendiente

- El 4.500 declarado no aparece; techo medido 2.345 con Q4_K_M. Candidatos: artefacto NVFP4
  (W4A16 sobre HMMA.884) y/o SXM2 a 300 W.
- Decode con DFlash2/MTP en NInfer: falta el drafter en formato `.ninfer`.
