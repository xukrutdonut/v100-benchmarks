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

Medido con el servicio tal cual (tabla n-gram activa, `--spec none`, 400 tokens por petición,
`temperature 0.7`), leyendo el `decode tok/s` que reporta el propio motor:

| Tarea | decode |
|---|---:|
| prosa (ensayo, explicación) | **71,2 / 72,7 tok/s** |
| código (parser, LRU con docstrings) | **57,3 / 73,1 tok/s** |

El código largo baja porque el lookup n-gram acepta menos. RS con MTP 2 + suffix reporta
**84-96 tok/s** en el mismo tipo de tarea, así que **en decode gana RS** y **en prefill gana NInfer**:
el reparto es prefill 2,5× para NInfer, decode ~1,3× para RS.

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

## Pendiente

- El 4.500 declarado no aparece; techo medido 2.345 con Q4_K_M. Candidatos: artefacto NVFP4
  (W4A16 sobre HMMA.884) y/o SXM2 a 300 W.
- Decode con DFlash2/MTP en NInfer: falta el drafter en formato `.ninfer`.
