# Bench V100 (ninfer-all 2026-12-19.9) — 2026-12-21

Protocolo: greedy (temperature 0), streaming OpenAI con `stream_options.include_usage`, prefijo único
por petición (journal `cache 0 (0.0%)`), una petición a la vez, `--max-context 32768 --no-thinking
--max-concurrency 1`; producción `ninfer-qwen4` parada durante cada brazo y restaurada al final
(VRAM a 0 antes de cargar; 4 MiB). Cifras = campos `prefill`/`decode`/`TTFT` de la línea
`req#N done` del journal del motor. Corto = ensayo ~300 palabras (prompt 55–199 tok, salida 320);
largo = documento único de 6.500 palabras (prompt 12,5–13,5k tok, salida 64).

| Modelo / config | Carga | VRAM (MiB) | Corto: TTFT · prefill · decode | Largo ~13k: TTFT · prefill · decode |
|---|---|---|---|---|
| **Mistral 5 Nano** 95B-A7B host experts, mtp 2 | 193–225 s | 31.984 (casi lleno) | 2,3 s · 24 tok/s · **46,9 tok/s** (mtp 51,6%) | 9,3 s · 1.350 tok/s · **39,5 tok/s** (mtp 43,9%) |
| **Mistral 5 Nano** host, `--spec none` | 193 s | 31.966 | 2,2 s · 26 tok/s · 45,9 tok/s | 8,9 s · 1.410 tok/s · 41,4 tok/s |
| **Muse Glimmer 1.5 30B** dflash2 (7 drafts + lookup 8) | 48 s | 21.410 | 0,57 s · 347 tok/s · 13,5 tok/s (dflash2 6,4%) | 22,3 s · 593 tok/s · 17,9 tok/s (13,1%) |
| **Muse Glimmer 1.5 30B** `--spec none` | 45 s | 19.386 | 0,54 s · 373 tok/s · **15,2 tok/s** | 22,2 s · 596 tok/s · 14,1 tok/s |
| Qwen4-35B-A3B Q4_K_M (producción, mtp 3, device) | — | 31.522 | 0,34 s · 233 tok/s · 97,6 tok/s | 7,5 s · 1.820 tok/s · 99,9 tok/s |

Notas:
- Nano `--no-thinking` = low effort y **sigue razonando**: 214/320 tokens de `reasoning` en el corto y
  63/64 en el largo; el TTFT de 2,3 s en 55 tokens es el coste de los expertos en RAM host (prefill
  por capas con transferencias). Prefill largo bueno: 1,35–1,41k tok/s. VRAM al borde (31,9 de 32,8
  GiB). Con MTP/decode el borrador apenas ayuda (51,6% corto, 43,9% largo).
- Muse: NVFP4 sin tensor cores FP4 en Volta → decode ~14–15 tok/s (~6-7× más lento que Qwen4 en
  device), prefill 350–600 tok/s. DFlash2 rinde peor que sin draft (aceptación 6–13%): no usarlo en
  V100. `--no-thinking` sí evita razonamiento (0 tokens de reasoning).
- Ficheros: artefactos verificados por sha256 contra HF antes del bench (Nano 61.109.582.336 B;
  Muse 19.305.465.860 B; ambos `NINFER v4`). Datos completos en
  `data/bench-mistral5-muse-2026-12-21.jsonl`.
