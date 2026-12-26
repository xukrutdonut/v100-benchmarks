# Actualizaciones de motores V100 y bench (26-dic-2026)

Bench realizado el 25-26 de diciembre de 2026 en la V100 32 GB (misma máquina, mismo
protocolo, prompts nuevos deterministas: prefill sintético 5k/21k/84k con `max_tokens=1`;
decode 400 tokens, `temperature=0.7`, prosa "ferrocarril" y código "LRU + tests").
Métricas del cliente por HTTP: `tok/s = tokens / wall`; entre paréntesis, el
`predicted_per_second` que reporta el motor. Añadido también `acceptance` de drafts.

## Versiones

- **NInfer**: de `2026-12-21.1` a **`2026-12-25.13+fad0aa3`** (iamwavecut/ninfer-all,
  paquete linux-x64-cuda12.9-sm60-61-70-75-80-86-89, sha256 verificado, unidad
  `~/.config/systemd/user/ninfer-v100.service` apuntando al nuevo binario).
- **RustingStrata**: de `1.8.8` a **`1.8.9`** (binario del release, backup `rustingstrata.1.8.8.bak`).
- **drcain1/ninfer-volta** (build local, branch `volta`, commit `cf03234`):
  compilado con CUDA 12.8 sm_70 en contenedor (`ninfer-volta:local` es el build; el
  ejecutable queda en `~/workspace/ninfer-volta/build/v100-release/apps/ninfer-serve`).
  El primer intento falló con segfault de nvcc en
  `softmax_attention/dense/causal_cache/fp8/launch.cu`; el reintento incremental con
  `--parallel 4` terminó OK.

## Tabla A — Qwen4-35B-A3B (mismos artefactos NInfer, MTP 3)

| Motor / artefacto | Prefill 5k | 21k | 84k | Decode prosa | Decode código | Aceptación |
|---|---:|---:|---:|---:|---:|---:|
| NInfer 21.1 — UD-Q4_K_M | 2.088 | 2.256 | 2.083 | 79,6 (83,2) | 126,2 (133,6) | 32,5 % / 72,2 % |
| NInfer 25.13 — UD-Q4_K_M | 2.139 | 1.546* | 2.026 | 85,1 (88,1) | 119,7 (131,9) | 32,8 % / 67,4 % |
| NInfer 25.13 — GSQ-RCO Q4_K_S (MTP 3) | 2.460 | 2.476 | 2.328 | 97,5 (100,3) | 145,4 (154,0) | 38,6 % / 75,7 % |
| NInfer 25.13 — GSQ-RCO Q4_K_S (DFlash2 6, p_min 0,6) | 1.927 | 1.607 | 2.315 | 87,8 (90,0) | 147,2 (156,4) | 14,6 % / 45,5 % |
| RustingStrata 1.8.9 — Qwen4 GGUF Q4_K_M | 1.620 | 1.596 | 1.156 | 51,6 (73,3) | 87,1 (93,8) | 38,0 % / 64,3 % |
| **ninfer-volta MTP 3 — Unbound V100 v2.0** | **4.633** | **4.421** | **3.940** | **119,9 (122,0)** | **188,8 (194,4)** | 37,6 % / 78,2 % |
| **ninfer-volta DFlash2 7 — Unbound V100 v2.0** | **4.711** | **4.526** | **4.269** | **123,8 (126,0)** | **231,7 (239,7)** | 24,3 % / 48,7 % |

\* Run con la GPU a 1.230 MHz y 81 °C; el resto de prefill de NInfer 25.13 se midió a
1.290–1.380 MHz (el cortafuegos térmico de NInfer/borde de 80 °C provoca esta dispersión).
En RustingStrata el decode reportado por el motor (73,3 / 93,8) excluye el prefill de la
petición; el "efectivo" pared (51,6 / 87,1) lo incluye.

## Notas de configuración

- NInfer 25.13: preset de producción (contexto 262144, `prefill-chunk 4096`,
  `prefill-cublas`, `spec mtp --draft-tokens 3`, `no-thinking`, `reasoning-loop conclude`,
  `max-concurrency 4`, tabla n-gram IQ4_NL). Para Q4_K_S y DFlash2: mismo preset con
  `--spec dflash2 --draft-tokens 6 --draft-min-p 0.6` y `--max-concurrency 4`.
- ninfer-volta: config recomendada del README (`--prefill-chunk 8192`, `--kv-dtype fp8`,
  `--linear-state-dtype fp32`, `--ple-placement auto`, `--host-cache-capacity 0B`,
  `--memory-headroom 512MiB`, `--context-capacity auto`, `--cuda-graph`, `--prefix-reuse`,
  `--max-concurrency 4`, `--proposal-head optimized`, `--no-thinking`, `--vision
  --vision-memory-budget 1GiB`, `--gpu-timing`), con el artefacto compatible que publica
  el autor: `drcain/Qwen4-35B-A3B-Unbound-NInfer-V100`
  (`qwen4_35b_a3b_unbound.ninfer`, 31,86 GiB, texto+visión+MTP 1207+DFlash2).
- RustingStrata 1.8.9: perfil `current` (`--mtp 2`, `--ctx 262144`, `--kv f16`,
  `--cache-ram 24576`, penalizaciones de `rs-serve-profile.sh`) sobre el GGUF
  `qwen4-35b-a3b-q4km-ggml` montado desde `/mnt/data`.

## Hallazgos

1. **NInfer 25.13 vs 21.1**: empate técnico; +6 % decode en prosa, código igual, prefill
   dentro del ruido térmico. El 21k de 25.13 salió lastrado por reloj bajo (1.230 MHz).
2. **RustingStrata 1.8.9 vs 1.8.4 (13-dic)**: prefill 84k sube de 936 a **1.156 tok/s**
   (+23 %); 5k de 1.535 a 1.620 (+6 %). En decode sigue por debajo de NInfer.
3. **DFlash2 en NInfer-all (Q4_K_S)**: no gana al MTP afinado — prosa 87,8 vs 97,5 %,
   código empatado (147,2 vs 145,4), aceptación mucho menor (14,6 % vs 38,6 % en prosa).
   Más drafts (1.260/642) no compensaron.
4. **ninfer-volta**: es el más rápido con diferencia. En su artefacto Unbound:
   prefill 4.633–4.711 tok/s a 5k (4.269 a 84k), ~2× cualquier NInfer-all;
   decode 188,8 tok/s código con MTP 3 y **231,7 tok/s con DFlash2 7** (239,7 motor),
   en línea con las cifras del README (231,6 código DFlash2). En prosa, DFlash2 7
   (123,8) también supera ligeramente a MTP 3 (119,9). El prefill propio medido desde
   cliente se queda ~15-20 % por debajo del README (5.100–5.585) por medición
   cliente (+HTTP) y relojes 1.162–1.320 MHz en vez de los 1.053 MHz de su setup.
5. **Compatibilidad de artefactos**: los `.ninfer` de WaveCut (NInfer-all) no los carga
   ninfer-volta (`components must contain text`), y el v3 upstream de drcain
   (`unbound.ninfer`) no lo carga NInfer-all (`unknown member attention_bias`). Cada
   motor necesita su artefacto; la comparación de motores es con artefactos distintos
   (Unbound NVFP4/FP8-W4A16 vs UD-Q4_K_M / GSQ-RCO Q4_K_S de NInfer-all).

## Ficheros

- `bench_openai_probe.py` — probe común (prefill sintético + decode).
- `ninfer-2026-12-21.1.json`, `ninfer-2026-12-25.13.json`, `rs-1.8.9.json`,
  `ninfer-25.13-q4ks-mtp3.json`, `ninfer-25.13-q4ks-dflash2.json`,
  `volta-unbound-mtp3.json`, `volta-unbound-dflash2.json`.
- Logs de servidor (no versionados): `*.log` en este directorio.
