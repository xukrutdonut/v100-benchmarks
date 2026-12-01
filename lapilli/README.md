# Lapilli (Basalt→Volta) en 1× V100 — Benchmarks y conclusiones (setup Khazad-dum)

Pruebas reales de **[Lapilli](https://github.com/chris83-dev/lapilli-v100)** (`lapilli-v100:0.8.0`,
CUDA 12.8.1, sm_70) — el port de **Basalt** a Volta — en una única Tesla V100-PCIE-32GB.
Objetivo: determinar si Lapilli aporta sobre el motor actual del homelab (**ninfer**, :8090) y
qué packs corren de verdad en esta tarjeta.

## Hardware / Entorno

| Componente | Valor |
|---|---|
| GPU | 1× Tesla V100-PCIE-32GB (SM70), interfaz OCuLink |
| CPU | Intel Core Ultra 9 285H (16 cores P+E, **sin AVX-512**, governor default `powersave`) |
| Driver / CUDA | 580.178.04 / 12.8.1 (imagen Docker `lapilli-v100:0.8.0`) |
| RAM | 91 GB (Flash cosume 37.5 GB de expertos) |
| Comparación | ninfer (motor propio, :8090, ~130 tok/s en qwen35b-A3B) |

## HALLAZGO CLAVE — en Volta solo corren packs cuantizados IQ, no NVFP4-F8

**Los packs NVFP4/QUASAR-F8 NO cargan en la V100.** Todos dan:
```
window gemm: occupancy: no kernel image is available for execution on the device
```
La window_gemm (productos contra matrices FP8 E4M3) no tiene kernel sm_70; el motor aborta
explicitamente ("F8 or NVFP4 planes need compute capability 10"). El adapter `f8_to_q8` de qwen35
no degrada todas las matrices. **Verificado empíricamente** con:

| Pack | tamaño | Carga en V100 |
|---|---|---|
| Qwen3.8-27B-QUASAR-NVFP4 | ~20 GB | ❌ window gemm: no kernel image |
| Inkling-2-Mini-NVFP4-DQ8 | ~19 GB | ❌ (si intenta cargar) |
| Gemma-4-26B-A4B-NVFP4-F8 | ~20 GB | ❌ |
| DaisyRose-27B-NVFP4 (convertido local, 22.1 GB) | — | ❌ window gemm (Gated DeltaNet/F8) |
| **Qwen3.8-Flash-Next UD-IQ3_XXS** | **~82 GB** | ✅ **SÍ carga** |

**Regla**: en una V100 sola, Lapilli sirve **packs cuantizados IQ** (`IQ3_*/IQ*`), no NVFP4-F8.
Específicamente el Flash-Next `UD-IQ3_XXS` (~87 GB) cargó a 31.5 GB VRAM + 37.5 GB RAM de expertos.
> Nota: los packs NVFP4 "single-card" del README de Lapilli (27B, Inkling, Gemma) parecen pensados
> para Blackwell; en Volta necesitan variante IQ, que esos repos no publican.

## Resultados (1× V100, Flash-Next IQ3_XXS, resident+mmap experts, kv int8, ctx 32768-65536)

### Batería limpia (cada caso: 2 warmups + 2 mediciones, mediana) — 2026-12-01

| Caso | Decode (med) | TTFT (med) |
|---|---|---|
| Prompt corto (fMRI) | **28.1 tok/s** | 2.8 s |
| Prompt largo (ensayo 400 palabras) | **25.6 tok/s** | 4.3 s |
| Código (kadane) | **23.9 tok/s** | 4.7 s |
| Corto + thinking medium | 28.0 tok/s | 3.2 s |
| Largo + thinking medium | 26.4 tok/s | 4.2 s |
| **Tool-calling nativo** | ✅ ok | args `{"city":"Valencia"}` |

### Runs aislados (warm, 256 tok, 1 stream)

| Config | Decode |
|---|---|
| Baseline powersave (primer run caliente) | 40-53 tok/s |
| Governor `performance` | 28-34 tok/s (NO mejoró → el cuello no es la frecuencia CPU) |
| Think medium (aislado) | 28.8 tok/s |

El serve log confirmaba durante la generación: `hit=93.9-96.5%` (caché de expertos casi perfecta),
`pcie=0.0%` (nada por PCIe), GPU a 1380 MHz / 127 W / 57 °C **sin throttle térmico**.

### Prefill por tamaño de prompt (MTP spec 8, Flash IQ3_XXS) — 2026-12-01

| Prompt | Prefill | TTFT |
|---|---|---|
| ~1.8k tok | **199 tok/s** | 9.3 s |
| ~7.3k | **392 tok/s** | 18.7 s |
| ~18k | **730 tok/s** | 25.2 s |
| ~37k | **768 tok/s** | 48.0 s |

El prefill *escala con el batch* (el coste fijo se amortiza); decode estable ~50-56 tok/s en todos.
Referencias del homelab: ninfer 284-766 tok/s; Strata 679 tok/s a 20k → **Lapilli está a la par en
prefill (730-768 tok/s a gran escala)**, y pierde en decode (offload de expertos a RAM).

## Veredicto

- **Lapilli SÍ funciona en V100**, pero solo con packs IQ (Flash-Next IQ3_XXS). El NVFP4-F8 (la mayoría
  de los packs promocionados) está bloqueado en Volta por falta del kernel de window_gemm fp8.
- **El rendimiento ~26 tok/s no compite con ninfer en esta máquina**: ninfer saca **~130 tok/s** del
  qwen3.8-35b-A3B en la misma tarjeta. El Flash-Next es un MoE gigante (expertos en RAM),
  ejecutado en una CPU móvil sin AVX-512; ahí está el tope.
- **Tool-calling funciona nativo** (OpenAI-compatible) — el único punto donde Lapilli/Flash aporta
  algo que ninfer no cubre con ese modelo específico.
- **Coste**: ~70 GB de packs NVFP4 descargados inservibles en V100 (limpiar), +82 GB del Flash útil.

**Recomendación**: ninfer sigue siendo el motor por defecto del homelab para velocidad. Lapilli queda
para quien quiera el Flash-Next con tool-calling, aceptando ~26 tok/s. No pidió de 1Cat ni vLLM.

## Reproducir

```bash
# build (imagen lapilli-v100:0.8.0) — CUDA 12.8.1, sm_70, sin GPU
cd lapilli-src && docker build --build-arg CUDA_TAG=12.8.1 -t lapilli-v100:0.8.0 .

# servir el Flash-Next IQ3_XXS (config v2, resident+mmap experts, kv int8)
docker compose up -d   # puerto 8080, CDI GPU, /data + /models

# batería de tests
python3 test_clean.py --out results/lapilli_batt_clean.md
# bench diferencial OpenAI-compatible (Lapilli :8080 vs ninfer :8090)
python3 bench.py
```
