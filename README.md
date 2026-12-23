# V100 Benchmarks

Benchmarks y conclusiones de modelos y motores de inferencia en **1× NVIDIA Tesla
V100-PCIE-32GB** (Volta sm_70), setup Khazad-dum.

## Cómo elegir una carpeta

- **[workflow/](workflow/)** — batería de casos de uso reales (análisis de biblioteca PDF,
  edición de repos, consulta puntual) sobre el Qwen4-35B-A3B. **La más relevante si tu
  trabajo es contexto largo + edición de código.**
- **[rustingstrata/](rustingstrata/)** — RustingStrata (GGUF engine): bench sintético del
  Qwen4-35B-Q4_K_M (v1.5.1 → v1.5.2), barrido de decodificación especulativa (MTP/DFlash2)
  y **[prefill NInfer vs RustingStrata](rustingstrata/qwen4-ninfer-vs-rs-prefill.md)**
  (resumen: NInfer 2,3-2,35k tok/s a 84k de contexto frente a 936 de RS).
  Incluye **[Mistral 5 Nano (NemoChonk) en RS 1.8.8](rustingstrata/nemochonk-iq2xxs-rs188.md)**:
  mejor caso RS con IQ2_XXS + `STRATA_NEMO_FAST=1` = 289/237 tok/s prefill y 38-40 decode, ~5× por
  debajo de ninfer con el MXFP4; para Mistral 5 Nano gana ninfer.
- **[mistral5-nano-muse/](mistral5-nano-muse/)** — artefactos NInfer v4 nuevos: **Mistral 5 Nano**
  95B-A7B (expertos en RAM host, 40-47 tok/s decode, 1,35-1,41k prefill) y **Muse Glimmer 1.5 30B**
  NVFP4 (14-15 tok/s; NVFP4 sin tensor cores FP4 en Volta), frente a Qwen4-35B-A3B de referencia
  (97,6-99,9 tok/s decode, 1,82k prefill). Incluye [optimizacion-2026-12-21.md](mistral5-nano-muse/optimizacion-2026-12-21.md): barrido de flags de Nano con ninfer-all 2026-12-21.1 (mejor: host + ctx 32768 + MTP 2 = 53,3/45,2 tok/s) y re-bench de Qwen4 con 21.1 (prefill 13k 2,11k tok/s, +16 %).

## Histórico (motores ya retirados)

Las carpetas de los motores obsoletos se eliminaron para que el repo refleje solo el
estado actual; sus conclusiones quedan resumidas aquí y en [COMPARATIVO.md](COMPARATIVO.md).

- **1Cat-vLLM** — se probó (fork de vLLM orientado a Volta/SM70): decode inferior (81-92
  vs 130+ tok/s de ninfer), NaN con compressed-tensors, y su única ventaja (prefill
  14K-117K tok/s chunked) solo sirve en multi-GPU TP2/4. **Eliminado del deploy (2026-11-29).**
- **Lapilli (Basalt→Volta)** — se probó: máx. 28 tok/s y solo IQ packs; NVFP4 no funciona
  en V100. **Retirado por bajo rendimiento.**
- **ninfer (jimmymax)** — fork descartado (2026-11-28); ashal-liants cubre lo mismo con
  mejor decode MoE. Carpeta duplicada `jimmymax/` eliminada.

## Resumen ejecutivo

- **ninfer** es el runtime por defecto en la V100: dobla el decode de los MoE (~130 vs
  ~110 tok/s en el Qwen3.6-35B) a costa de parte del prefill.
- **RustingStrata** gana el prefill claramente (~1721 vs 284-766 tok/s en el Qwen3.6) y, con el
  **Qwen4-Q4 + MTP head Q8_0 (RS 1.7.0, 07-dic)**, también el decode (~132 tok/s bench / ~101 tok/s
  serve real; acceptance MTP 51-86 %), cerrando la brecha con ninfer.
- El **Qwen4-35B-A3B** corre coherente y completo en la V100 con RS 1.5.2 + el GGUF
  ggml-org (tabla n-gram integrada); los packs UD degeneran.

## Hardware / Entorno

| Componente | Valor |
|---|---|
| GPU | 1× Tesla V100-PCIE-32GB (SM70), interfaz OCuLink (eGPU) |
| CPU | Intel Core Ultra 9 285H (16 cores P+E) |
| Driver / CUDA | 580.178.04 / contenedor `nvidia/cuda:12.8.1` (NVRTC = sm_70) |
| Motores | RustingStrata (GGUF), ninfer (artefactos `.ninfer`, fork ashalliants) |