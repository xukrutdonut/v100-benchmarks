# Comparativo de Motores — 1× Tesla V100-PCIE-32GB (SM70)

**Setup:** Khazad-dum, OCuLink eGPU, Intel Core Ultra 9 285H, CUDA 12.8.1, driver 580.178.04

---

## Resumen ejecutivo

| Motor | Tipo | Mejor decode | Mejor prefill | Estado |
|---|---|---|---|---|
| **ninfer (ashalliants)** | ninfer fork | **127.8 tok/s** (qwen3.6-35b-a3b) | ~284-766 | ✅ Motor principal |
| **RustingStrata** | GGUF (Rust/NVRTC) | **114 tok/s** (qwen3.6-35b) | **2730 tok/s** (pp4096) | ✅ Motor GGUF/backup |
| ~~1Cat-vLLM~~ | vLLM fork | 92 tok/s | 117K tok/s | ❌ Eliminado (2026-11-29) |
| ~~Lapilli~~ | Basalt→Volta | 28 tok/s | N/A | ❌ Retirado |
| ~~ninfer (jimmymax)~~ | ninfer fork | 136.7 tok/s (gemma-4-26B) | 605 tok/s | ❌ Eliminado (2026-11-28) |

---

## 1. Rendimiento decode (tok/s) — modelos comparables

| Modelo | ninfer (ashalliants) | RustingStrata | 1Cat (retirado) | jimmymax (retirado) |
|---|---|---|---|---|
| **qwen3.6/38-35B-A3B** (MoE) | **127.8** | 110-114 | 81-92 | 129.1 |
| **gemma-4-26B-A4B** | — | — | — | 136.7 |
| **qwen3.8-27b** | **35.2** | — | — | 14.9 |
| **Inkling-2-Mini** (q8) | **73.0** | 36-43 | — | — |

**Conclusión:** ninfer (ashalliants) es el más rápido en decode de MoE 35B (~127.8 tok/s);
RustingStrata queda a ~15% (110-114) pero es el mejor GGUF.

## 2. Rendimiento prefill (tok/s)

| Motor | Prompt corto (512) | Prompt largo (4096) |
|---|---|---|
| **RustingStrata** | **1721** | **2730** |
| ninfer (ashalliants) | ~284-766 | — |
| 1Cat (retirado) | 14.1K (chunked) | 117K |
| Lapilli (retirado) | 199 | 730 |

**Conclusión:** RustingStrata gana el prefill en GGUF (~1721-2730 tok/s, 3-6× ninfer);
ninfer compensa con mejor decode. 1Cat solo dominaba el prefill en multi-GPU (ya eliminado).

---

## 3. Veredicto por escenario (1× V100)

### Single-stream decode
1. **ninfer (ashalliants)** — mejor decode MoE (127.8 tok/s), carga Inkling, tool-calling OK
2. **RustingStrata** — mejor GGUF, ~15% más lento, gana en prefill

### Prefill / contexto largo
1. **RustingStrata** — 1721-2730 tok/s en GGUF
2. **ninfer** — pasa aquello que no entra en el decode

### Inkling-2-Mini
1. **ninfer (ashalliants)** — 73 tok/s (el único motor que lo sirve bien en V100)
2. **RustingStrata** — 36-43 tok/s (~3× más lento)

---

## 4. Decisiones tomadas

| Decisión | Razón |
|---|---|
| **Eliminar 1Cat-vLLM** | Decode inferior (81-92 vs 130+), NaN en compressed-tensors, solo útil en multi-GPU |
| **Eliminar Lapilli** | Rendimiento muy bajo (23-28 tok/s), NVFP4 no funciona en V100 |
| **Eliminar ninfer (jimmymax)** | Fork descartado (2026-11-28); ashal-liants cubre lo mismo con mejor decode MoE |
| **Motor principal: ninfer (ashalliants)** | Mejor decode, carga Inkling, tool-calling |
| **Motor GGUF/backup: RustingStrata** | Mejor prefill y única vía GGUF fiable (Qwen4 incluido) |

---

## 5. Configuración recomendada para Khazad-dum (1× V100)

```
Motor principal : ninfer (ashalliants)     → :8090
Motor GGUF/backup: RustingStrata           → :8080
NO usar         : 1Cat-vLLM, Lapilli, jimmymax (eliminados/retirados)
```

> **Qwen4-35B-A3B (2026-12-05):** corre coherente y completo en la V100 con **RustingStrata
> 1.5.2 + GGUF ggml-org** (tabla n-gram integrada): decode 83.9/80.0, prefill 1513/1946.
> Los packs UD degeneran. Ver [rustingstrata/README.md](rustingstrata/README.md) y
> [workflow/README.md](workflow/README.md).
>
> **Mistral 5 Nano / NemoChonk 95B-A7B (2026-12-21):** gana **ninfer-all 2026-12-21.1 con el
> artefacto MXFP4 y expertos en RAM host** (`--expert-residency host --spec mtp --draft-tokens 2
> --no-thinking --max-concurrency 1 --max-context 65536`): 53,3/45,2 tok/s decode y 1,36-1,43k
> tok/s de prefill largo. RustingStrata 1.8.8 con el GGUF IQ2_XXS (`STRATA_NEMO_FAST=1`) solo
> alcanza 289/237 prefill y 38-40 decode (~5× menos en prefill) y además ignora MTP y el cuant
> es menos fiel. Ver [rustingstrata/nemochonk-iq2xxs-rs188.md](rustingstrata/nemochonk-iq2xxs-rs188.md)
> y [mistral5-nano-muse/optimizacion-2026-12-21.md](mistral5-nano-muse/optimizacion-2026-12-21.md).
> Motores alternativos descartados para este modelo en V100: **Magnitude** (CUDA solo Ampere+; la
> V100 no tiene ICD Vulkan) y sus GGUF (MXFP4 58,5 GB no cabe; IQ2_XXS 29,7 GB es peor que el MXFP4).