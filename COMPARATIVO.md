# Comparativo de Motores — 1× Tesla V100-PCIE-32GB (SM70)

**Setup:** Khazad-dum, OCuLink eGPU, Intel Core Ultra 9 285H, CUDA 12.8.1, driver 580.178.04

---

## Resumen ejecutivo

| Motor | Tipo | Mejor decode | Mejor prefill | Estado |
|---|---|---|---|---|
| **ninfer (ashalliants 0.21.0)** | ninfer fork | **127.8 tok/s** (qwen3.6-35b-a3b) | **69.3 tok/s** | ✅ Motor principal |
| **ninfer (jimmymax 1.8.0)** | ninfer fork | **136.7 tok/s** (gemma-4-26B) | **605 tok/s** (qwen38-35b) | ✅ Compatible -ninfer-v3 |
| **RustingStrata 1.4.5** | GGUF (Rust/NVRTC) | **114 tok/s** (qwen3.6-35b) | **2730 tok/s** (pp4096) | ✅ Mejor GGUF |
| **1Cat-vLLM 1.5.4** | vLLM fork | **92 tok/s** (qwen3.8-35b) | **117K tok/s** (pp32K) | ⚠️ Solo TP2/4 |
| **Lapilli 0.8.0** | Basalt→Volta | **28 tok/s** (Flash-Next IQ3) | N/A | ❌ Retirado |

---

## 1. Rendimiento decode (tok/s) — modelos comparables

| Modelo | ninfer (ashalliants) | ninfer (jimmymax) | RustingStrata | 1Cat-vLLM | Lapilli |
|---|---|---|---|---|---|
| **qwen3.6/38-35B-A3B** (MoE) | **127.8** | 129.1 | 110-114 | 81-92 | — |
| **gemma-4-26B-A4B** | — | **136.7** | — | — | — |
| **qwen3.8-27b** | **35.2** | 14.9 | — | — | — |
| **Inkling-2-Mini** (q8) | **73.0** | — | 36-43 | — | — |
| **Flash-Next IQ3_XXS** | — | — | — | — | 23-28 |

**Conclusiones:**
- **ninfer (ashalliants)** es el más rápido en decode para modelos MoE 35B (127.8 tok/s)
- **jimmymax** gana en Gemma-4-26B (136.7 tok/s) pero no carga Inkling
- **RustingStrata** queda a ~15% de ninfer en decode pero es el mejor GGUF
- **1Cat-vLLM** es el más lento en decode single-stream (81-92 vs 130+ de ninfer)
- **Lapilli** retirado: máximo 28 tok/s, solo IQ packs funcionan en V100

---

## 2. Rendimiento prefill (tok/s)

| Motor | Prompt corto | Prompt largo | Notas |
|---|---|---|---|
| **RustingStrata** | 1721 (512 tok) | 2730 (4096 tok) | GGUF, sin offload |
| **ninfer (jimmymax)** | 574-605 | — | qwen38-35b |
| **ninfer (ashalliants)** | 69.3 | — | qwen3.6-35b |
| **1Cat-vLLM** | 14.1K (3K prompt) | 117K (32K prompt) | Chunked prefill |
| **Lapilli** | 199 | 730 | Flash-Next IQ3 |

**Conclusiones:**
- **1Cat-vLLM** domina en prefill largo (14K-117K tok/s con chunked prefill) — ventaja solo útil en multi-GPU
- **RustingStrata** es el mejor GGUF en prefill (1721-2730 tok/s), ~3-4× ninfer
- **ninfer (jimmymax)** tiene buen prefill (574-605 tok/s) para prompts cortos
- **ninfer (ashalliants)** tiene prefill más lento (69.3 tok/s) pero mejor decode

---

## 3. Compatibilidad de modelos

| Modelo | ninfer (ashalliants) | ninfer (jimmymax) | RustingStrata | 1Cat-vLLM | Lapilli |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (GGUF Q4) | ✅ | ✅ | ✅ | ✅ NVFP4 | ❌ |
| Qwen3.8-35B-A3B (NVFP4) | ✅ | ✅ | ❌ GGUF solo | ✅ | ❌ |
| Gemma-4-26B-A4B (NVFP4) | ✅ | ✅ | ❌ GGUF solo | ❌ | ❌ |
| Qwen3.8-27B (NVFP4) | ✅ | ✅ | ❌ GGUF solo | ✅ | ❌ |
| Inkling-2-Mini (GGUF q8) | ✅ | ❌ | ✅ | ✅ GGUF | ❌ |
| Flash-Next IQ3_XXS | ❌ | ❌ | ❌ GGUF solo | ❌ | ✅ |

**Reglas clave:**
- **ninfer** (ashalliants + jimmymax): carga todos los formatos (-ninfer-v3, NVFP4, GGUF)
- **RustingStrata**: solo GGUF, no NVFP4
- **1Cat-vLLM**: NVFP4 (clean) y GGUF, no compressed-tensors mixto (bug NaN)
- **Lapilli**: solo IQ cuantizados, NVFP4-F8 no tiene kernel sm_70

---

## 4. Veredicto por escenario

### Single-stream, 1× V100
1. **ninfer (ashalliants)** — mejor decode (127.8 tok/s), carga Inkling, tool-calling OK
2. **ninfer (jimmymax)** — mejor decode Gemma (136.7 tok/s), buen prefill corto
3. **RustingStrata** — mejor GGUF, ~15% más lento que ninfer en decode

### Prefill largo / contexto extenso
1. **1Cat-vLLM** — 14K-117K tok/s con chunked prefill (pero solo útil en TP2/4)
2. **RustingStrata** — 2730 tok/s en GGUF (mejor GGUF para contexto largo)

### Multi-GPU (TP2/TP4)
1. **1Cat-vLLM** — única ventaja real: prefill agregado 50-410× y concurrencia ~45%
2. **ninfer** — suficiente para single-GPU, no necesita 1Cat

### Inkling-2-Mini
1. **ninfer (ashalliants)** — 73 tok/s (único motor que lo sirve bien en V100)
2. **RustingStrata** — 36-43 tok/s (3× más lento)

---

## 5. Decisiones tomadas

| Decisión | Razón |
|---|---|
| **Eliminar 1Cat-vLLM** | Decode inferior (81-92 vs 130+), NaN en compressed-tensors, solo útil en multi-GPU |
| **Eliminar Lapilli** | Rendimiento muy bajo (23-28 tok/s), NVFP4 no funciona en V100 |
| **Mantener ninfer (ashalliants)** | Motor principal: mejor decode, carga Inkling, tool-calling |
| **Mantener ninfer (jimmymax)** | Compatible con -ninfer-v3, mejor decode Gemma, buen prefill corto |
| **Mantener RustingStrata** | Mejor motor GGUF, útil como alternativa/backup |

---

## 6. Configuración recomendada para Khazad-dum (1× V100)

```
Motor principal: ninfer (ashalliants 0.21.0) → :8090
  - Modelos: qwen3.6-35b-a3b, qwen3.8-27b, gemma-4-26B, inkling-2-mini
  - Formato: -ninfer-v3 (GGUF con recipe inkling2_gguf)

Motor GGUF alternativo: RustingStrata 1.4.5 → :8080
  - Modelos: qwen3.6-35b-a3b (GGUF Q4_K_M), inkling-2-mini (GGUF IQ4_XS)
  - Uso: backup, testing GGUF puro

NO usar: 1Cat-vLLM (solo TP2/4), Lapilli (retirado)
```
