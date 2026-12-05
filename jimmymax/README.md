# 1Cat-vLLM en 1× V100 — Benchmarks y Conclusiones (setup Khazad-dum)

Pruebas reales del fork **[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)** (renombrado 1Cat-LLM)
en una **única** Tesla V100-PCIE-32GB. El objetivo era determinar si este fork de vLLM
(orientado a Volta/SM70) aporta algo sobre el motor actual del homelab (**ninfer**, un runtime
propio que sirve los mismos modelos MoE).

## Hardware / Entorno

| Componente | Valor |
|---|---|
| GPU | 1× Tesla V100-PCIE-32GB (SM70), límite 130 W |
| Interfaz | OCuLink (eGPU deskua) |
| Driver / CUDA | 580.178.04 / wheel `+cu128` |
| Runtime Docker | `1cat/vllm-v100:1.5.3` y `1.5.4` (base `nvidia/cuda:12.8.1-devel`) |
| Comparación | ninfer (motor propio, :8090), llama.cpp/Strata |

## Modelos probados (NVFP4, HuggingFace)

- `qualitymaterial/Qwen3.8-35B-A3B-Distill-NVFP4-FreeToken` — **MoE** 35B→3B activos, head MTP integrado.
- `nvidia/Qwen3.8-Flash-Next-NVFP4` — MoE/hybrid (QSA), 10 shards + MTP.
- `unsloth/Qwen3.8-27B-NVFP4` — denso 27B.

## Resultados (TP1, una sola GPU)

### Qwen3.8-35B-A3B-NVFP4 + MTP4 (1.5.3)

| Prueba | Resultado |
|---|---|
| Decode single-stream (256 tok, chat corto) | **81 tok/s** E2E |
| Contexto largo (262K de ventana) | OOM en prefill (pesos 25,5 GB + KV ≈ 31,7/31,73 GiB) |

### Qwen3.8-35B-A3B-NVFP4 + MTP4 (1.5.4, config ajustada: `max_len 65536`, `batched 1024`, `util 0.90`)

| Prueba | Resultado |
|---|---|
| Decode single-stream (512 tok) | **~92 tok/s** E2E |
| Prefill agregado (prompt 3K-32K tok) | **14.1K → 117K tok/s** |
| TTFT (3K → 32K prompt) | **0,22 → 0,31 s** (plano) |

La config con chunked prefill fino (1024) y ventana de 64K **elimina el OOM de contexto largo**
que daba la ventana de 262K, y el prefill escala muy bien en una sola tarjeta.

### Modelos que NO cargan en 1× V100 (TP1)

| Modelo | Motivo |
|---|---|
| Qwen3.8-27B-NVFP4 (denso) | OOM en carga (pesos 22,5 GB + layout TurboMind + scales = 31,4/31,73 GiB) |
| Qwen3.8-Flash-Next-NVFP4 + host KV + MTP4 | OOM en carga (21 GB pesos + buffers QSA = 31,5 GiB); host KV ni se activa |

Ambos están pensados para TP2/TP4 (2+ tarjetas). `qsa_host_kv` (KV en RAM para contexto largo,
PR #1589, -40-54% TTFT en TP4) es de arquitectura **QSA/hybrid** (Flash-Next): un MoE Qwen3.5 lo
resuelve a **N/A** (no aplica).

## Modelos descartados (2026-11-28, por tamaño o soporte)

| Modelo | Pesos NVFP4 | Motivo del descarte |
|---|---|---|
| Kimi-K3.1-Pro | 1.605 GB | No cabe ni en 16 GPUs |
| Inkling-2-Small | 347,6 GB | Solo multi-GPU |
| GLM-5.3-Flash | 197,9 GB | Necesita 8×V100 (PP2×TP4) |
| Inkling-Small | 170,7 GB | Solo multi-GPU |
| Inkling-2-Mini | 20,2 GB (HF NVFP4) | **Ya convertido para ninfer** (no para el fork vLLM): `Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer` (14,5 GB) e `inkling2-mini-q8.ninfer` (23,9 GB), recipe `inkling2_gguf` (2026-11-28). Soporte Inkling2 en la rama `inkling2` de JimmyMax/ninfer-v100 (build 1.8.0-inkling2 en curso) |

## Actualización 2026-11-28 (tarde) — Inkling SÍ carga con ashalliants; bench qwen3.8-27b

Nuevos tests en la misma V100 tras lo descrito arriba:

- **Inkling-2-Mini (ashalliants 0.21.0) funcional.** El fallo `missing dspark/fuse` era del
  artefacto `-ninfer-v3` de WaveCut contra el motor 1.7.2/ashalliants **con el CLI sin los
  flags de arranque**. Sirviendo `inkling2-mini-q8.ninfer` (Warlaxz) en `:8091` con el release
  `ninfer-v100-linux-x64-0.21.0-rtx3090` **carga y sirve** (21.3 GiB → 22.5s), API OpenAI, y hace
  **tool-calling nativo** (`get_weather({"city":"Valencia"})`, finish `tool_calls`). Decode
  medido ~73 tok/s, turno corto 1s. Contenedor: `ninfer-serve-ashalliants-v0.21.0`.

- **Bench apples-to-apples qwen3.8-27b (mismo artefacto, mismo modelo, sin spéculation):**

| Motor | Decode | Prefill | Latencia turno corto |
|---|---|---|---|
| **ashalliants 0.21.0** | **35.2 tok/s** | **20.1 tok/s** | **0.35 s** |
| jimmymax 1.8.0 (build 4fd3a6e) | 14.9 tok/s | 11.0 tok/s | 0.83 s |

  → **ashalliants ~2.4× más rápido** que jimmymax en la V100 para el mismo modelo/artefacto.

- **Compatibilidad Inkling — resuelta:** jimmymax (1.7.2 y 1.8.0) **no carga** ningún artefacto
  Inkling disponible (`missing dspark/fuse` en APEX-v3, `missing architectures` en q8-Warlaxz);
  **ashalliants es el único que sirve Inkling en la V100** con los artefactos actuales. En curso:
  conversión UD-IQ4_XS con `tools/convert` (recipe `inkling2_gguf`, motor jimmymax) para validar
  si la conversión propia sí carga en jimmymax 1.8.0.

- **Descargas en curso:** `neroued/Qwen3.6-35B-A3B-NInfer`, `neroued/Qwen3.6-27B-NInfer`,
  `WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100` (artefactos pinned de ashalliants para V100) —
  pending bench completo de los 6 modelos que el fork sirve.

## Bench masivo ashalliants 0.21.0 — barrido de modelos (2026-11-28, V100 sola, API real, sin spéculation)

Igual metodología que arriba (prompt ~40 tok, generación 600 tok decode; produce agregado tras los tests):

| Modelo | Decode | Notas |
|---|---|---|
| Inkling-2-Mini (q8-Warlaxz) | **~73 tok/s** | tool-calling nativo, turno corto 1s |
| qwen3.8-27b | **35.2 tok/s** | vs 14.9 jimmymax (2.4×) |
| (pendientes al terminar descargas) | — | Qwen3.6-35B / Qwen3.6-27B / NVFP4-QAD / Bonsai |

## Benchmarks confirmados (2026-11-28, V100 sola, API real, sin spéculation) — subido mientras descargan el resto

| Modelo | Motor | Decode | Prefill | Nota |
|---|---|---|---|---|
| **Inkling-2-Mini** (q8-Warlaxz) | **ashalliants 0.21.0** | **~73 tok/s** | ~20 tok/s | tool-calling nativo (`get_weather`), turno corto ~1s, ctx 4096 |
| **qwen3.8-27b** | **ashalliants 0.21.0** | **35.2 tok/s** | 20.1 tok/s | lat. turno corto 0.35s |
| **qwen3.8-27b** | jimmymax 1.8.0 (4fd3a6e) | 14.9 tok/s | 11.0 tok/s | lat. turno corto 0.83s |

→ **ashalliants ~2.4× más rápido que jimmymax** en qwen3.8-27b (mismo artefacto/modelo), y es el único de los dos que sirve Inkling en la V100.

(Barrido COMPLETO de los 6 modelos abajo.)

## Barrido completo ashalliants 0.21.0 — 6 modelos (2026-11-28, V100 sola, API real, sin spéculation)

| Modelo | Decode (tok/s) | Prefill (tok/s) | Latencia turno corto | Notas |
|---|---|---|---|---|
| **qwen3.6-35b-a3b** (MoE 35B→3B) | **127.8** | 69.3 | 0.11s | ⭐ el más rápido; MoE de producción |
| **Inkling-2-Mini** (q8) | **73.0** | ~20 | ~1s | razón/deep-thinking, tool-calling |
| qwen3.6-27b | 38.0 | 19.8 | 0.33s | |
| qwen3.8-27b | 35.2 | 20.1 | 0.35s | vs jimmymax 14.9 (2.4x) |
| qwen3.8-27b-NVFP4-QAD | 30.1 | 17.5 | 0.41s | mayor precisión, más lento |
| bonsai-2-27b (ternario) | 26.0 | 9.7 | 0.46s | el más lento |

**Veredicto de motor (V100):** ashalliants 0.21.0 es netamente más rápido que jimmymax 1.8.0 (2.4x en qwen3.8-27b) y el único que sirve Inkling. Dentro de ashalliants, **qwen3.6-35b-a3b es el modelo óptimo** (127.8 tok/s decode).

## Conversión Inkling@jimmymax — INTENTADA y FALLIDA (2026-11-28)

Siguiendo la receta oficial (`docs/inkling2.md`): se descargaron los GGUFs de Unsloth
(`Inkling-2-Mini-UD-IQ4_XS.gguf` 15.7G + `dspark-Q8_0` + `mmproj-Q8_0`) y los ficheros HF, y se
ejecutó `python -m tools.convert --recipe inkling2_gguf --device cpu` desde el source 4fd3a6e.

Resultado: **el toolchain de conversión del fork jimmymax está incompleto** — `tools/convert/inkling2.py`
importa `GGML_MXFP4`, `bf16_source` y `mxfp4_as_q8_0` que **no existen en `gguf_blocks.py`**
(`ImportError: cannot import name 'GGML_MXFP4'`). Es un merge a medias de la rama inkling2: el
`inkling2.py` viene adelantado pero el `gguf_blocks.py` no se actualizó con sus helpers MXFP4.
Verificado también en el upstream main/inkling2 de JimmyMax y en el fork ashalliants (ninguno lo tiene).

→ **jimmymax no puede convertir Inkling** (y tampoco sirve los artefactos prefabricados de otros
toolchains). La conclusión se mantiene y se refuerza: **el único motor de la V100 que sirve Inkling
es ashalliants 0.21.0.**

## Compatibilidad de artefactos .ninfer (hallazgo 2026-11-28)

- **ashalliants 0.21.0 (`ninfer-v100-linux-x64-0.21.0-rtx3090`) NO carga los artefactos `-ninfer-v3`**
  (falla al arrancar: `FATAL unknown member bos_token_id` en la config) — solo sirve los `.ninfer`
  sin sufijo (p. ej. `qwen3_8_27b.ninfer`, que es el que corre en el contenedor del homelab).
- Los `-ninfer-v3` son formato **jimmymax** (convertidos con `tools/convert`, recipe `inkling2_gguf`,
  `qwen3_8_flash_next`, etc.). El bench masivo de ashalliants sobre los 13 artefactos queda
  bloqueado por esto: solo modelos no-v3 son representativos.
| Gemma-4-26B-A4B | 18,8 GB | ✅ candidato en prueba (soporte SM70 Gemma4, familia Google) |

## Benchmarks de motores ninfer — ashalliants 0.21.0 vs jimmymax 1.7.2-56-inkling (2026-11-28)

Modelo de trabajo: 200 palabras, max_tokens 256, temperatura 0, GPU V100 sola, timings nativos de la API.
Prefill con prompt corto (~7-73 tok).

### (a) ashalliants 0.21.0 (`ninfer-v100-linux-x64-0.21.0-rtx3090`) — solo carga `.ninfer` sin conversion.json

| Modelo | Decode (tok/s) | Prefill (tok/s) | Notas |
|---|---|---|---|
| qwen38-35b-a3b-distill-noproposal | **130,5** | 312-426 | el de producción de referencia |
| qwen3_8_27b | 36,0 | ~113-180 | |
| swift-1.5-qwen3.8-27b-dflash2 | 25,2 | ~70-169 | |
| Ternary-Bonsai-2-27B | 26,2 | ~93-182 | |
| gemma-4-31B (-ninfer-v3) | — | — | no carga: `unknown member bos_token_id` |
| Flash-Next GSQ IQ3_S / Q2_0 | — | — | no carga: config Qwen4Exp nueva (`output_gate_type`), ni con `--kv-dtype int8` |

### (b) jimmymax `ninfer-v100:v1.7.2-56-inkling` — carga los `-ninfer-v3`

| Modelo | Decode (tok/s) | Prefill (tok/s) | Notas |
|---|---|---|---|
| gemma-4-26B-A4B-v3 | **136,7** | 271-402 | |
| qwen38-35b-a3b-distill | **129,1** | 574-605 | |
| Qwen3.6-35B-A3B-NVFP4-v3 | — | — | no carga: `SparseMoe NVFP4 ... need an sm_120a build` |
| Inkling-2-Mini-APEX-v3 / inkling2-mini-q8 | — | — | no carga: `missing logical parameter dspark/fuse` → exige motor 1.8.0 |

**Conclusión de compatibilidad:** los artefactos nuevos (Inkling-2-Mini v3, Qwen3.6-NVFP4) fueron
convertidos contra el motor en desarrollo 1.8.0-inkling2 (rama `inkling2`) y no cargan en el 1.7.2
ni en ashalliants 0.21.0. El 1.7.2-56-inkling rinde parejo al ashalliants en los modelos que ambos
cargan (gemma-4-26B: 136,7 vs ~130). (c) pendiente: compilar 1.8.0-inkling2 y repetir sobre los
artefactos nuevos.

## Comparativa de motores ninfer: ashalliants vs jimmymax (2026-11-28)

| Repo | Creado | Último push | Stars/Forks | Commits nov | Notas |
|---|---|---|---|---|---|
| **ashalliants/ninfer-3090** | 29-ago-2026 | **hoy** (14:09Z) | **96** / 16 | 100+ | Fork mayor del ecosistema, release binario 0.21.0 (`-rtx3090` con docs V100), Apache-2.0 |
| **JimmyMax/ninfer-v100** | 27-sep-2026 | ayer | 23 / 5 | 83 | Rama `inkling2` + `port-inkling2-perf` mergeada; es el motor histórico del homelab (60dc003); Apache-2.0 |

**Criterios de mantenimiento:** ashalliants tiene ~4× la comunidad (96 vs 23★) y push más
reciente; jimmymax tiene commits_30d parejos (83 vs 100+ en nov) y soporte Inkling2 ya integrado.
Decisión pendiente de los benchmarks de servicio.

## Conversor de modelos (jimmymax)

- Venv de conversión: `/home/arkantu/produccion/ninfer-v100/.venv-convert` (`gguf`, `torch 2.15.0+cpu`, `safetensors`).
- CLI: `python -m tools.convert --model M --recipe R --out O` — recipes oficiales: qwen3_8_flash_next,
  qwen3_6_27b, qwen3_6_27b_nvfp4, qwen3_8_27b(+q6/imatrix/nvfp4/nvidia/orcarouter), qwen3_6_35b_a3b(+nvfp4).
- Recipe Inkling2 (`inkling2_gguf`) vive en la rama `inkling2` (mergeada en el historial) — usada hoy
  para `Inkling-2-Mini-APEX-I-MiniPlus-V2.1-ninfer-v3.ninfer` (14,5 GB) e `inkling2-mini-q8.ninfer`
  (23,9 GB). Fuentes: `Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf` + `mmproj-...-Q8_0.gguf` + `dspark-...-Q8_0.gguf` + `dflash2`.
- Bench ashalliants en curso: tablas finales al completar los 13 artefactos.

## RAM offloading (--cpu-offload-gb) en TP1: NO funciona

Probado con Flash-Next-NVFP4 + `--cpu-offload-gb 9` + `qsa_host_kv` y util 0,72/0,94:
el offload UVA (**uva.py wrap_modules**) llena la VRAM con los pesos expandidos del layout
QSA/TurboMind (31,6 GiB de 31,73) **antes** de poder mover nada a CPU → OOM de 800 MiB de
headroom en el wrap. El offload que sí funciona (issue #1487, `--cpu-offload-gb 9` en TP4)
reparte ¼ de pesos por GPU; en TP1 todo el modelo va a una tarjeta y no hay margen para el wrap.
Cuello real: el layout de pesos en VRAM, no la RAM disponible (91 GiB).

## Comparación con ninfer (benchmarks ya testeados)

| Motor | Modelo | Decode | Prefill | Nota |
|---|---|---|---|---|
| **ninfer** (:8090) | qwen3.6-35b-a3b v2, MTP draft 2 | **135,9 tok/s** | **284 tok/s** | bench CLI greedy; mejor que llama.cpp 89-94 |
| **1Cat-vLLM** | Qwen3.8-35B-A3B-NVFP4 + MTP4 | 81-92 tok/s | 14,1K-117K tok/s (TTFT plano) | TP1, 1.5.3/1.5.4 |

> Nota: el bench de ninfer corresponde a qwen3.6-35b-a3b v2, y el del fork a qwen3.8-35b-a3b-nvfp4 — misma familia MoE 35B→3B activos. El decode de ninfer en single-stream es claramente superior; el fork solo lo iguala en decode a config ajustada y lo supera ~50-410x en prefill agregado para prompts largos. 1 orden de magnitud = ×10.

## Conclusiones (para una sola V100 en Khazad-dum)

1. **1Cat-vLLM NO supera a ninfer en decode single-stream** (81-92 vs 135,9 tok/s) a mismo modelo.
2. Su **única ventaja real en TP1** es la que reporta el propio fork (issue #1087):
   - **prefill largo 25-42% más rápido** (confirmado aquí: TTFT plano hasta 32K, prefill ~117K tok/s),
   - **concurrencia**: ~45% mejor con 4 peticiones simultáneas (escala casi lineal en 1 tarjeta).
3. El valor pleno del fork está en **TP2/TP4** (2-4 V100): Flash-Next y 27B NVFP4 no caben en una
   sola tarjeta; con 2+ V100 ya son viables (discussion #400: 2×V100 FP8 27B → 77 tok/s; el release
   1.5.4 con Flash-Next TP4 + host KV → 201-300 tok/s).

### Recomendación operativa

- Para **uso secuencial de un usuario** (el caso del homelab): **mantener ninfer** a :8090 — más
  rápido y ya integrado.
- Para **carga concurrente / multi-cliente o prefill de contexto muy largo** desplegado como servicio
  independiente: 1Cat-vLLM en una V100 puede aportar, preferiblemente en la **1.5.4** con chunked
  prefill fino (`--tensor-parallel-size 1 --max-model-len 65536 --max-num-batched-tokens 1024
  --gpu-memory-utilization 0.90 --speculative-config '{"method":"mtp","num_speculative_tokens":4}'`).
- Para sacar el máximo del fork: **añadir una 2ª V100** y montar TP2 (Flash-Next/host KV).

## Lecciones finales de la evaluación (2026-11-28; clausura del proyecto 1Cat en el homelab)

Al cerrar la evaluación decidí **no desplegar 1Cat-vLLM en Khazad-dum** (una sola V100) y volver a
solo-ninfer :8090. Los hallazgos definitivos que justifican el cierre:

1. **`qualitymaterial/Qwen3.8-35B-A3B-Distill-FT-NVFP4` produce logits NaN en 1.5.4 TP1 — no se puede
   servir, y los benchmarks previos solo midieron tokens/s, nunca la calidad de salida.**
   El motor arranca y da throughput real (~92 tok/s en bench) pero TODA salida es basura deterministico
   `"!!!"`, y `/v1/completions` con `logprobs` responde `400 Out of range float values: nan`. Reproducido
   con MTP on/off y KV `fp8_e4m3`/`float16` (todos NaN); `--enforce-eager` crashea con un device-side assert
   en `qwen3_5.py:584`. El checkpoint verifica el SHA256 íntegro y el MISMO modelo responde correctamente en
   ninfer → es un bug del fork+TP1, no del modelo. **Lección de proceso: throughput alto ≠ output válido;
   validar el texto, no solo contar tokens por segundo.** No sirvas este checkpoint en 1Cat TP1.
2. **La cuantización limpia sí funciona en 1Cat TP1; el mixto compressed-tensors no.** `modelopt` NVFP4 puro
   (`nvidia/Qwen3.6-35B-A3B-NVFP4`, salida coherente) y el **GGUF vía el adapter nativo de MoE** son las vías
   fiables. Cuando un modelo solo existe en mixto, se consigue por GGUF
   (`empero-ai/Qwen3.8-35B-A3B-Distill-GGUF` Q4_K_M 21,7 GB, adapter nativo, tool-calling OK; el crash de
   `VocabParallelEmbedding.qweight` del adapter GGUF se arregla en la imagen `1cat/vllm-v100:1.5.4-gguffix`
   — parche #1590 en `qwen3_5.py`).
3. **El veredicto final se mantiene: en una sola V100, ninfer gana decisivamente y 1Cat queda descartado.**
   Igualando al MEJOR artefacto 1Cat (qwen3.8-35b-a3b TP1, 127,8 tok/s decode), ninfer lo sirve con ~130
   tok/s, con la ventaja técnica del MTP/proposal head del propio homologado y sin el riesgo de salida NaN.
   Las únicas ventajas objetivas del fork (prefill agregado largo ~50-410x y concurrencia ~45%) valen solo en
   **TP2/TP4 multi-GPU**, escenario que Khazad-dum (1 tarjeta) no ofrece. No hay caso de uso que justifique
   mantener dos motores disputando 32 GiB: se elimina 1Cat y la V100 queda exclusiva para ninfer.

## Scripts

- `bench_vllm.py` — decode single-stream + prefill (chat largo/corto).
- `bench_prefill.py` — TTFT / prefill agregado para prompts crecientes (stream + `include_usage`).
- Comando de arranque del contenedor 1.5.4 en `run_vllm_154.sh`.