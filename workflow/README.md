# Bench de flujo de trabajo — Qwen4-35B en la V100 (setup Khazad-dum)

Batería de **3 casos de uso reales** del operador — análisis de bibliotecas PDF,
edición de repositorios existentes, y consulta puntual — sobre el Qwen4-35B-A3B en la
Tesla V100-PCIE-32GB. El objetivo es medir la experiencia real (latencia por tarea,
prefill en contexto largo, formato de salida), no solo tok/s sintéticos.

## Por qué esta batería

El decode puro (tok/s) dice poco si tu trabajo es:
1. **Largos fragmentos de documentos** → el coste dominante es el **prefill** de
   decenas de miles de tokens, no el decode.
2. **Editar código existente** → necesitas contexto de varios archivos + un diff
   limpio y sin alucinar símbolos.
3. **Diagnóstico/consulta puntual** → respuesta rápida y bien estructurada.

## Casos

| # | Caso | Qué mide | Prompt |
|---|---|---|---|
| 1 | **Análisis de documento clínico largo** | Prefill pesado (~19k tok) + extracción estructurada | Texto de un manual de síndromes (96k chars, se recorta a ~64k) → extraer lista de síndromes en JSON estricto |
| 2 | **Edición de repositorio existente** | Contexto de código (~3.5k tok) + emitir diff válido | Archivo `codigo_muestra.py` de un repo de genética clínica → añadir validación, devolver diff |
| 3 | **Consulta clínica puntual** | Decode corto + formato | Diferencial de estatura baja prenatal + retraso óseo, respuesta concisa en español |

## Material

- `bench_workflow.py` — script (endpoint OpenAI-compatible como único argumento).
- `clinico_largo.txt` — texto de un manual de dismorfología (contenido genérico, ~93k chars).
- `codigo_muestra.py` — fragmento de un repo de genética clínica (nombres de fichero
  anonimizados).
- `tarea_edicion.md` — instrucción de edición.

> Los nombres de archivo reales de la biblioteca se sustituyeron por placeholders
> (`manual_de_referencia`, `otro_manual`, …) para no exponer rutas ni volúmenes privados.

## Resultados — RustingStrata 1.5.2 vs ninfer (master #727), Qwen4-35B-A3B

RS: `ctx 131072`, `mtp 0`, 100% expertos residentes · GGUF `Q4_K_M` (ggml-org).
ninfer: `ctx 65536`, `kv-dtype int8`, `--ngram-ram-mib auto` · artefacto `UD-Q4_K_XL` (WarlaxZ).
Prefill en tok/s: RS calculado (prefill neto); ninfer del log `req# done` (prompt/TTFT).

| Caso | RS 1.5.2 (Q4_K_M) | ninfer (Q4_K_XL) |
|---|---|---|
| **1 análisis largo** (19.2k prefill) | **23.5 s** · prefill **~1580** · decode 70 | 53.8 s · prefill 457 · decode 68 |
| **2 edición repo** (3.5k prefill) | **14.6 s** · prefill ~1570 | 19.4 s · prefill 495 · decode 74 |
| **3 consulta corta** (90 tok) | 7.1 s · decode 70.8 | **6.0 s** · prefill 346 · **decode 86.4** |

- **Coherencia**: ambos coherentes. (El primer intento de Q4_K_XL degeneró por un **fichero
  corrupto** — descarga aria2 matada a mitad con `-c` preasignando huecos; `du`/`ls -l` mienten.
  Re-descarga con `hf download` → SHA256 `OK`. Lección: verificar hash, no tamaño.)
- **Prefill**: RS es ~3.5× el de ninfer (~1580 vs 457 tok/s) → domina el contexto largo.
- **Decode corto**: ninfer gana (86.4 vs 70.8 tok/s).
- El `valido JSON: False` de Caso 1 es **falso negativo del script** (valla ` ```json ` +
  reasoning); el contenido es JSON válido. Los `in-body` vacíos son el script leyendo el campo
  de contenido tras el reasoning.
- **Tabla n-gram**: ninfer la carga en RAM `--ngram-ram-mib auto` **en background (lazy)**;
  con tabla fría los primeros requests la pagan a disco (block reads → decode ~5-11 tok/s).
  Requiere warmup (~6 requests largos) para ~100% residente y 0 block reads.
- Nota: la columna ninfer del README anterior (prefill 284-766, decode 127) es del Qwen3.6
  (motor 0.21); la de aquí es el Qwen4 real medido.

## Reproducir

```bash
# contra el serve RS (u otro OpenAI-compatible)
python3 bench_workflow.py http://127.0.0.1:8080/v1/chat/completions
# o contra ninfer cuando esté listo
python3 bench_workflow.py http://127.0.0.1:8090/v1/chat/completions
```

El script recorta `clinico_largo.txt` a ~64k chars → ~16-19k tokens de prefill (según
tokenizador). Para el Caso 1 el serve debe soportar contexto >= ~20k tokens.

## Estado

- [x] Baseline **RustingStrata 1.5.2** (Q4_K_M, ggml-org).
- [x] **ninfer `master` (#727)** con el `UD-Q4_K_XL` de WarlaxZ (re-descarga íntegra verificado).
- [ ] Pendiente: banco de **batch/prefill largo** del ninfer con `--prefill-batch-tokens`
  (el PR #727 lo añade para throughput por lotes; aquí se midió single-stream).