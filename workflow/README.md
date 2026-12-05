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

## Resultados — RustingStrata 1.5.2 (Qwen4-35B-A3B-Q4_K_M, ggml-org)

Serve: `ctx 131072`, `mtp 0`, 100% expertos residentes en los 32 GB.

| # | Prefill | Completion | Latencia total | Nota |
|---|---|---|---|---|
| 1 Análisis largo | 19,2k tok | 800 | **23,5 s** | JSON estricto correcto (envuelto en ```json```) |
| 2 Edición repo | 3,6k tok | 900 | **14,6 s** | Diff bien formado `--- / +++ @@` |
| 3 Consulta | 91 tok | 500 | **7,1 s** | 70,8 tok/s decode |

- **Prefill neto Caso 1**: ~12,2 s para 19,2k tokens → **~1570 tok/s**, consistente con el
  bench sintético (1513).
- El validador marca "no-JSON" en el Caso 1 por el ` ```json ` de apertura/cierre; el
  contenido es JSON válido (falso negativo del script, no del modelo).
- Caso 2 emite recuadros de diff clásicos, listos para aplicar a un repo.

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

- [x] Baseline **RustingStrata 1.5.2** (datos arriba).
- [ ] **ninfer `master` (PR #727)** — pendiente de build + artefacto; mismo script.