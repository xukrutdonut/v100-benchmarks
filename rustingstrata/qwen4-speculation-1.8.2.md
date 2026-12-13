# Qwen4-35B-A3B-Q4_K_M en la V100: decodificación especulativa con RS 1.8.2

Medición del 2026-12-13 sobre Khazad-dum (Tesla V100-PCIE-32GB, `sm_70`), RustingStrata 1.8.2,
`--ctx 262144 --kv f16 --cache-ram 24576`, cabeza MTP `mtp-Qwen4-35B-A3B-Q8_0.gguf`.

## Método

Cada modo se sirvió en un contenedor desechable (puerto 18080, caché de calibración aislada) y se midió
por HTTP con dos repeticiones de tres tareas a `temperature=0`:

- **prosa** — prompt de ~5,2k tokens (actas) + redacción original de 320 tokens.
- **copia** — 65 filas tabulares para reproducir literalmente (320 tokens, sin bloque de código).
- **herramienta** — una herramienta `consultar_lote` declarada; se exige la llamada con `L027`.

`decode` es el tok/s que reporta el propio motor en la línea `done:` de cada petición (mediana de 2).
La aceptación es la suma de drafts aceptados/propuestos durante los seis turnos del modo.
MTP 2 se midió al principio y al final: 95,1 vs 91,9 tok/s en prosa (deriva térmica ~3 %), así que
diferencias menores del 4 % no son concluyentes. Temperatura máxima registrada: 77 °C.

## Resultados (tok/s)

| modo | prosa | copia | herramienta | aceptación |
|---|---|---|---|---|
| **MTP 2 (servido)** | 95,1 | 130,7 | 115,9 | MTP 63 % |
| MTP 2, chunk 4096 | 95,8 | 132,2 | 117,7 | MTP 63 % |
| MTP 1, chunk 4096 | 102,0 | 122,9 | 108,5 | MTP 86 % |
| MTP 1, chunk 2048 | 102,1 | 122,8 | 109,7 | MTP 86 % |
| MTP 3 | 80,1 | 122,8 | 101,3 | MTP 49 % |
| MTP 4 | 60,4 | 94,0 | 83,7 | MTP 37 % |
| `--spec-type suffix` | 75,6 | **184,2** | 72,8 | ngram 81 % |
| MTP 2 + suffix | 91,2 | 153,1 | 108,8 | ngram 68 % |
| MTP 2, final | 91,9 | 126,8 | 114,2 | MTP 63 % |

En los nueve modos: 20/20 filas copiadas correctamente y la llamada a herramienta siempre correcta.

## Conclusiones

1. **`--mtp 2` sigue siendo el mejor perfil equilibrado.** MTP 1 gana ~6 % en prosa pero pierde ~5 % en
   copia y ~8 % en herramienta; MTP 3 pierde 16 % y MTP 4 un 37 %. El motivo está en la aceptación:
   con más drafts propuestos la cabeza se satura (63 % → 49 % → 37 %) y cada verificación desperdiciada
   se paga en el paso siguiente.
2. **`suffix` no es un sustituto de MTP.** Solo brilla cuando el texto se repite literalmente
   (+40 % en copia), y cuesta 20 % en prosa y 38 % en herramienta: el lookup no encuentra nada y su
   sobrecoste se suma. La variante híbrida MTP 2 + suffix recupera casi todo (prosa −5 %, herramienta −8 %)
   a cambio de +17 % en copia, y es la única alternativa razonable si el tráfico dominante fuese
   reproducción de plantillas.
3. **`chunk` 2048 vs 4096 no cambia nada** (prefill 1341 vs 1343 tok/s en calibración; HTTP idéntico).
   La calibración nueva eligió `chunk=2048, mtp=1` por 0,3 % de *score*, dentro del ruido: no se aplica.
4. El perfil de producción no se tocó: el barrido corre en un contenedor desechable con caché de
   calibración aparte, y el servicio se restaura y se verifica con una generación real al terminar.

Calibración candidata conservada (no aplicada) en
`~/.cache/rusting_strata/qwen4-recal-usrgwp9g/cache/strata-Qwen4-35B-A3B-Q4_K_M-00001-of-00003.json`
(`chunk 2048`, `mtp 1`, decode medido 124,6 tok/s, prefill 691,6).

Cambiar de perfil: `~/scripts/rs-serve-profile.sh {current|mtp1|hybrid|suffix} --apply`.
Repetir el barrido: `~/scripts/rs-qwen4-recalibrate.py --run` (o `--check` sin cortar el servicio).

## Confirmación tras actualizar el binario (2026-12-13, commit `6e4b6381`)

`rs-update.sh update` pasó de `fb3a3d35` a `6e4b6381` (versión sigue diciendo 1.8.2: el número no
distingue builds de master). Repetida la comparativa con el binario nuevo, los tres perfiles dan lo mismo
que antes del update (prosa / copia / herramienta):

| modo | antes (`fb3a3d35`) | después (`6e4b6381`) |
|---|---|---|
| MTP 2 | 95,8 / 132,2 / 117,7 | 95,8 / 131,9 / 117,0 |
| MTP 2 + suffix | 91,2 / 153,1 / 108,8 | 95,1 / 159,3 / 111,5 |
| MTP 1 | 102,0 / 122,9 / 108,5 | 101,8 / 122,5 / 109,2 |

El update (mayoría de commits HIP/Arc/Vulkan/CPU y otros modelos) no mueve el Qwen4 en la V100, y la
híbrida mantiene su ventaja en copia literal (+21 % sobre MTP 2) con prosa ya empatada.

## Cabeza DFlash2 externa (`--draft-model`) — descartada (2026-12-13)

RustingStrata 1.8.4 sí acepta un borrador DFlash2 para el target Qwen4. Probado con
`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` (Q4_K_M, 240 MB, sha256 `a03cca1d…` verificado):

```
note: loaded standalone DFlash2 draft model (layers=5, block=8, mask=248077,
      target_layers=[19, 23, 27, 31, 35], heads=16x128, kv=2, ff=6144)
```

| modo | prosa | copia | herramienta | aceptación DFlash |
|---|---|---|---|---|
| MTP 2 (servido) | **95,7** | **132,2** | **116,8** | — (MTP 63 %) |
| DFlash2, `--mtp 1` | 82,5 | 105,8 | 82,4 | 49 % prosa / 84 % copia |
| DFlash2, `--mtp 2` | 80,2 | 127,8 | 81,8 | 33 % prosa / 80 % copia |
| DFlash2, `--mtp 2` + suffix | 80,0 | 127,3 | 82,4 | 36 % prosa / 80 % copia |
| DFlash2, `--mtp 3` | 68,5 | 132,4 | 71,5 | 23 % prosa / 75 % copia |
| DFlash2, `--mtp 4` | 53,1 | 107,7 | 57,4 | 18 % prosa / 62 % copia |
| DFlash2, `--mtp 7` | 39,9 | 94,8 | 45,2 | 18 % prosa |

La curva es monótona: cada draft extra hunde la aceptación (49 % → 33 % → 23 % → 18 %) y el coste de
verificar bloques que se rechazan se paga entero. El mejor punto de DFlash2 (`--mtp 1`) queda 13 % por
debajo de MTP 2 en prosa y 29 % en llamadas a herramienta, con aceptación ya empatada (64 % global frente
a 63 %): el borrador acierta lo mismo, pero cada paso cuesta más porque es un forward GQA de 5 capas por
token propuesto. Añadir `suffix` sobre DFlash no cambia nada (la cascada `FlashCascade (DFlash +
suffix/ngram)` acepta 36 % en prosa y no mueve el tok/s): el lookup ya no encuentra nada que DFlash no
haya propuesto.

El motor carga el borrador, pero ningún punto de `--mtp` gana: la mejor configuración (`--mtp 1`) queda
13 % por debajo de MTP 2 y ~2× por debajo en cuanto se suben los drafts. Las cifras publicadas de DFlash2 (2,7-3,4×
sobre decodificación autorregresiva) se miden contra el target con el que se entrenó el borrador
(`RadixArk/Qwen4-35B-A3B-NVFP4` en GB300, o UD-Q4_K_XL en otras tarjetas), no contra nuestro
`ggml-org Q4_K_M` en una V100. En la V100 autorregresivo son ~52 tok/s, así que ni con una aceptación
perfecta habría 200 tok/s.

### Cabeza convertida por el motor (Q8_0) y auditoría del repositorio

`RadixArk/Qwen4-35B-A3B-Dflash2` (safetensors + `config.json`) convertida por el propio RS
(`STRATA_DFLASH_Q8=1`): `converted DFlash safetensors -> model-dflash-q8_0.gguf (400,7 MiB, Q8_0)`,
`mask=248077, target_layers=[19,23,27,31,35]`. Mismo resultado que la Q4_K_M de gufo — 83,0/108,2/80,0
(`--mtp 1`), 80,5/129,5/79,8 (`--mtp 2`), 78,2/125,2/78,7 (`--mtp 2` + suffix) — con la aceptación de
copia subiendo a 93 %. La cuantización de la cabeza no es el cuello de botella.

Auditoría de `RustingStudio/RustingStrata` para Qwen4 + DFlash2:

- **#192 (abierto)**: la única pieza pendiente de ese PR es el soporte de *hyper-connections densas* de
  `qwen4exp` (despacho `dense_ffn` en `step_embed_hc`, levantar el bloqueo de GPU con `hc_n > 0 && !is_moe`,
  `hc_write` en `Ffn::Dense`). Nuestro target es MoE A3B, así que no aplica. Sus otros dos puntos
  (`dflash.logit_scale` como alternativa a `dflash.output_multiplier`, y el `<|MASK|>` por nombre) ya están
  en main: el primero está en `src/model.rs:476`, y el `config.json` real trae `output_multiplier: 1.0` y
  `mask_token_id: 248077`, que RS resuelve (lo imprime en el log).
- **#113 (mergeado)**: la captura de features ya promedia los streams de hyper-connection (`hc_mix` con
  gate constante → media, equivalente a `hc_stream_mean` de llama.cpp). Su propio autor avisa: «No serving
  speedup is claimed... whether it helps a given workload is separate».
- **#251 (abierto, sm_75)**: mismo veredicto que el nuestro en otra tarjeta CUDA — MTP 2 es el punto dulce
  (bench 99 → 159 tok/s, MTP 3 baja). Y la advertencia clave: el decode de `bench` es **~3× el de `serve`**
  en Qwen4 porque su prompt de prosa enruta un conjunto estrecho de expertos (100 % de aciertos de caché)
  frente al 93 % de texto real. Las cifras de ~160-200 tok/s que circulan son de `bench`, no de servicio.
- Las cifras de 2,7-3,4× de las tarjetas DFlash2 se miden en SGLang con verificación por bloques y
  **concurrencia 64**: es serving por lotes. RS sirve un flujo.

Conclusión: no hay nada que ajustar en el motor para que DFlash2 dé esos números en esta V100; el límite
es el coste por paso del borrador a un solo flujo, no la metadata, la captura de features ni la
cuantización de la cabeza.

