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
