# RustingStrata en 1× V100 — Benchmarks y conclusiones (setup Khazad-dum)

Pruebas reales de **[RustingStrata](https://github.com/RustingStudio/RustingStrata)** (v1.4.5, pure-Rust,
NVRTC CUDA 12.8.1) en una única Tesla V100-PCIE-32GB. Objetivo: confirmar si este motor GGUF supera a
ninfer/:8090 y a Lapilli (Basalt→Volta, retirado) en la misma tarjeta.

## Hardware / Entorno

| Componente | Valor |
|---|---|
| GPU | 1× Tesla V100-PCIE-32GB (SM70), interfaz OCuLink (eGPU) |
| CPU | Intel Core Ultra 9 285H (16 cores P+E, sin AVX-512), governor `performance` para este bench |
| Driver / CUDA | 580.178.04 / contenedor `nvidia/cuda:12.8.1` (NVRTC 12.8 = sm_70) |
| Binary | `rustingstrata-linux-x86_64` v1.4.5 (~26 MB), release de GitHub, servido en contenedor |
| Comparación | ninfer (motor propio :8090), Lapilli (Basalt port :8080, retirado por bajo rendimiento) |

## Modelos (GGUF, disco /mnt/data)

| Modelo | Archivo | Tamaño | Arquitectura |
|---|---|---|---|
| Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | ~21 GB | `qwen35moe` |
| Inkling 2 Mini | `Inkling-2-Mini-UD-IQ4_XS.gguf` | ~15 GB | `inkling2_loop` |

## Resultados (1× V100, `--gpu`, reps 3, `--pp 512,4096 --tg 256`)

### Qwen3.6-35B-A3B-UD-Q4_K_M
| métrica | RustingStrata | ninfer (ref) | Lapilli (ref) |
|---|---|---|---|
| decode | **110-114 tok/s** | ~130 | ~25-50 |
| prefill 512 | **1721 tok/s** (1616-1787) | 284-766 | 199 |
| prefill 4096 | **2730 tok/s** (2728-2734) | — | 730 |

JSON confirma `expert.resident 10240/10240`, `hit_rate_pct 100.0`, `swaps 0`, `mb_per_token 583` —
**el modelo completo entra en 32 GB** (22 GB pesos + slots de expertos), sin offload a CPU, por eso
el decode 110+ y worker busy 0 µs. `mtp:0` porque este GGUF no trae drafter MTP.

### Inkling 2 Mini (IQ4_XS)
| métrica | RustingStrata |
|---|---|
| decode (pp512) | **36.3 tok/s** (23-53) |
| decode (pp4096) | **42.9 tok/s** (35-52) |
| prefill 512 | **950 tok/s** (518-1269) |
| prefill 4096 | **739 tok/s** (567-901) |

El Inkling es **~3× más lento que el Qwen3.6-35B en decode y la mitad en prefill** — esperable por su
arquitectura `inkling2_loop` (48 pasadas por token; capas 6-17 se repiten 3×). `resident 2450/9216`
expertos (~27% en VRAM, hit 100%, 0 misses). ninfer sirve el mismo Inkling a **~73 tok/s**.

## Veredicto

- **RustingStrata es el mejor motor GGUF para esta V100**: dobla el decode de Lapilli y ~10× su prefill,
  y con el Qwen3.6-35B queda a la par de ninfer en decode (110 vs 130) con prefill muy superior.
- **El modelo a usar es el Qwen3.6-35B-A3B**, no el Inkling: el Inkling es ~3× más lento (bucle de 48
  pasadas) y ninfer lo sirve mejor.
- **No sirve packs NVFP4 ni `.basalt`** (formato Lapilli) — solo GGUF. Los packs en desuso de Lapilli
  se retiraron.
- Turnos reales: Qwen3.6-35B en RS responde vía Hermes (OpenAI :8080) sin issue.

## Reproducir

```bash
# servir (requiere NVRTC 12.x; --addr no --host)
docker run -d --name rs-serve --gpus all --restart unless-stopped --entrypoint bash \
  -v /home/arkantu/rustingstrata:/rs -v /mnt/data/modelos/gguf:/models \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 -w /rs -p 8080:8080 \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 -c \
  './rustingstrata serve --models-dir /models \
    --model /models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
    --addr 0.0.0.0:8080 --gpu --ctx 65536 --allowed-hosts <LAN-IP>'

# bench
docker run --rm --gpus all --entrypoint bash \
  -v /home/arkantu/rustingstrata:/rs -v /mnt/data/modelos/gguf:/models \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 -w /rs \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 -c \
  './rustingstrata bench --model /models/<M>.gguf --gpu --pp 512,4096 --tg 256 --reps 3'
```

### Qwen3.8-27B-UD-Q4_K_M (dense)
| métrica | RustingStrata | ninfer (ref) |
|---|---|---|
| decode | **22.9-23.8 tok/s** | ~54-131 |
| prefill 512 | **403 tok/s** | — |
| prefill 4096 | **405 tok/s** | — |

El dente 27B es **~5× más lento que el MoE 35B-A3B** en RS (Volta/f16 sin int8 GEMM: todo el peso por token).
ninfer lo sirve 2-5× mejor → el 27B es el punto débil de RS en esta V100.
**Conclusión: en RustingStrata solo el Qwen3.6-35B-A3B (MoE, 3B activos) compite/mejora a ninfer.**

### Gemma 4 26B-A4B-it-UD-IQ4_XS
| métrica | RustingStrata |
|---|---|
| decode (pp512) | **21.5 tok/s** (21.4-21.8) |
| decode (pp4096) | **12.8 tok/s** (12.6-12.9) |
| prefill 512 | **101 tok/s** (96-104) |
| prefill 4096 | **65.5 tok/s** (64-66) |

El Gemma 4 (A4B MoE) es el **peor modelo** en RS sobre esta V100: decode 12.8-21.5 y prefill que cae a 65-101
(kernel `gemma4` CPU-bound; es 4-10× más lento que el 35B-A3B). El arranque además compila NVRTC la primera vez.
**Veredicto final: en RS solo el Qwen3.6-35B-A3B MoE compite (o mejora) a ninfer; Gemma 4, Inkling y el
27B dente salen claramente peor.**

#### Perfil oficial (sin `--gpu` — Gemma 4 abre la GPU solo: matvecs en tarjeta, atención en CPU)
| métrica | sin `--gpu` | con `--gpu` |
|---|---|---|
| decode (pp512) | 18.6 | 18.7 |
| decode (pp4096) | 11.7 | 11.9 |
| prefill 512 | 72.5 | 80.0 |
| prefill 4096 | 57.6 | 56.5 |

`--gpu` no cambia nada en Gemma 4 (own forward, atención CPU-bound): ambas configuraciones rinden lo mismo.
**Gemma 4 es el peor modelo en RS sobre la V100** (decode 12-19 tok/s, prefill 57-80); llama.cpp/ninfer lo sirven mejor.

### Qwen4-35B-A3B-Q4_K_M (ggml-org, 3 shards) — v1.5.1 → v1.5.2
| métrica | v1.5.1 master | v1.5.2 release |
|---|---|---|
| decode (pp512) | 83.7 (83.4-83.9) | **83.9** (83.8-83.9) |
| decode (pp4096) | 79.6 (79.4-79.7) | **80.0** (79.9-80.0) |
| prefill 512 | 1490 (1437-1544) | **1513** (1494-1532) |
| prefill 4096 | 1992 (1987-1996) | **1946** (1929-1967) |

JSON `qwen4-35b-q4km-ggml-v152.json`: `strata.bench.v1`, `resident 10240/10240`, hit 100%, swaps 0,
KV f16, chunk 4096, mtp 0. 1.5.2 no cambia el rendimiento GPU-residente del Qwen4 en la V100 — variación
dentro del ruido (~±2%). Update: `docker stop rs-serve` → `cp rustingstrata-1.5.2` → `docker start`
(binario bind-mounted en /rs; binds cache/models/mnt-data intactos).

Primer Qwen4 que CORRE COHERENTE en RS sobre la V100 (los packs UD `-UD-Q4_K_M`/`Q4_K_XL` de Unsloth degeneran:
producen `!`/`333` — logits NaN por la tabla n-gram `per_layer_token_embd` mal empaquetada; el GGUF de
ggml-org la integra y NO necesita `--ple`).
- `qwen4exp` 40 capas híbridas: 3 linear-attention Gated DeltaNet + 1 QSA sparse (256 routed experts, 8 activos + 1 shared). `resident 10240/10240`, hit 100%, swaps 0, fast path GPU→GPU.
- 3 shards REALES 32.9 GB en total (10.9 MB metadata + 27.99 GB + 4.90 GB). Cargado: `POST /api/load` `{"model":"qwen4-35b-a3b-q4km-ggml/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"}`.
- **Techo de ctx ≈ 573,440 tokens** (KV f16 19.5 MB/K-tok): cargado a `--ctx 573440`, 32006/32768 MiB VRAM (~760 MB libres), coherente; 9380/10240 expertos residentes (860 a CPU) → decode cae a ~33 tok/s. A `--ctx 4096` todo entra y decode sube a 79-84 tok/s.
- **Trampa de descarga**: `du` y `ls -l` MIENTEN (aria2 preasigna huecos de ceros; `-c` sobre fichero ya dañado respeta los rangos "bajados"). Verificar con dd en varios offsets + md5 (4096 ceros = `620f0b67…`), no confiar en ETag de HF (claves de blob Xet, no sha256 del contenido).

### Qwen4-35B-A3B-Q4_K_M (ggml-org) — RS 1.7.0 + MTP head Q8_0 (07-dic-2026)

**Hallazgo: MTP 2 con el head companion Q8_0 gana +59-65 % de decode en esta V100.** El veredicto
previo ("mtp 0 óptimo, el sidecar empeora") era un **artefacto del drift térmico**: runs monótonos
(mtp 1, 2, 3 en orden) con la V100 bajando el SM clock bajo carga sostenida — el decode parecía caer
con cada config cuando lo que caía era la temperatura/boost.

Bench **A/B/A intercalado** (ctx 262144, kv q4, tg 128, reps 3, 70-71 °C, SM 1380 MHz constantes):

| run | mtp | decode pp512 | decode pp4096 | prefill 512 / 4096 | MTP drafts |
|---|---|---|---|---|---|
| A1 (base) | 0 | 83.0 | 79.1 | 1456 / 1815 | 0 / 0 |
| B (head Q8_0) | 2 | **132.3** | **130.4** | 1424 / 1775 | 483/561 (86.1 %) |
| A2 (control) | 0 | 82.8 | 78.9 | 1412 / 1790 | 0 / 0 |

A1 ≈ A2 confirma ausencia de drift; B = +59 % (pp512) / +65 % (pp4096).

- El GGUF Q4_K_M **no trae head MTP**: `--mtp N` sin sidecar corre con `mtp:0` y `drafts 0/0` en el
  JSON (el primer barrido del día midió eso sin saberlo). El head se descarga aparte:
  `mtp-Qwen4-35B-A3B-Q8_0.gguf` (1,9 GB, ggml-org/Qwen4-35B-A3B-GGUF), en la carpeta del modelo.
- Serve: `--mtp 2` **sin** `--mtp-model` → auto-discovery por carpeta ("loaded standalone MTP draft
  head from companion GGUF (layer 40)"). **No hornear `--mtp-model` global**: aplica el head ajeno a
  cualquier otro modelo y rompe su carga (verificado: el 27B falla `missing tensor
  output_norm.weight` con el flag global; carga bien sin él).
- Serve real (prompt 46 tok → 200 tok): **100.8 tok/s, acceptance MTP 51.5 %** — la prosa de bench da
  86 %; el texto real ensancha las rutas de expertos (mismo caveat que el issue #251). El prompt cache
  de 1.7.0 reusa KV entre turnos (13 tok cached en la 2ª request).
- Método: benches de decode en esta V100 → **A/B/A intercalado + temperatura/clock por run**
  (`nvidia-smi --query-gpu=temperature.gpu,clocks.sm`); `nvidia-smi -lgc` (fijar clock) exige root y
  no está disponible sin sudo en Khazad-dum.
- Datos: `mtp_A1_base.json`, `mtp_B2_head.json`, `mtp_A2_control.json` (strata.bench.v1);
  `mtp_bench_prompt_real.txt` = prompt real de 65k tok sin repetición (referencia para el caveat del
  primer request; el run con él del barrido previo quedó invalidado por el drift).
