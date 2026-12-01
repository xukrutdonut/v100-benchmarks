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
