# Mistral 5 Nano (NemoChonk) y Muse Glimmer en NInfer-all — V100

Bench de dos artefactos de la familia nueva de `WaveCut/*-NInfer-all` (formato NInfer v4)
sobre 1× Tesla V100-PCIE-32GB (Khazad-dum, OCuLink), motor **ninfer-all 2026-12-19.9**
(`ninfer-linux-x64-cuda12.9-sm60-61-70-75-80-86-89`, sm_70).

| Artefacto | Repo HF | Bytes | sha256 |
|---|---|---:|---|
| Mistral 5 Nano 95B-A7B Preview MXFP4 | `WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all` | 61.109.582.336 | `338618b4…c1f4792` |
| Muse Glimmer 1.5 30B NVFP4 | `WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all` | 19.305.465.860 | `8233f24a…de86da` |

Ambos verificados por sha256 contra el LFS de HF. La conversión v4 preserva los expertos MXFP4
originales; el fichero incluye Tekken v15, encoder Pixtral (Muse: visión; Nano: 3,05 GiB BF16) y
drafter MTP/DFlash.

## Conclusión

**Mistral 5 Nano gana a Muse Glimmer en todo** (~3× decode, ~2,3× prefill largo) pero queda por
debajo de Qwen4-35B-A3B en la V100:

| Modelo / config | VRAM | Corto (55–199 tok) TTFT · prefill · decode | Largo (~13k) TTFT · prefill · decode |
|---|---|---|---|
| Mistral 5 Nano host, MTP 2 | 31.984 MiB | 2,3 s · 24 · **46,9** | 9,3 s · 1.350 · **39,5** |
| Mistral 5 Nano host, `--spec none` | 31.966 MiB | 2,2 s · 26 · 45,9 | 8,9 s · 1.410 · 41,4 |
| Muse Glimmer, DFlash2 | 21.410 MiB | 0,57 s · 347 · 13,5 | 22,3 s · 593 · 17,9 |
| Muse Glimmer, `--spec none` | 19.386 MiB | 0,54 s · 373 · **15,2** | 22,2 s · 596 · 14,1 |
| Qwen4-35B-A3B (referencia) | 31.522 MiB | 0,34 s · 233 · 97,6 | 7,5 s · 1.820 · 99,9 |

- Nano carga en 193–225 s (53,8 GiB; 44,6 GiB de expertos pinneados en RAM host) y llena la VRAM;
  `--no-thinking` = low effort y el modelo sigue razonando (214/320 tokens de reasoning en corto).
  El MTP apenas aporta en V100 con expertos en RAM (aceptación 44–52 %).
- Muse NVFP4 va por ruta W4A16 en Volta (sin tensor cores FP4): 14–15 tok/s. DFlash2 empeora
  (aceptación 6–13 %): usar `--spec none`.
- Referencia del autor (V100 SXM2 300 W, release 19.10, ctx 65.536, 4096/64k tok): 64,8/63,7 tok/s
  sin drafts y 78,7/80,4 con MTP 2; nos quedamos cortos por 19.9 vs 19.10 (cambio de cache E4M3 en
  V100), tarjeta PCIe 250 W y ECC activo.

## Ficheros

- [`resultados.md`](resultados.md) — tabla y notas completas del bench.
- [`data/bench-mistral5-muse-2026-12-21.jsonl`](data/bench-mistral5-muse-2026-12-21.jsonl) — medidas crudas (por petición, línea `req#N done` del journal).
- [`bench_models.py`](bench_models.py) — orquestador: para `ninfer-qwen4`, lanza cada brazo con
  `systemd-run`, mide por streaming (TTFT, usage, cache 0) y restaura producción.
- [`bench_qwen4_ref.py`](bench_qwen4_ref.py) — misma sonda contra Qwen4 de producción.

Reproducir: `python3 bench_models.py muse-default muse-nospec nano-default nano-nospec`
(necesita `ninfer-qwen4` como unidad parada/arrancada y el binario en
`~/modelos-local/ninfer/bin/ninfer-all-2026-12-19.9/ninfer-serve`; rutas hardcodeadas al setup
de Khazad-dum).
