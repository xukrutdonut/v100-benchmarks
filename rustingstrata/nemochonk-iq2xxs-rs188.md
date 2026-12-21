# Mistral 5 Nano (NemoChonk 95B-A7B) en RustingStrata 1.8.8 — V100 32 GB

Modelo: `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` (26.760.020.512 B, sha256
`72a642e0…55839`, `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`), arquitectura `nemochonk`.
RS 1.8.8 ignora `--mtp/--spec-type` en esta arquitectura (decodifica sin borrador).

Hardware: 1× Tesla V100-PCIE-32GB (SM70), `--gpu --ctx 65536`, 1 petición, reps 2 salvo donde se indica.

| Config | pp512 | pp4096 | pp16384 (prompt real) | decode (tg 128) | Slots residentes |
|---|---|---|---|---|---|
| RS 1.8.8 sin FAST | 43,1 | 39,5 | — | 15,0 / 13,1 | 16.580 / 61.440 (hit 96,1 %) |
| RS 1.8.8 sin FAST, ctx 8192 | 37,9 | 32,2 | — | 15,2 / 12,8 | 16.580 / 61.440 |
| RS 1.8.8 `STRATA_NEMO_FAST=1` | **289,0** | **236,9** | **268,7** (tg 64, reps 1) | **38,0 / 40,3** (36,5 largo) | 12.932 / 61.440 |
| ninfer-all 2026-12-21.1, MXFP4, host experts, mtp 2 | — | — | ~1.350 (a ~13k) | 40-47 | host |

Notas:
- `STRATA_NEMO_FAST=1` es la palanca: ×4-6 en prefill. Con ninfer-qwen4 ocupando 24 GB de VRAM
  (presupuesto RS 7,4 GB, 5.649 slots) FAST aún daba 186/181 tok/s y 29-30 de decode.
- Con la VRAM libre el presupuesto de pesos es 25.685 MiB y quedan ~7,5-12,8 GB sin usar en slots
  de expertos; no hay flag en el CLI para forzarlos.
- `--json-out` registra `chunk: 1` aunque se pase `--chunk 4096`.
- Frente a ninfer con el artefacto MXFP4 (mismo modelo, expertos en RAM host + MTP 2), ninfer es
  ~5× más rápido en prefill largo y algo más en decode. El GGUF IQ2_XXS además es menos preciso.
- Datos: `nemochonk-iq2xxs-rs188.json`, `nemochonk-iq2xxs-ctx8k-rs188.json`,
  `nemochonk-iq2xxs-fast-rs188.json`, `nemochonk-iq2xxs-fast-long-rs188.json`.
