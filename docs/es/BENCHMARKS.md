[English](../../BENCHMARKS.md) | **Español** | [Português](../pt/BENCHMARKS.md)

# LITOR - Benchmarks

Mediciones en RTX 3060 12 GB (`sm_86`, DDR4) y GTX 1070 8 GB (`sm_61`, DDR4). Volver al [README](README.md).

## Qwen4-35B-A3B (`qwen4exp`, RTX 3060 12 GB)

| Config (`UD-Q4_K_XL`, 36 GB split) | Ctx | KV | Expertos VRAM | Prefill | Decode | Calidad / Recall |
|---|---|---|---|---|---|---|
| **Lossless Default (`--spec 2`)** | 256K | `Q8` | 3,176 / 10,240 | **518+ tok/s** | **41.3 - 56.0 tok/s** | SQL/Py/C++/HTML OK, 0% pérdida |
| **Turbo Lossless (`GPU_MISS_PCT=20`)** | 256K | `Q8` | 3,176 / 10,240 | **518+ tok/s** | **51.1 tok/s** (HTML) | **0.000 KLD extra**, 100% lossless |
| **Contexto Elástico 1M (`KV Q4`)** | **1,048,576** | `Q4` | 3,200+ / 10,240 | **518.3 tok/s** (58K) | **40.8 tok/s** | **5/5 agujas** @ 58,220 tok, `vram_elastic=1` |
| **Modo 16 GB RAM (`mmap` AVX2)** | 256K | `Q4` | 3,200+ / 10,240 | **450+ tok/s** | **36.8 tok/s** | 4,984 expertos `mmap` zero-copy + PLE `direct-nvme` |
| Sin MTP (`--spec 0`) | 256K | `Q8` | 3,176 / 10,240 | 518+ tok/s | 31.4 tok/s | Referencia (`--spec 2` = **1.61x** lossless) |

### Auditoría de Fidelidad Qwen4 (`v1.0.2` vs Poda Anterior)

| Prueba | KLD | Coseno | Max Diff | Resultado |
|---|---:|---:|---:|---|
| PLE `direct-nvme` vs `ram` | `0.000000` | `1.0000000` | `0.00000` | Bit-exact |
| Pool CPU AVX2 `1t` vs `6t` | `0.000000` | `1.0000000` | `0.00000` | Bit-exact |
| Turbo Qwen4 `v1.0.2` (`cold=0`) | `0.000000` | `1.0000000` | `0.00000` | Cero pérdida en palabras |
| Override manual por capas (`L6..31`, `0.065/0.12`) | `0.017496` | `0.9757449` | `4.57488` | Guard seguro opt-in |
| Turbo anterior sin guard (`0.10/0.22`) | `0.082169` | `0.9403277` | `5.94384` | Eliminado (rompía palabras) |

```text
KLD en Qwen4 vs Lossless (menor = mejor)
Turbo v1.0.2 (lossless) |                                        | 0.0000
L6..31 manual 0.065/0.12|########                                | 0.0175
Turbo anterior 0.10/0.22|########################################| 0.0822
```

## Ternary-Bonsai-2.5-27B (`qwen35`, RTX 3060 12 GB)

| Formato / Modo | Slots | Ctx / Slot | KV | Decode Agregado | VRAM Libre | Paridad |
|---|---|---|---|---|---|---|
| `Q2_0-mtp` (`--spec 4`) | 1 | 32,768 | `Q8` | **72 - 135 tok/s** | ~3.0 GB | 100% lossless |
| `Q2_0-mtp` (`--batch 2`) | 2 | 16,384 | `Q8` | **95.5 tok/s** (47.8/slot) | 2,057 MiB | **96/96 bit-exact** |
| `Q2_0-mtp` (`--batch 4`) | 4 | 8,192 | `Q8` | **92.0 tok/s** (23.0/slot) | 1,574 MiB | **96/96 bit-exact** |
| `PTQ1_0` / `PQ2_0` (`--kv q4`) | 1 | **128K** (12 GB) / **256K** (16 GB) | `Q4` | CUDA nativo (`T128B2`) | Entra en 12/16 GB | `PTQ1_0` nativo |

## Inkling-2-Mini (`inkling2_loop`, RTX 3060 12 GB)

### Lossless vs Turbo v2 (Opt-In)

| Quant | Modo | Expertos VRAM | Decode | Prefill 2K | KLD vs Lossless | Top-1 | Recall 2K |
|---|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` (9.1 GB) | Lossless / **Turbo v2** | 3,072 / 3,072 | **91.1** / **115.5 tok/s** | **1,388 / 1,475 tok/s** | `0.000` / `0.0289` | 100% / 93.8% | 4/4 |
| `UD-IQ3_XXS` (11.7 GB) | Lossless / **Turbo v2** | 2,819 / 2,929 | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | `0.000` / `0.0254` | 100% / 95.3% | 4/4 |
| `UD-Q4_K_XL` (17.6 GB) | Lossless / **Turbo v2** | 1,970 / 2,202 | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** | `0.000` / `0.0257` | 100% / 95.2% | 4/4 |

### Escalado de Contexto Largo (65K - 259K Activo, RTX 3060 12 GB)

| Quant | Ctx Activo | KV / Modo | Expertos VRAM | Prefill | Decode | Aguja |
|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` | 65K / 130K / 259K | `Q8 Lossless` | 2,872 / 2,393 / 1,570 | 1,262 / 963 / 584 | **66.3 / 48.4 / 26.6 tok/s** | OK |
| `UD-Q2_K_XL` | 130K / 259K | `Q4 Full + Q8 SWA` | 2,864 / 2,296 | 1,007 / 680 | **68.8 / 45.3 tok/s** (66.0 Turbo) | OK |
| `UD-IQ3_XXS` | 65K / 130K | `Q8 Lossless` | 2,271 / 1,944 | 806 / 651 | **44.0 / 32.9 tok/s** | OK |
| `UD-IQ3_XXS` | 130K / 259K | `Q4 Full + Q8 SWA` | 2,269 / 1,899 | 698 / 511 | **44.4 / 31.6 tok/s** (52.1 Turbo) | OK |
| `UD-Q4_K_XL` | 65K / 130K | `Q4 Full + Q8 SWA` | 1,754 / 1,652 | 395 / 354 | **22.4 / 19.2 tok/s** (46.8 Turbo) | OK |

### Comparativa Entre Motores (`UD-Q4_K_XL` en RTX 3060 12 GB)

| Motor | Decode (prom. 32K-262K) | Prefill 2K | Ctx Máx |
|---|---|---|---|
| **LITOR Turbo v2** | **79.7 tok/s** (**2.58x**) | **584 tok/s** | 262K |
| **LITOR Lossless** | **36.7 tok/s** (**+19%**) | **403 tok/s** | 262K |
| Maya v1.1.75 (sin draft) | 30.9 tok/s | - | 262K |
| Strata 0.1.71 (`SQv2-20`) | 25.9 tok/s | 360 tok/s (4K) | 60K |

### GTX 1070 8 GB (`sm_61`)

| Modelo | Ctx | Decode (Lossless / Turbo) | Prefill 2K | Paridad vs `llama.cpp` |
|---|---|---|---|---|
| `Inkling-2-Mini-UD-Q2_K_XL` | 172K | **42.7 / 50.9 tok/s** | **124 tok/s** | **120/120** (`KLD 0.00058`) |

## RAM Estimada del Sistema

| Modelo | RAM Est. | Notas |
|---|---|---|
| `Ternary-Bonsai-2.5-27B` (`PTQ1_0`/`Q2_0-mtp`) | 16 GB | ~8-11 GB consumo |
| `Inkling-2-Mini` (`UD-Q2_K_XL` / `UD-IQ3_XXS`) | 16 GB | ~10-15 GB consumo |
| `Inkling-2-Mini` (`UD-Q4_K_XL`) | 32 GB | ~19-22 GB híbrido |
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | 16 GB (`mmap`) / 32 GB (RAM full) | RAM 3 niveles + `mmap` AVX2 + PLE `direct-nvme` |
