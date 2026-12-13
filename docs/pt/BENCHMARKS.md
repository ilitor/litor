[English](../../BENCHMARKS.md) | [Español](../es/BENCHMARKS.md) | **Português**

# LITOR - Benchmarks

Medições em RTX 3060 12 GB (`sm_86`, DDR4) e GTX 1070 8 GB (`sm_61`, DDR4). Voltar ao [README](README.md).

## Swift-Qwen4 e Qwen4-35B-A3B (`qwen4exp`, RTX 3060 12 GB, `v0.0.6` 100% Lossless)

| Quant / Config | Ctx Ativo | KV | Prefill | Decode | Fidelidade / Notas |
|---|---|---|---|---|---|
| **`Swift-Qwen4 IQ3_XXS` (15.5 GB)** | 32K | `Q8` | **1,676.3 tok/s** | **89.1 tok/s** | 100% lossless (`--spec 4`, `k=8`, PLD + MTP) |
| **`Swift-Qwen4 IQ3_XXS` (15.5 GB)** | 248K (cap 256K) | `Q4` | **1,536.7 tok/s** | **74.9 tok/s** | Roteamento 100% lossless (`k=8`, `3/3` agulhas OK) |
| **`UD-IQ3_XXS` (15.5 GB)** | 8K | `Q8` | **1,203.6 tok/s** | **80.5 tok/s** | 100% lossless (`cold=0`) |
| **`UD-IQ3_XXS` (15.5 GB)** | 32K / 64K | `Q8` | **1,095.3 / 1,056.1 tok/s** | **78.7 / 79.6 tok/s** | Contexto cheio `KV Q8`, prefill BF16 Tensor Core |
| **`UD-IQ3_XXS` (15.5 GB)** | 128K | `Q8` | **1,038.1 tok/s** | **71.8 - 75.8 tok/s** | 128K cheio `KV Q8` + pool PLE/AVX2 assíncrono |
| **`UD-IQ3_XXS` (15.5 GB)** | 252K (cap 256K) | `Q8` | **848.0 - 935.5 tok/s** | **52.2 tok/s** | 256K quase cheio `KV Q8` em 12 GB VRAM |
| **`UD-Q4_K_XL` (36 GB split)** | 8K / 32K / 64K | `Q8` | **1,048.5 tok/s** (8K) | **62.2 / 60.1 - 62.6 tok/s** | SQL/Py/C++/HTML OK, 0% perda |
| **`UD-Q4_K_XL` (36 GB split)** | 128K / 252K | `Q8` | **863.4 tok/s** (252K) | **55.3 - 58.1 / 44.2 tok/s** | 100% lossless `KV Q8` |
| **`UD-Q4_K_XL` (Elástico 1M)** | **1,048,576** | `Q4` | **518.3+ tok/s** (58K) | **40.8 tok/s** | **5/5 agulhas** @ 58,220 tok, `vram_elastic=1` |
| **`UD-Q4_K_XL` (16 GB RAM `mmap`)** | 256K | `Q4` | **450+ tok/s** | **36.8 tok/s** | `mmap` AVX2 zero-copy + PLE `direct-nvme` |

### Auditoria de Fidelidade Qwen4 (`v0.0.3` vs Poda Anterior)

| Verificação | KLD | Cosseno | Max Diff | Resultado |
|---|---:|---:|---:|---|
| PLE `direct-nvme` vs `ram` | `0.000000` | `1.0000000` | `0.00000` | Bit-exact |
| Pool CPU AVX2 `1t` vs `6t` | `0.000000` | `1.0000000` | `0.00000` | Bit-exact |
| Default Lossless (`LITOR_Q4_TURBO=0`) | `0.000000` | `1.0000000` | `0.00000` | Zero perda de palavras |
| Modo Turbo opt-in (`L6..30`, `LITOR_Q4_TURBO=1`) | `0.017496` | `0.9757449` | `4.57488` | Poda L2-RMS + cold cap (não lossless) |
| Turbo anterior sem guard (`0.10/0.22`) | `0.082169` | `0.9403277` | `5.94384` | Removido (gerava erros) |

```text
KLD no Qwen4 vs Lossless (menor = melhor)
Turbo v0.0.3 (lossless) |                                        | 0.0000
L6..31 manual 0.065/0.12|########                                | 0.0175
Turbo anterior 0.10/0.22|########################################| 0.0822
```

## Ternary-Bonsai-2.5-27B (`qwen35`, RTX 3060 12 GB)

| Formato / Modo | Slots | Ctx / Slot | KV | Decode Agregado | VRAM Livre | Paridade |
|---|---|---|---|---|---|---|
| `Q2_0-mtp` (`--spec 4`) | 1 | 32,768 | `Q8` | **72 - 135 tok/s** | ~3.0 GB | 100% lossless |
| `Q2_0-mtp` (`--batch 2`) | 2 | 16,384 | `Q8` | **95.5 tok/s** (47.8/slot) | 2,057 MiB | **96/96 bit-exact** |
| `Q2_0-mtp` (`--batch 4`) | 4 | 8,192 | `Q8` | **92.0 tok/s** (23.0/slot) | 1,574 MiB | **96/96 bit-exact** |
| `PTQ1_0` / `PQ2_0` (`--kv q4`) | 1 | **128K** (12 GB) / **256K** (16 GB) | `Q4` | CUDA nativo (`T128B2`) | Cabe em 12/16 GB | `PTQ1_0` nativo |

## Inkling-2-Mini (`inkling2_loop`, RTX 3060 12 GB)

### Lossless vs Turbo v2 (Opt-In)

| Quant | Modo | Experts VRAM | Decode | Prefill 2K | KLD vs Lossless | Top-1 | Recall 2K |
|---|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` (9.1 GB) | Lossless / **Turbo v2** | 3,072 / 3,072 | **91.1** / **115.5 tok/s** | **1,388 / 1,475 tok/s** | `0.000` / `0.0289` | 100% / 93.8% | 4/4 |
| `UD-IQ3_XXS` (11.7 GB) | Lossless / **Turbo v2** | 2,819 / 2,929 | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | `0.000` / `0.0254` | 100% / 95.3% | 4/4 |
| `UD-Q4_K_XL` (17.6 GB) | Lossless / **Turbo v2** | 1,970 / 2,202 | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** | `0.000` / `0.0257` | 100% / 95.2% | 4/4 |

### Escala de Contexto Longo (65K - 259K Ativo, RTX 3060 12 GB)

| Quant | Ctx Ativo | KV / Modo | Experts VRAM | Prefill | Decode | Agulha |
|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` | 65K / 130K / 259K | `Q8 Lossless` | 2,872 / 2,393 / 1,570 | 1,262 / 963 / 584 | **66.3 / 48.4 / 26.6 tok/s** | OK |
| `UD-Q2_K_XL` | 130K / 259K | `Q4 Full + Q8 SWA` | 2,864 / 2,296 | 1,007 / 680 | **68.8 / 45.3 tok/s** (66.0 Turbo) | OK |
| `UD-IQ3_XXS` | 65K / 130K | `Q8 Lossless` | 2,271 / 1,944 | 806 / 651 | **44.0 / 32.9 tok/s** | OK |
| `UD-IQ3_XXS` | 130K / 259K | `Q4 Full + Q8 SWA` | 2,269 / 1,899 | 698 / 511 | **44.4 / 31.6 tok/s** (52.1 Turbo) | OK |
| `UD-Q4_K_XL` | 65K / 130K | `Q4 Full + Q8 SWA` | 1,754 / 1,652 | 395 / 354 | **22.4 / 19.2 tok/s** (46.8 Turbo) | OK |

### Comparação Entre Motores (`UD-Q4_K_XL` na RTX 3060 12 GB)

| Motor | Decode (méd. 32K-262K) | Prefill 2K | Ctx Máx |
|---|---|---|---|
| **LITOR Turbo v2** | **79.7 tok/s** (**2.58x**) | **584 tok/s** | 262K |
| **LITOR Lossless** | **36.7 tok/s** (**+19%**) | **403 tok/s** | 262K |
| Maya v1.1.75 (sem draft) | 30.9 tok/s | - | 262K |
| Strata 0.1.71 (`SQv2-20`) | 25.9 tok/s | 360 tok/s (4K) | 60K |

### GTX 1070 8 GB (`sm_61`, `v0.0.6` 100% Lossless `DP4A` + cuBLAS)

| Modelo | Ctx | Prefill 2K (`v0.0.5` -> `v0.0.6`) | Decode (`v0.0.5` -> `v0.0.6`) | Paridade |
|---|---|---|---|---|
| `Inkling-2-Mini-UD-Q2_K_XL` | 16K (`res 512`) | `62.8` -> **`233.0 tok/s`** (**3.71x**) | `17.3` -> **`19.5 tok/s`** (`+13.1%`) | **64/64 bit-exact** |
| `Inkling-2-Mini-UD-Q2_K_XL` | 16K (`res 768`) | `68.7` -> **`246.1 tok/s`** (**3.58x**) | `21.3` -> **`22.2 tok/s`** | **64/64 bit-exact** |
| `Inkling-2-Mini-UD-IQ3_XXS` | 16K (`res 768`) | `47.3` -> **`177.2 tok/s`** (**3.75x**) | `11.7` -> **`13.6 tok/s`** (`+16.5%`) | **64/64 bit-exact** |
| `Inkling-2-Mini-UD-Q2_K_XL` (172K) | 172K | `124 tok/s` (anterior) | **42.7 / 50.9 tok/s** (Lossless / Turbo) | **120/120** (`KLD 0.00058`) |

## RAM Estimada do Sistema

| Modelo | RAM Est. | Notas |
|---|---|---|
| `Ternary-Bonsai-2.5-27B` (`PTQ1_0`/`Q2_0-mtp`) | 16 GB | ~8-11 GB consumo |
| `Inkling-2-Mini` (`UD-Q2_K_XL` / `UD-IQ3_XXS`) | 16 GB | ~10-15 GB consumo |
| `Inkling-2-Mini` (`UD-Q4_K_XL`) | 32 GB | ~19-22 GB híbrido |
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`) | 16 GB (`mmap`) / 32 GB (RAM full) | RAM 3 níveis + `mmap` AVX2 + PLE `direct-nvme` |
