[English](../../BENCHMARKS.md) | **Español** | [Português](../pt/BENCHMARKS.md)

# LITOR - Benchmarks y Comparativas

Datos de rendimiento y calidad medidos para `litor-engine` (motor CUDA/C++20 basado en [Strata](https://github.com/Niko1221/Strata)). Volver al [README en espanol](README.md).

- [Resumen por modelo (RTX 3060 12 GB)](#resumen-por-modelo-rtx-3060-12-gb)
- [Servicio en paralelo en Ternary-Bonsai (`qwen35`)](#servicio-en-paralelo-en-ternary-bonsai-qwen35)
- [Modo Turbo v2 (opt-in) vs Turbo v1 vs 100% Lossless](#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless)
- [Auditoria de fidelidad Lossless real (referencia FP32 y sampler)](#auditoria-de-fidelidad-lossless-real-referencia-fp32-y-sampler)
- [Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)](#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb)
- [Proyeccion estimada por GPU (RTX 5060 Ti 16 GB y GTX 1070 8 GB)](#proyeccion-estimada-por-gpu-rtx-5060-ti-16-gb-y-gtx-1070-8-gb)
- [Escalado por contexto y cache de sesiones (RTX 3060 12 GB)](#escalado-por-contexto-y-cache-de-sesiones-rtx-3060-12-gb)
- [Rendimiento en GTX 1070 8 GB (Pascal `sm_61`)](#rendimiento-en-gtx-1070-8-gb-pascal-sm_61)
- [Calidad por GB (KLD vs referencia SQ-20)](#calidad-por-gb-kld-vs-referencia-sq-20)
- [Entorno de pruebas y notas](#entorno-de-pruebas-y-notas)

## Resumen por modelo (RTX 3060 12 GB)

| Modelo | Arquitectura | Archivo / cuantizacion | Tamano archivo | RAM estimada (DDR4) | Contexto max. | Decode (Lossless / Turbo v2) | Prefill 2K (Lossless / Turbo v2) | Notas |
|---|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario) | ~7.9 GB | ~9 - 11 GB | 32K (`1x`), 16K (`2x`), 8K (`4x`) | **72 - 135 tok/s** solo / **95.5 agg** (`2x`) | **1,400+ tok/s** | 100% lossless; IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8, paralelo `1..8` |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | ~10 - 12 GB (+2-4 GB cache chats opcional) | 256K (KV INT8) | **91.1** / **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | `3,072/3,072` expertos en VRAM, MMQ INT8, Single Mega-Graph |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~10.9 - 11.7 GB | ~13 - 15 GB | 256K (KV INT8) | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | `2,819 - 2,929/3,072` expertos VRAM en 12 GB, mejor calidad/GB en 12 GB |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` (hibrido 12 GB) | ~17.6 GB | ~19 - 22 GB | 256K (KV elastico) | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** | `1,970` (Lossless) / `2,202` (Turbo v2) expertos VRAM en 12 GB, sin degradacion de 32K a 262K |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0` / `Q4_K` / `Q5_K` | Variable | Tamano archivo + ~2 GB | 128K | Pendiente | Pendiente | Runtime CUDA nativo |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~0.7 - 1.3 GB | ~1.5 - 2.5 GB | - | Embeddings 1024-d | - | Texto, imagen y video via `/v1/embeddings` |

## Servicio en paralelo en Ternary-Bonsai (`qwen35`)

Medido en vivo en **RTX 3060 12 GB** con `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (`--spec 4 --kv q8 --prefill 1024`), pools aislados KV + SSM + conv por slot y CUDA Graphs por slot (`g_verify`, `g_rest`):

| Configuracion | Slots activos | Contexto por slot | Decode agregado | Decode por slot | VRAM libre | Paridad greedy vs solo | Cancelacion (`BSTOP`) |
|---|---|---|---|---|---|---|---|
| Solo por defecto (`--batch 1`) | 1 | 32,768 | **72 - 135 tok/s** | **72 - 135 tok/s** | ~3.0 GB | Referencia (100%) | Instantanea |
| **Paralelo 2x (`--batch 2`)** | 2 simultaneos | 16,384 / slot | **95.5 tok/s** | **47.8 tok/s** | **2,057 MiB** | **96 / 96 bit-exact** (ambos slots) | Slot 0 cancelado (`reused=26`), slot 1 termino limpio |
| **Paralelo 4x (`--batch 4`)** | 4 simultaneos | 8,192 / slot | **92.0 tok/s** | **23.0 tok/s** | **1,574 MiB** | **96 / 96 bit-exact** (todos) | Independiente por slot |
| Paralelo 2x ctx alto (`--batch 2`) | 2 simultaneos | 32,768 / slot | **95.5 tok/s** | **47.8 tok/s** | 957 MiB | **96 / 96 bit-exact** | Auto-limitado a `2x16K` en 12 GB por margen WDDM |

Limites automaticos seguros por slot segun VRAM (`qwen35_ctx_limit`):
- **GPU de 12 GB (ej. RTX 3060)**: `1x32K`, `2x16K`, `4x8K`, `8x4K`.
- **GPU de 16 GB (ej. RTX 5060 Ti 16 GB)**: `1x131K` (default 64K), `2x64K`, `4x32K`, `8x16K`.

## Modo Turbo v2 (opt-in) vs Turbo v1 vs 100% Lossless

El modo por defecto de LITOR (`turbo=False`) es **100% lossless** (sin poda de expertos ni recuantizacion de pesos del GGUF). El checkbox **Modo Turbo** en LITOR Studio (o `--turbo` en `LITOR.bat` / `turbo: true` en `POST /api/runtime`) activa **Modo Turbo v2** en modelos Inkling MoE:
- **Umbrales de ruteo por capas**: `--expert-min 0.085` en capas externas (`blk.0..5, 18..23`) manteniendo mas suave el nucleo repetido 3x (`blk.6..17`, 36 de 48 visitas) en `LITOR_INK_CORE_MIN=0.075`, con tope de masa acumulada `LITOR_INK_ROUTE_MASS=0.45` y proteccion top-2.
- **Renormalizacion exacta preservadora de varianza L2-RMS (`LITOR_INK_EXPERT_RENORM=2`)**: restaura la energia residual (`sqrt(sum(s_all^2) / sum(s_kept^2))`) tanto en `route_token` como en poda cold externa sin el sobre-escalado que genera loops con renormalizacion L1 ingenua.
- **Salto de expertos cero en prefill**: `sort_kernel`, `mmq_gather`, `situ_quantize`, `situ_f16` y `sum_kernel` omiten expertos podados antes de gather/quant/MMQ GEMM, acelerando directamente el prefill 2K+.
- **Throttling cold externo + compactacion NVFP4**: `LITOR_INK_COLD_MIN=0.14`, `LITOR_INK_COLD_CAP=1`, `LITOR_INK_COLD_MASS=0.30` (solo capas externas), `LITOR_INK_EXP_NVFP4=1` (`Q8_0 -> NVFP4` en `blk.20..23`) y `--attn-quant q4_k` (tambien disponible `--attn-quant smart` por CLI para mantener `attn_k/v/rel` en `Q6_K`).
- En `qwen35` (Ternary-Bonsai), Modo Turbo solo ajusta `--spec 4` -> `--spec 5`, manteniendo **100% lossless**.

Medicion real en **RTX 3060 12 GB** (KLD top-16 exacto y coincidencia Top-1 sobre 889 tokens mixtos de codigo/matematica/espanol + recall 4/4 en 2K + decode real):

| Modelo (`Inkling-2-Mini`) | Modo | Expertos VRAM | Decode (`tok/s`) | Prefill 2K (`tok/s`) | KLD vs Lossless | Top-1 | Recall 2K | Loops |
|---|---|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` (hibrido 12 GB) | **Lossless** (default) | 1,970 / 3,072 | 37.1 tok/s | 402.5 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-Q4_K_XL` (hibrido 12 GB) | Turbo v1 (anterior) | 2,202 / 3,072 | 69.3 tok/s | 534.8 - 566.4 tok/s | `0.02641` | 94.3% | 4/4 | 0% |
| `UD-Q4_K_XL` (hibrido 12 GB) | **Turbo v2** | 2,202 / 3,072 | **79.7 tok/s** (**+15% vs v1**, **2.15x**) | **583.8 tok/s** (**+9.2% vs v1**, **+45%**) | **`0.02568`** | **95.2%** | **4/4** | **0%** |
| `UD-IQ3_XXS` | **Lossless** (default) | 2,819 / 3,072 | 74.6 tok/s | 916.7 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-IQ3_XXS` | Turbo v1 (anterior) | 2,929 / 3,072 | 97.0 tok/s | 1,040.7 tok/s | `0.02681` | 95.5% | 4/4 | 0% |
| `UD-IQ3_XXS` | **Turbo v2** | 2,929 / 3,072 | **98.5 tok/s** (**+32%**) | **1,054.0 tok/s** (**+15%**) | **`0.02544`** (**-5.1%**) | 95.3% | **4/4** | **0%** |
| `UD-Q2_K_XL` | **Lossless** (default) | 3,072 / 3,072 | 91.1 tok/s | 1,387.7 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-Q2_K_XL` | Turbo v1 (anterior) | 3,072 / 3,072 | 114.2 tok/s | 1,258.7 - 1,467.4 tok/s | `0.02412` | 93.5% | 4/4 | 0% |
| `UD-Q2_K_XL` | **Turbo v2** | 3,072 / 3,072 | **114.8 - 115.5 tok/s** (**+26%**) | **1,474.7 tok/s** (**+17.2% vs v1 previo**) | `0.02888` (`0.02370` con `smart`) | **93.8%** | **4/4** | **0%** |

## Auditoria de fidelidad Lossless real (referencia FP32 y sampler)

Medido en **RTX 3060 12 GB** directamente contra `--experts ref` (expertos de referencia en FP32) y logits completos del vocabulario. Cambiar el default lossless de LITOR a **KV cache Q8** (full y SWA), **proxy de cabeza 2-bit / 4096** (`0/20` perdidos en top-20 en 21 pasos seguidos vs `6-7/20` y `28-31/64` con 1-bit), acumulacion **FP32 en cuBLAS** (`LITOR_INK_GEMM16=0`), **router y controladores de loop en FP16 exacto** (`ROUTER8=0, CTRL8=0`), muestreo determinista **Gumbel-Max `top_k=0`** sobre los 4,096 candidatos (y fallback full-vocab), y el perfil oficial de Unsloth para `inkling2_loop` (`temperature=1.0, top_p=1.0, top_k=0`) redujo drasticamente el error numerico sin sacrificar velocidad ni contexto 262K:

| Modelo (`Inkling-2-Mini`) | Default anterior (KV Q4 + Head 1b) | **Nuevo Lossless real (KV Q8 + Head 2b/4096)** | Reduccion KLD | Top-1 vs Ref FP32 | Perdidos Top-20 (21 pasos) | Decode 32K - 262K |
|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` | `KLD 0.10387` (FP32) / `0.04453` (287t) | **`KLD 0.00527`** (FP32) / **`0.00587`** (287t) | **19.7x** / **7.6x** | **100.0%** (antes 91.7%) | **0 / 420** (0/1,344 top-64) | 33.9 - 37.2 tok/s (`72.0 - 75.4` Turbo v2) |
| `UD-IQ3_XXS` | `KLD 0.06745` (FP32) / `0.05036` (287t) | **`KLD 0.00880`** (FP32) / **`0.01204`** (287t) | **7.7x** / **4.2x** | **100.0%** (antes 87.5%) | **0 / 420** (1/1,344 top-64) | 71.6 - 73.9 tok/s (`96.4 - 96.8` Turbo v2) |
| `UD-Q2_K_XL` | `KLD 0.05780` (FP32) / `0.03562` (287t) | **`KLD 0.01942`** (FP32) / **`0.00686`** (287t) | **3.0x** / **5.2x** | 87.5% / **94.8%** (287t) | **0 / 420** (1/1,344 top-64) | 91.3 - 91.5 tok/s (`114.6 - 115.0` Turbo v2) |

## Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)

Mediciones realizadas en la misma **RTX 3060 12 GB** (PCIe 3.0 x16, memoria DDR4).

> **Nota sobre cuantizaciones:** la comparativa contra Maya v1.1.75 usa exactamente el **mismo archivo `UD-Q4_K_XL.gguf`** (~17.6 GB, hibrido VRAM+RAM en 12 GB) en ambos motores, mostrando tanto LITOR **100% Lossless** (default) como **Modo Turbo v2** (opt-in). Se incluye `UD-Q2_K_XL` (~9.1 GB, 100% residente en 12 GB VRAM) como referencia.

### Decode y prefill (CLI / benchmark sintetico)

| Motor | Archivo | Expertos en VRAM | Decode (corto) | Decode (2K) | Decode (20K) | Prefill 2K | Prefill 20K | Contexto |
|---|---|---|---|---|---|---|---|---|
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Turbo v2) | 3,072 / 3,072 | **115.5 tok/s** | **110.5 tok/s** | **92.0 tok/s** | **1,475 tok/s** | **1,240+ tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Lossless) | 3,072 / 3,072 | **91.1 tok/s** | **88.9 tok/s** | 77.2 tok/s | **1,388 tok/s** | **1,168 tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Turbo v2) | 2,929 / 3,072 | **98.5 tok/s** | **95.0 tok/s** | - | **1,054 - 1,150 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Lossless) | 2,819 / 3,072 | **74.6 tok/s** | **76.4 tok/s** | - | **917 - 1,098 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Turbo v2) | 2,202 / 3,072 | **79.7 tok/s** | **82.0+ tok/s** | - | **584 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Lossless) | 1,970 / 3,072 | **37.1 tok/s** | **51.0 tok/s** | - | **403 tok/s** | - | **262,144** |
| Strata upstream 0.1.65 | `SQ-10.strata` | 3,072 / 3,072 | 33.3 tok/s | 31.5 tok/s | 27.4 tok/s | 532 tok/s | 305 tok/s | ~30K (auto) |
| Strata upstream 0.1.66 | `SQ-10.strata` (con DSpark) | 2,710 / 3,072 | 34.4 tok/s | - | - | 214.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `UD-Q2_K_XL.gguf` (`--draft off`) | 1,246 / 3,072 | 12.5 tok/s | - | - | 29.9 tok/s | - | 32,768 |
| Strata upstream 0.1.71 | `SQv2-20` (hibrido RAM+VRAM) | 1,213 / 3,072 | 25.9 tok/s | - | 10.0 tok/s (16K) | 360 tok/s (4K) | 344 tok/s (16K) | 60K (3.8 dec) |

### Decode en tareas reales: mismo archivo `UD-Q4_K_XL` vs Maya v1.1.75 (greedy 900 tokens)

| Escenario | **LITOR (`UD-Q4_K_XL`, Turbo v2)** | **LITOR (`UD-Q4_K_XL`, Lossless)** | Maya v1.1.75 (`UD-Q4_K_XL`, sin drafter) | Maya v1.1.75 (`UD-Q4_K_XL`, con drafter) | Ref. LITOR (`UD-Q2_K_XL`, 100% VRAM) |
|---|---|---|---|---|---|
| Codigo nuevo (ctx 32K) | **78.0 - 80.9 tok/s** | 35.0 tok/s | 35.1 tok/s | 23.6 tok/s | 110.7 tok/s |
| Prosa (ctx 32K) | **79.7 - 83.5 tok/s** | 39.7 tok/s | 23.9 tok/s | 9.7 tok/s | 110.5 tok/s |
| Edicion de archivo (ctx 32K) | **78.5+ tok/s** | 35.7 tok/s | 33.9 tok/s | 22.0 tok/s | 105.0 tok/s |
| Codigo nuevo (ctx 262K) | **77.8+ tok/s** | 34.9 tok/s | 34.4 tok/s | 21.6 tok/s | 109.9 tok/s |
| Prosa (ctx 262K) | **79.5+ tok/s** | 39.5 tok/s | 24.0 tok/s | 9.3 tok/s | 109.9 tok/s |
| Edicion (ctx 262K) | **78.0+ tok/s** | 35.4 tok/s | 33.8 tok/s | 18.6 tok/s | 104.6 tok/s |
| **Promedio (`UD-Q4_K_XL`)** | **~79.7 tok/s** (**2.58x** Maya) | **36.7 tok/s** (**+19%** Maya) | 30.9 tok/s | 17.5 tok/s | 108.4 tok/s |

## Proyeccion estimada por GPU (RTX 5060 Ti 16 GB y GTX 1070 8 GB)

> **Aclaracion metodologica:** los valores marcados como **Medido** corresponden a corridas reales en hardware fisico; los marcados como **Estimado** son proyecciones analiticas roofline calibradas sobre las mediciones reales de RTX 3060 12 GB (360 GB/s, PCIe 3.0 x16, `sm_86`) y GTX 1070 8 GB (256 GB/s, `sm_61`), considerando ancho de banda GDDR7 (448 GB/s en RTX 5060 Ti 16 GB, `sm_120`), cache L2 de 32 MB, capacidad de VRAM de 16 GB (+4 GB para expertos residentes) y aceleracion Tensor Core Blackwell en prefill.

| GPU | Modelo | Expertos / VRAM | Decode Lossless | Decode Turbo v2 | Prefill 2K | Tipo |
|---|---|---|---|---|---|---|
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Ternary-Bonsai-2.5-27B` (`1x64K` / `2x64K` / `4x32K`) | 100% VRAM (~5.6 GB libres) | ~165 - 185 tok/s (greedy) / ~95 - 130 chat | ~170 - 190 tok/s (`--spec 5`) | ~2,500 - 3,200 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | ~125 - 140 tok/s | ~155 - 170 tok/s | ~2,400 - 2,800 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 3,072 / 3,072 (100% VRAM) | ~100 - 115 tok/s | ~130 - 145 tok/s | ~2,000 - 2,400 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | ~2,850 - 2,950 / 3,072 (~94% VRAM) | ~75 - 95 tok/s | ~110 - 130 tok/s | ~1,200 - 1,550 tok/s | Estimado |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | 1,970 / 2,202 de 3,072 | **37.1 tok/s** | **79.7 tok/s** | **403 / 584 tok/s** | **Medido** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 2,819 / 2,929 de 3,072 | **74.6 tok/s** | **98.5 tok/s** | **917 / 1,054 tok/s** | **Medido** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | **91.1 tok/s** | **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | **Medido** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (172K) | Parcial + KV elastico | **42.7 tok/s** | **50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | **Medido** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (64K) | ~1,650 / 3,072 (~54% VRAM) | ~20 - 28 tok/s | ~38 - 48 tok/s | ~90 - 115 tok/s | Estimado |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (32K) | ~1,050 / 3,072 (~34% VRAM) | ~10 - 15 tok/s | ~22 - 32 tok/s | ~50 - 70 tok/s | Estimado |

## Escalado por contexto y cache de sesiones (RTX 3060 12 GB)

### Flujo real a traves de LITOR Server (`Inkling-2-Mini-UD-Q2_K_XL`, ctx 262K)

| Solicitud | Lectura de prompt | Decode |
|---|---|---|
| Chat A (prompt de 3,508 tokens) | 3,508 tok en 3.38 s (~1,038 tok/s) | **105.8 tok/s** |
| Chat B (prompt de 29 tokens) | 29 tok en 0.30 s | **115.4 tok/s** |
| Vuelta a Chat A (restaurado desde RAM) | 22 tok nuevos en 0.37 s | **105.9 tok/s** |
| Thinking activado (`17 x 23`) | - | **115.8 tok/s** |
| Vision (`mmproj-F16` + imagen) | 234 tok en 0.58 s | **112.6 tok/s** |
| Contexto largo (64K activos, KV INT8 en VRAM) | - | **~75 tok/s** |

### Escalado en contexto pesado real (65K / 130K / 259K activos completos, RTX 3060 12 GB)

Medido con corpus real de codigo de repositorio y needle de auditoria (`ALPHA-7942-DELTA`) con ventana llena (guard elastico WDDM + `kv_q8t` coalescido 2-pass + modo opcional `Q4 Full + Q8 SWA`):

| Modelo (`Inkling-2-Mini`) | Contexto activo | KV / Modo | Expertos VRAM | Prefill (`tok/s`) | Decode (`tok/s`) | Needle | KLD PF / DEC 65K vs Legacy Q8 |
|---|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` | **65,000** | `Q8 Lossless` | 2,872 / 3,072 | **1,262.0 tok/s** (+4.8%) | **66.30 tok/s** (+10.8%) | **OK** | **`0.00000` / `0.00306`** |
| `UD-Q2_K_XL` | **130,000** | `Q8 Lossless` | 2,393 / 3,072 | **962.5 tok/s** (+6.7%) | **48.40 tok/s** (+26.2%) | **OK** | - |
| `UD-Q2_K_XL` | **259,000** | `Q8 Lossless` | 1,570 / 3,072 | **583.7 tok/s** (sin stall) | **26.62 tok/s** | **OK** | - |
| `UD-Q2_K_XL` | **130,000** | `Q4 Full + Q8 SWA` | 2,864 / 3,072 | **1,007.4 tok/s** (+4.4%) | **68.79 tok/s** | **OK** | `0.02759` / `0.00726` (65K) |
| `UD-Q2_K_XL` | **259,000** | `Q4 Full + Q8 SWA` | 2,296 / 3,072 | **680.2 tok/s** (+6.1%) | **45.28 tok/s** | **OK** | - |
| `UD-Q2_K_XL` | **259,000** | `Q4 Full + Q8 SWA + Turbo v2` | 2,444 / 3,072 | **737.9 tok/s** | **65.98 tok/s** | **OK** | - |
| `UD-IQ3_XXS` | **65,000** | `Q8 Lossless` | 2,271 / 3,072 | **806.4 tok/s** | **44.01 tok/s** | **OK** | **`0.00000` / `0.00295`** (`20/20`) |
| `UD-IQ3_XXS` | **130,000** | `Q8 Lossless` | 1,944 / 3,072 | **651.2 tok/s** | **32.86 tok/s** | **OK** | - |
| `UD-IQ3_XXS` | **130,000** | `Q4 Full + Q8 SWA` | 2,269 / 3,072 | **697.9 tok/s** | **44.42 tok/s** | **OK** | `0.01697` / `0.00727` (65K) |
| `UD-IQ3_XXS` | **259,000** | `Q4 Full + Q8 SWA` | 1,899 / 3,072 | **510.7 tok/s** | **31.63 tok/s** | **OK** | - |
| `UD-IQ3_XXS` | **259,000** | `Q4 Full + Q8 SWA + Turbo v2` | 2,011 / 3,072 | **582.0 tok/s** | **52.12 tok/s** | **OK** | - |
| `UD-Q4_K_XL` | **65,000** | `Q8 Lossless` | 1,652 / 3,072 | **375.6 tok/s** | **19.87 tok/s** | **OK** | **`0.00000` / `0.00395`** (`20/20`) |
| `UD-Q4_K_XL` | **65,000** | `Q4 Full + Q8 SWA` | 1,754 / 3,072 | **394.5 tok/s** | **22.37 tok/s** | **OK** | `0.01956` (`20/20`) |
| `UD-Q4_K_XL` | **130,000** | `Q4 Full + Q8 SWA` | 1,652 / 3,072 | **353.5 tok/s** | **19.17 tok/s** | **OK** | - |
| `UD-Q4_K_XL` | **130,000** | `Q4 Full + Q8 SWA + Turbo v2` | 1,804 / 3,072 | **499.6 tok/s** | **46.77 tok/s** | **OK** | - |

### Cache de conversaciones aparcadas en RAM (`--conversation-cache-mib 4096`)

Alternando entre Chat A (~2K tokens) y Chat B (~2K tokens), sin perder paridad greedy:

| Turno | Sin cache (re-lee prompt completo) | Con cache en RAM |
|---|---|---|
| A2 (tras B1) | 1,971 tok leidos - 2.19 s | 9 tok nuevos (1,962 restaurados) - **0.45 s** |
| B2 (tras A2) | 2,032 tok leidos - 2.21 s | 9 tok nuevos - **0.45 s** |
| A3 (tras B2) | 2,003 tok leidos - 2.20 s | 9 tok nuevos - **0.45 s** |

## Rendimiento en GTX 1070 8 GB (Pascal `sm_61`)

Pruebas con `Inkling-2-Mini-UD-Q2_K_XL.gguf`, contexto **172,032**:

| Escenario | Velocidad medida | Notas |
|---|---|---|
| CLI decode (prompt 34, 128 tok) | **50.9 tok/s** | 42.7 tok/s lossless |
| CLI decode (prompt 2,000, 128 tok) | **40.4 tok/s** | 34.1 tok/s lossless |
| CLI prefill (2,000 tokens) | **124 tok/s** | Pascal `sm_61` |
| LITOR Server + lector de vision cargado | **35 - 44 tok/s** | ~800 MiB reservados por `litor-vision` |
| Restaurar chat aparcado en RAM | **0.14 - 0.56 s** | Sin releer historial previo |

### Paridad contra `llama.cpp` (5 prompts x 24 tokens = 120 tokens, GTX 1070)

| Configuracion | Tokens greedy identicos | KL medio top-k |
|---|---|---|
| Sin flags (`litor-engine` base) | **120 / 120** | `0.00058` |
| `--expert-min 0.075` | 116 / 120 | `0.00211` |
| `--attn-quant q4_k --expert-min 0.075` | **120 / 120** | `0.00416` |

## Calidad por GB (KLD vs referencia SQ-20)

Evaluacion con `--kld-eval` contra logits de referencia `SQ-20` sobre 2,728 posiciones (codigo: 830, ingles: 949, espanol: 949). Menor KLD significa mayor cercania al modelo lossless; `Top-1` indica coincidencia del token mas probable.

| Archivo | Tamano | KLD codigo / en / es | KLD medio | Top-1 codigo / en / es |
|---|---|---|---|---|
| **Unsloth `UD-IQ3_XXS`** (soportado por LITOR) | 11.66 GB | 0.0249 / 0.0256 / 0.0319 | **0.0275** | 95.9% / 94.2% / 91.8% |
| GSQ-RCO `IQ3_S` | 11.43 GB | 0.0233 / 0.0354 / 0.0578 | 0.0388 | 95.9% / 90.8% / 87.9% |
| **Unsloth `UD-Q2_K_XL`** (recomendado 12 GB) | 9.14 GB | 0.0417 / 0.0588 / 0.0752 | **0.0586** | 93.0% / 91.4% / 86.6% |
| GSQ-RCO `Q2_K_XL` | 9.79 GB | 0.0468 / 0.0676 / 0.1184 | 0.0776 | 94.3% / 89.8% / 85.6% |
| `SQ-20` (referencia) | 19.37 GB | 0 / 0 / 0 | 0 | 100% |

## Entorno de pruebas y notas

- **Hardware de referencia y RAM estimada por modelo:**
  - NVIDIA GeForce RTX 3060 12 GB (Ampere `sm_86`, PCIe 3.0 x16, memoria de sistema DDR4), Windows, CUDA 12.9, MSVC 2022.
  - NVIDIA GeForce GTX 1070 8 GB (Pascal `sm_61`, memoria de sistema DDR4), Windows, CUDA 12.9, MSVC 2022.
  - **RAM de sistema estimada por modelo**: 16 GB de RAM alcanzan para `Ternary-Bonsai-2.5-27B` (~9 - 11 GB), `Inkling-2-Mini-UD-Q2_K_XL` (~10 - 12 GB) y `UD-IQ3_XXS` (~13 - 15 GB); se recomiendan 32 GB de RAM para `UD-Q4_K_XL` hibrido en GPU de 12 GB (~19 - 22 GB de huella en memoria mas cache opcional de 4 GB para chats aparcados).
- **Actualizaciones:** las tablas para **LFM2 / LFM2-MoE** y variantes adicionales de **Ternary-Bonsai (`qwen35`)** se iran ampliando en proximos releases.
