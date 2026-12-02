# LITOR - Benchmarks y Comparativas

Datos de rendimiento y calidad medidos para `litor-engine` (motor CUDA/C++20 basado en [Strata](https://github.com/Niko1221/Strata)). Volver al [README principal](README.md).

- [Resumen por modelo (RTX 3060 12 GB)](#resumen-por-modelo-rtx-3060-12-gb)
- [Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)](#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb)
- [Modo Turbo (opt-in) vs 100% Lossless](#modo-turbo-opt-in-vs-100-lossless)
- [Proyeccion estimada por GPU (RTX 5060 Ti 16 GB y GTX 1070 8 GB)](#proyeccion-estimada-por-gpu-rtx-5060-ti-16-gb-y-gtx-1070-8-gb)
- [Escalado por contexto y cache de sesiones (RTX 3060 12 GB)](#escalado-por-contexto-y-cache-de-sesiones-rtx-3060-12-gb)
- [Rendimiento en GTX 1070 8 GB (Pascal sm_61)](#rendimiento-en-gtx-1070-8-gb-pascal-sm_61)
- [Calidad por GB (KLD vs referencia SQ-20)](#calidad-por-gb-kld-vs-referencia-sq-20)
- [Entorno de pruebas y notas](#entorno-de-pruebas-y-notas)

## Resumen por modelo (RTX 3060 12 GB)

| Modelo | Arquitectura | Archivo / cuantizacion | Tamano | Contexto max. | Decode (Lossless / Turbo) | Prefill (2K) | Notas |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario) | ~7.9 GB | 32K (12 GB) / 64K (16 GB+) | **72 - 135 tok/s** (`--spec 4` / `5`) | **1,400+ tok/s** | 100% lossless; kernels IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8 |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K (KV INT8) | **89 - 92 tok/s** / **109 - 115 tok/s** | **1,244 - 1,400+ tok/s** | 3,072/3,072 expertos en VRAM, MMQ INT8, Single Mega-Graph |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~10.8 - 11.7 GB | 256K (KV INT8) | **73 - 76 tok/s** / **94 - 98 tok/s** | **1,098 - 1,149 tok/s** | 2,815 - 2,927/3,072 expertos en VRAM en 12 GB, mejor calidad/GB en 12 GB |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` (hibrido 12 GB) | ~17.6 GB | 256K (KV elastico) | **35 - 51 tok/s** / **67 - 80 tok/s** | **358 - 404** / **535 tok/s** | 1,970 (Lossless) o 2,202 (Turbo) expertos en VRAM en 12 GB, sin degradacion de 32K a 262K |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0` / `Q4_K` / `Q5_K` | Variable | 128K | Pendiente | Pendiente | Runtime CUDA nativo; tabla detallada en proximo release |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1B params | - | Embeddings 1024-d | - | Texto, imagen y video via `/v1/embeddings` |

## Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)

Mediciones realizadas en la misma **RTX 3060 12 GB** (PCIe 3.0 x16, Ryzen 5 4500, 64 GB RAM).

> **Nota sobre cuantizaciones:** la comparativa contra Maya v1.1.75 usa exactamente el **mismo archivo `UD-Q4_K_XL.gguf`** (~17.6 GB, hibrido VRAM+RAM en 12 GB) en ambos motores, mostrando tanto LITOR **100% Lossless** (default) como **Modo Turbo** (checkbox opt-in con poda leve + atencion Q4). Ademas se incluye `UD-Q2_K_XL` (~9.1 GB, 100% residente en 12 GB VRAM) como referencia.

### Decode y prefill (CLI / benchmark sintetico)

| Motor | Archivo | Expertos en VRAM | Decode (prompt corto) | Decode (prompt 2K) | Decode (prompt 20K) | Prefill 2K | Prefill 20K | Contexto |
|---|---|---|---|---|---|---|---|---|
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Turbo) | 3,072 / 3,072 | **115.2 tok/s** | **109.3 tok/s** | **91.6 tok/s** | **1,259 tok/s** | **1,169 tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Lossless) | 3,072 / 3,072 | **91.6 tok/s** | **88.9 tok/s** | 77.2 tok/s | **1,244 tok/s** | **1,168 tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Turbo) | 2,927 / 3,072 | **97.9 tok/s** | **93.9 tok/s** | - | **1,149 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Lossless) | 2,815 / 3,072 | **74.8 tok/s** | **76.4 tok/s** | - | **1,098 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Turbo) | 2,202 / 3,072 | **67.5 - 74.3 tok/s** | **80.3 tok/s** | - | **535 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Lossless) | 1,970 / 3,072 | **35.0 - 39.7 tok/s** | **51.0 tok/s** | - | **404 tok/s** | - | **262,144** |
| Strata upstream 0.1.65 | `SQ-10.strata` | 3,072 / 3,072 | 33.3 tok/s | 31.5 tok/s | 27.4 tok/s | 532 tok/s | 305 tok/s | ~30K (auto) |
| Strata upstream 0.1.66 | `SQ-10.strata` (`--draft off`) | 2,710 / 3,072 | 9.3 tok/s | - | - | 216.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `SQ-10.strata` (con DSpark) | 2,710 / 3,072 | 34.4 tok/s | - | - | 214.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `UD-Q2_K_XL.gguf` (`--draft off`) | 1,246 / 3,072 | 12.5 tok/s | - | - | 29.9 tok/s | - | 32,768 |
| Strata upstream 0.1.71 | `SQv2-20` (hibrido RAM+VRAM) | 1,213 / 3,072 | 25.9 tok/s (20 - 22 srv) | - | 10.0 tok/s (a 16K) | 360 tok/s (4K) | 344 tok/s (16K) | 60K (3.8 tok/s dec) |

### Decode en tareas reales: mismo archivo `UD-Q4_K_XL` vs Maya v1.1.75 (greedy 900 tokens)

Comparativa directa con el mismo GGUF `Inkling-2-Mini-UD-Q4_K_XL.gguf` (~17.6 GB) en RTX 3060 12 GB (sin drafter en LITOR). Ultima columna: referencia de LITOR con `UD-Q2_K_XL` 100% residente en 12 GB VRAM.

| Escenario | **LITOR (`UD-Q4_K_XL`, Modo Turbo)** | **LITOR (`UD-Q4_K_XL`, Lossless)** | Maya v1.1.75 (`UD-Q4_K_XL`, sin drafter) | Maya v1.1.75 (`UD-Q4_K_XL`, con drafter) | Ref. LITOR (`UD-Q2_K_XL`, 100% VRAM) |
|---|---|---|---|---|---|
| Codigo nuevo (ctx 32K) | **67.5 tok/s** | 35.0 tok/s | 35.1 tok/s | 23.6 tok/s | 110.7 tok/s |
| Prosa (ctx 32K) | **74.3 tok/s** | 39.7 tok/s | 23.9 tok/s | 9.7 tok/s | 110.5 tok/s |
| Edicion de archivo (ctx 32K) | **68.4 tok/s** | 35.7 tok/s | 33.9 tok/s | 22.0 tok/s | 105.0 tok/s |
| Codigo nuevo (ctx 262K) | **67.3 tok/s** | 34.9 tok/s | 34.4 tok/s | 21.6 tok/s | 109.9 tok/s |
| Prosa (ctx 262K) | **74.2 tok/s** | 39.5 tok/s | 24.0 tok/s | 9.3 tok/s | 109.9 tok/s |
| Edicion (ctx 262K) | **67.9 tok/s** | 35.4 tok/s | 33.8 tok/s | 18.6 tok/s | 104.6 tok/s |
| **Promedio 6 escenarios (`UD-Q4_K_XL`)** | **69.9 tok/s** (**2.26x** Maya) | **36.7 tok/s** (**+19%** Maya) | 30.9 tok/s | 17.5 tok/s | 108.4 tok/s |

## Modo Turbo (opt-in) vs 100% Lossless

El modo por defecto de LITOR es **100% lossless** (sin poda de expertos y sin recuantizar pesos del GGUF). El checkbox **Modo Turbo** en LITOR Studio (o `--turbo` en `LITOR.bat` / `turbo: true` en `POST /api/runtime`) activa un preset calibrado para modelos Inkling MoE (`--attn-quant q4_k --expert-min 0.075`, `LITOR_INK_COLD_MIN=0.12` solo en capas externas sin tocar el nucleo `6..18`, y compactacion `Q8_0 -> NVFP4` en `blk.20..23`). En `qwen35` (Ternary-Bonsai) solo ajusta `--spec 5`, manteniendo 100% lossless.

Medicion real en RTX 3060 12 GB (verificacion de recall exacto `ALFA-7492-ZETA`, temperatura `63.4C`, calculo `17 * 23 = 391`, funcion Python `is_prime(n)` y deteccion de loops):

| Modelo (`Inkling-2-Mini`) | Modo | Expertos VRAM | Decode (codigo / 2K) | Prefill 2K | Calidad (recall 4/4, loops) |
|---|---|---|---|---|---|
| `UD-Q4_K_XL` (ctx 64K) | **Lossless** (default) | 1,970 / 3,072 | 33.9 / 48.9 tok/s | 357.6 tok/s | 4/4 exacto, 0% loops |
| `UD-Q4_K_XL` (ctx 64K) | **Modo Turbo** | 2,201 / 3,072 | **65.5 / 80.3 tok/s** (+93%) | **534.8 tok/s** (+50%) | 4/4 exacto, 0% loops |
| `UD-IQ3_XXS` (ctx 262K) | **Lossless** (default) | 2,815 / 3,072 | 74.8 / 76.4 tok/s | 1,097.7 tok/s | 4/4 exacto, 0% loops |
| `UD-IQ3_XXS` (ctx 262K) | **Modo Turbo** | 2,927 / 3,072 | **97.9 / 93.9 tok/s** (+31%) | **1,149.4 tok/s** | 4/4 exacto, 0% loops |
| `UD-Q2_K_XL` (ctx 262K) | **Lossless** (default) | 3,072 / 3,072 | 91.6 / 88.9 tok/s | 1,243.8 tok/s | 4/4 exacto, 0% loops |
| `UD-Q2_K_XL` (ctx 262K) | **Modo Turbo** | 3,072 / 3,072 | **115.3 / 109.3 tok/s** (+26%) | **1,258.7 tok/s** | 4/4 exacto, 0% loops |

## Proyeccion estimada por GPU (RTX 5060 Ti 16 GB y GTX 1070 8 GB)

> **Aclaracion metodologica:** los valores marcados como **(medido)** corresponden a corridas reales en hardware fisico; los marcados como **(estimado)** son proyecciones analiticas roofline calibradas sobre las mediciones reales de RTX 3060 12 GB (360 GB/s, PCIe 3.0 x16, `sm_86`) y GTX 1070 8 GB (256 GB/s, `sm_61`), considerando ancho de banda GDDR7 (448 GB/s en RTX 5060 Ti 16 GB, `sm_120`), cache L2 de 32 MB, capacidad de VRAM de 16 GB (+4 GB para expertos residentes) y aceleracion Tensor Core Blackwell en prefill.

| GPU | Modelo | Expertos / VRAM | Decode Lossless | Decode Modo Turbo | Prefill 2K | Tipo |
|---|---|---|---|---|---|---|
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Ternary-Bonsai-2.5-27B` (ctx 64K) | 100% VRAM (~5.6 GB libres) | ~165 - 185 tok/s (greedy) / ~95 - 130 chat | ~170 - 190 tok/s (`--spec 5`) | ~2,500 - 3,200 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | ~125 - 140 tok/s | ~150 - 165 tok/s | ~2,200 - 2,600 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 3,072 / 3,072 (100% VRAM) | ~100 - 115 tok/s | ~125 - 140 tok/s | ~1,900 - 2,300 tok/s | Estimado |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | ~2,850 - 2,950 / 3,072 (~94% VRAM) | ~75 - 95 tok/s | ~105 - 125 tok/s | ~1,100 - 1,450 tok/s | Estimado |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | 1,970 / 2,202 de 3,072 | **35 - 51 tok/s** | **67 - 80 tok/s** | **404 / 535 tok/s** | **Medido** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 2,815 / 2,927 de 3,072 | **73 - 76 tok/s** | **94 - 98 tok/s** | **1,098 / 1,149 tok/s** | **Medido** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | **89 - 92 tok/s** | **109 - 115 tok/s** | **1,244 / 1,259 tok/s** | **Medido** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (172K) | Parcial + KV elastico | **42.7 tok/s** | **50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | **Medido** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (64K) | ~1,650 / 3,072 (~54% VRAM) | ~20 - 28 tok/s | ~36 - 46 tok/s | ~85 - 110 tok/s | Estimado |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (32K) | ~1,050 / 3,072 (~34% VRAM) | ~10 - 15 tok/s | ~20 - 28 tok/s | ~45 - 65 tok/s | Estimado |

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

### Cache de conversaciones aparcadas en RAM (`--conversation-cache-mib 4096`)

Alternando entre Chat A (~2K tokens) y Chat B (~2K tokens), sin perder paridad greedy:

| Turno | Sin cache (re-lee prompt completo) | Con cache en RAM |
|---|---|---|
| A2 (tras B1) | 1,971 tok leidos - 2.19 s | 9 tok nuevos (1,962 restaurados) - **0.45 s** |
| B2 (tras A2) | 2,032 tok leidos - 2.21 s | 9 tok nuevos - **0.45 s** |
| A3 (tras B2) | 2,003 tok leidos - 2.20 s | 9 tok nuevos - **0.45 s** |

## Rendimiento en GTX 1070 8 GB (Pascal sm_61)

Pruebas con `Inkling-2-Mini-UD-Q2_K_XL.gguf`, contexto **172,032** (`--attn-quant q4_k --expert-min 0.075`):

| Escenario | Velocidad medida | Notas |
|---|---|---|
| CLI decode (prompt 34, 128 tok) | **50.9 tok/s** | 42.7 tok/s sin flags de LITOR |
| CLI decode (prompt 2,000, 128 tok) | **40.4 tok/s** | 34.1 tok/s sin flags de LITOR |
| CLI prefill (2,000 tokens) | **124 tok/s** | Pascal `sm_61` |
| LITOR Server + lector de vision cargado | **35 - 44 tok/s** | ~800 MiB reservados por `litor-vision` |
| Restaurar chat aparcado en RAM | **0.14 - 0.56 s** | Sin releer historial previo |

### Paridad contra `llama.cpp` (5 prompts x 24 tokens = 120 tokens, GTX 1070)

| Configuracion | Tokens greedy identicos | KL medio top-k |
|---|---|---|
| Sin flags (`litor-engine` base) | **120 / 120** | `0.00058` |
| `--expert-min 0.075` | 116 / 120 | `0.00211` |
| `--attn-quant q4_k --expert-min 0.075` (perfil LITOR) | **120 / 120** | `0.00416` |

## Calidad por GB (KLD vs referencia SQ-20)

Evaluacion con `--kld-eval` contra logits de referencia `SQ-20` sobre 2,728 posiciones (codigo: 830, ingles: 949, espanol: 949). Menor KLD significa mayor cercania al modelo lossless; `Top-1` indica coincidencia del token mas probable.

| Archivo | Tamano | KLD codigo / en / es | KLD medio | Top-1 codigo / en / es |
|---|---|---|---|---|
| **Unsloth `UD-IQ3_XXS`** (soportado por LITOR) | 11.66 GB | 0.0249 / 0.0256 / 0.0319 | **0.0275** | 95.9% / 94.2% / 91.8% |
| GSQ-RCO `IQ3_S` | 11.43 GB | 0.0233 / 0.0354 / 0.0578 | 0.0388 | 95.9% / 90.8% / 87.9% |
| **Unsloth `UD-Q2_K_XL`** (default LITOR) | 9.14 GB | 0.0417 / 0.0588 / 0.0752 | **0.0586** | 93.0% / 91.4% / 86.6% |
| GSQ-RCO `Q2_K_XL` | 9.79 GB | 0.0468 / 0.0676 / 0.1184 | 0.0776 | 94.3% / 89.8% / 85.6% |
| `SQ-20` (referencia) | 19.37 GB | 0 / 0 / 0 | 0 | 100% |

## Entorno de pruebas y notas

- **Hardware de referencia:**
  - NVIDIA GeForce RTX 3060 12 GB (Ampere `sm_86`, PCIe 3.0 x16), Ryzen 5 4500, 64 GB RAM, Windows, CUDA 12.9, MSVC 2022.
  - NVIDIA GeForce GTX 1070 8 GB (Pascal `sm_61`), Windows, CUDA 12.9, MSVC 2022.
- **Actualizaciones:** las tablas para **LFM2 / LFM2-MoE**, variantes adicionales de **Ternary-Bonsai (`qwen35`)** y los nuevos binarios de release se iran ampliando conforme se publiquen los releases en GitHub.
