# LITOR - Benchmarks y Comparativas

Datos de rendimiento y calidad medidos para `litor-engine` (motor CUDA/C++20 basado en [Strata](https://github.com/Niko1221/Strata)). Volver al [README principal](README.md).

- [Resumen por modelo (RTX 3060 12 GB)](#resumen-por-modelo-rtx-3060-12-gb)
- [Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)](#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb)
- [Escalado por contexto y cache de sesiones (RTX 3060 12 GB)](#escalado-por-contexto-y-cache-de-sesiones-rtx-3060-12-gb)
- [Rendimiento en GTX 1070 8 GB (Pascal sm_61)](#rendimiento-en-gtx-1070-8-gb-pascal-sm_61)
- [Calidad por GB (KLD vs referencia SQ-20)](#calidad-por-gb-kld-vs-referencia-sq-20)
- [Entorno de pruebas y notas](#entorno-de-pruebas-y-notas)

## Resumen por modelo (RTX 3060 12 GB)

| Modelo | Arquitectura | Archivo / cuantizacion | Tamano | Contexto max. | Decode | Prefill | Notas |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario) | ~7.9 GB | 32K (12 GB) / 64K (16 GB+) | **130+ tok/s** greedy / **70 - 99 tok/s** chat (`--spec 4`) | **1,400+ tok/s** | Kernels IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8 |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K (KV INT8) | **105 - 115 tok/s** | **1,020 - 1,400+ tok/s** | 3,072/3,072 expertos en VRAM, MMQ INT8, Single Mega-Graph |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~10.8 - 11.7 GB | 256K (KV INT8) | **~75 tok/s** | - | 3,072/3,072 expertos en VRAM en 12 GB, mejor calidad/GB en 12 GB |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` (hibrido 12 GB) | ~17.6 GB | 256K (KV elastico) | **35 - 40 tok/s** (900 tok) / **51 tok/s** (2K+128) | **401 - 404 tok/s** (2K) | 1,970/3,072 expertos en VRAM en 12 GB, sin degradacion de 32K a 262K |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0` / `Q4_K` / `Q5_K` | Variable | 128K | Pendiente | Pendiente | Runtime CUDA nativo; tabla detallada en proximo release |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1B params | - | Embeddings 1024-d | - | Texto, imagen y video via `/v1/embeddings` |

## Comparativa de motores en Inkling-2-Mini (RTX 3060 12 GB)

Mediciones realizadas en la misma **RTX 3060 12 GB** (PCIe 3.0 x16, Ryzen 5 4500, 64 GB RAM).

> **Nota sobre cuantizaciones:** la comparativa contra Maya v1.1.75 usa exactamente el **mismo archivo `UD-Q4_K_XL.gguf`** (~17.6 GB, hibrido VRAM+RAM en 12 GB) en ambos motores. Ademas se incluye `UD-Q2_K_XL` (~9.1 GB, 100% residente en 12 GB VRAM) como referencia de maxima velocidad en una sola GPU de 12 GB.

### Decode y prefill (CLI / benchmark sintetico)

| Motor | Archivo | Expertos en VRAM | Decode (prompt 34) | Decode (prompt 2K) | Decode (prompt 20K) | Prefill 2K | Prefill 20K | Contexto |
|---|---|---|---|---|---|---|---|---|
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (config) | 3,072 / 3,072 | **108.0 - 112.0 tok/s** | **104.1 tok/s** | **91.6 tok/s** | **1,021 tok/s** | **1,169 tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (default) | 3,072 / 3,072 | 88.2 tok/s | 84.0 tok/s | 77.2 tok/s | 1,012 tok/s | 1,168 tok/s | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` | 3,072 / 3,072 | **~75 tok/s** | - | - | - | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (hibrido) | 1,970 / 3,072 | **35.0 - 39.7 tok/s** (900 tok) | **51.0 tok/s** (128 tok) | - | **404 tok/s** | - | **262,144** |
| Strata upstream 0.1.65 | `SQ-10.strata` | 3,072 / 3,072 | 33.3 tok/s | 31.5 tok/s | 27.4 tok/s | 532 tok/s | 305 tok/s | ~30K (auto) |
| Strata upstream 0.1.66 | `SQ-10.strata` (`--draft off`) | 2,710 / 3,072 | 9.3 tok/s | - | - | 216.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `SQ-10.strata` (con DSpark) | 2,710 / 3,072 | 34.4 tok/s | - | - | 214.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `UD-Q2_K_XL.gguf` (`--draft off`) | 1,246 / 3,072 | 12.5 tok/s | - | - | 29.9 tok/s | - | 32,768 |
| Strata upstream 0.1.71 | `SQv2-20` (hibrido RAM+VRAM) | 1,213 / 3,072 | 25.9 tok/s (20 - 22 srv) | - | 10.0 tok/s (a 16K) | 360 tok/s (4K) | 344 tok/s (16K) | 60K (3.8 tok/s dec) |

### Decode en tareas reales: mismo archivo `UD-Q4_K_XL` vs Maya v1.1.75 (greedy 900 tokens)

Comparativa directa con el mismo GGUF `Inkling-2-Mini-UD-Q4_K_XL.gguf` (~17.6 GB) en RTX 3060 12 GB (sin drafter en LITOR; cache dinamico de 1,970/3,072 expertos en VRAM con KV elastico). Ultima columna: referencia de LITOR con `UD-Q2_K_XL` 100% residente en 12 GB VRAM.

| Escenario | **LITOR (`UD-Q4_K_XL`, sin drafter)** | Maya v1.1.75 (`UD-Q4_K_XL`, sin drafter) | Maya v1.1.75 (`UD-Q4_K_XL`, con drafter) | Ref. LITOR (`UD-Q2_K_XL`, 100% VRAM) |
|---|---|---|---|---|
| Codigo nuevo (ctx 32K) | **35.0 tok/s** | 35.1 tok/s | 23.6 tok/s | 110.7 tok/s |
| Prosa (ctx 32K) | **39.7 tok/s** | 23.9 tok/s | 9.7 tok/s | 110.5 tok/s |
| Edicion de archivo (ctx 32K) | **35.7 tok/s** | 33.9 tok/s | 22.0 tok/s | 105.0 tok/s |
| Codigo nuevo (ctx 262K) | **34.9 tok/s** | 34.4 tok/s | 21.6 tok/s | 109.9 tok/s |
| Prosa (ctx 262K) | **39.5 tok/s** | 24.0 tok/s | 9.3 tok/s | 109.9 tok/s |
| Edicion (ctx 262K) | **35.4 tok/s** | 33.8 tok/s | 18.6 tok/s | 104.6 tok/s |
| **Promedio 6 escenarios (`UD-Q4_K_XL`)** | **36.7 tok/s** | 30.9 tok/s | 17.5 tok/s | 108.4 tok/s |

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
