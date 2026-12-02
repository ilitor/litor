# LITOR

Motor de inferencia CUDA local 100% lossless basado en [Strata](https://github.com/Niko1221/Strata) y estudio web (**LITOR Studio**) para ejecutar modelos GGUF en GPUs NVIDIA de consumo.

> **Base del motor:** `litor-engine` es un motor CUDA/C++20 derivado de **Strata** (MIT), extendido con kernels nativos lossless, soporte directo de GGUF en VRAM, KV elastico hasta 256K, decodificacion especulativa MTP y backends dedicados para **Ternary-Bonsai-2.5-27B** (`qwen35`), **Inkling-2-Mini** (`inkling2_loop`), **LFM2 / LFM2-MoE** (`lfm2`, `lfm2moe`) y **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`).

- [Modelos soportados y comparativa](#modelos-soportados-y-comparativa)
- [Velocidad y benchmarks](#velocidad-y-benchmarks) ([ver tabla completa en BENCHMARKS.md](BENCHMARKS.md))
- [Caracteristicas](#caracteristicas)
- [Inicio rapido (Windows)](#inicio-rapido-windows)
- [Compilacion manual del motor CUDA](#compilacion-manual-del-motor-cuda)
- [API y endpoints](#api-y-endpoints)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Base tecnologica y licencia](#base-tecnologica-y-licencia)

## Modelos soportados y comparativa

| Modelo | Arquitectura | Cuantizacion / formato | Tamano aprox. | Contexto max. | Decode (RTX 3060 12 GB) | Prefill (RTX 3060 12 GB) | Notas clave |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario), `Q4_0` | ~7.9 GB | 32K (12 GB) / 64K (16 GB+) | **130+ tok/s** greedy / **70 - 99 tok/s** chat (`--spec 4`) | **1,400+ tok/s** | Kernels IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8 |
| **Inkling-2-Mini** (recomendado 12 GB) | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | **89 - 92** (lossless) / **109 - 115 tok/s** (Turbo) | **1,244 - 1,400+ tok/s** | Todos los expertos en VRAM, MMQ INT8, KV elastico, Single Mega-Graph, vision (`mmproj-F16`) |
| **Inkling-2-Mini** (equilibrado) | `inkling2_loop` | `UD-IQ3_XXS` | ~10.8 - 11.7 GB | 256K | **73 - 76** (lossless) / **94 - 98 tok/s** (Turbo) | **1,098 - 1,149 tok/s** | Mejor calidad/GB en 12 GB (KLD 0.0275 vs SQ-20) |
| **Inkling-2-Mini** (alta precision) | `inkling2_loop` | `UD-Q4_K_XL` / `UD-Q4_K_M` | ~17.6 GB | 256K | **35 - 51** (lossless) / **67 - 80 tok/s** (Turbo) | **404 / 535 tok/s** | Hibrido en 12 GB (`1,970 - 2,202` expertos VRAM); supera a Maya **+19%** lossless y **2.26x** en Turbo |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Segun variante | 128K | En medicion | En medicion | Runtime nativo CUDA con ShortConv, GQA y ruteo MoE |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1B params | - | Embeddings 1024-d | - | Texto, imagen y video via `/v1/embeddings` y pestana dedicada |

## Velocidad y benchmarks

Resumen de mediciones en **RTX 3060 12 GB** y **GTX 1070 8 GB**. Los datos detallados por contexto, comparativas contra otros motores y metricas de calidad (KLD) estan en **[BENCHMARKS.md](BENCHMARKS.md)**:

| Configuracion / comparativa | Modelo / archivo | Decode | Prefill | Contexto | Detalle |
|---|---|---|---|---|---|
| **LITOR (`qwen35`)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--spec 4`) | **130+ tok/s** greedy / **70 - 99** chat | **1,400+ tok/s** | 32K (12 GB) / 64K (16 GB+) | [Resumen por modelo](BENCHMARKS.md#resumen-por-modelo-rtx-3060-12-gb) |
| **LITOR (`inkling2_loop`)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q2_K_XL` | **105 - 115 tok/s** | **1,020 - 1,169 tok/s** | 256K (KV INT8) | [Escalado por contexto](BENCHMARKS.md#escalado-por-contexto-y-cache-de-sesiones-rtx-3060-12-gb) |
| **LITOR (`inkling2_loop`)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (Lossless / Turbo) | **36.7** / **69.9 tok/s** (prom. 6 tareas) | **404 / 535 tok/s** | 32K - 262K | [Q4 vs Q4 contra Maya](BENCHMARKS.md#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb) |
| **LITOR (`inkling2_loop`)** - GTX 1070 8 GB | `Inkling-2-Mini-UD-Q2_K_XL` | **40 - 51 tok/s** (CLI) / **35 - 44** (server) | **124 tok/s** | 172K | [Resultados GTX 1070](BENCHMARKS.md#rendimiento-en-gtx-1070-8-gb-pascal-sm_61) |
| Strata upstream 0.1.65 - RTX 3060 12 GB | `Inkling-2-Mini-SQ-10.strata` | 27 - 33 tok/s | 305 - 532 tok/s | ~30K (auto) | [LITOR vs otros motores](BENCHMARKS.md#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb) |
| Strata upstream 0.1.71 - RTX 3060 12 GB | `Inkling-2-Mini-SQv2-20` (hibrido) | 20 - 26 tok/s | 297 - 360 tok/s | 60K | [LITOR vs otros motores](BENCHMARKS.md#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb) |
| Maya v1.1.75 - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (offload) | 24 - 35 tok/s (prom. 30.9) | - | 32K - 262K | [Q4 vs Q4 contra Maya](BENCHMARKS.md#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb) |

- [Ver todas las tablas de velocidad y calidad en BENCHMARKS.md](BENCHMARKS.md)
- [Comparativa de calidad por GB (KLD vs SQ-20)](BENCHMARKS.md#calidad-por-gb-kld-vs-referencia-sq-20)

## Caracteristicas

- **Motor CUDA nativo (`litor-engine`, basado en Strata) - 100% lossless**:
  - **Qwen3.5 / Ternary-Bonsai-2.5-27B (`qwen35`)**: kernels IMMA INT8 fusionados (`T128B2`), FlashAttention prefill XOR-swizzled, GDN Tensor Core scan coalescido, KV Q8 y decodificacion especulativa MTP (`--spec 4`).
  - **Inkling-2-Mini (`inkling2_loop`)**: expertos in-place `NVFP4`, `MXFP4`, `Q8_0`, `Q4_K`, `Q5_K`, `IQ4_NL`, `IQ3_XXS`, `IQ2_*`, `IQ1_S`, `Q2_0` con `MMQ` INT8 Tensor Core, `Q8_0` empaquetado sin perdida, KV elastico hasta **256K**, Single Mega-Graph y cache de conversaciones en RAM.
  - **LFM2 / LFM2-MoE (`lfm2`, `lfm2moe`)**: soporte nativo CUDA para capas ShortConv, GQA y MoE.
  - **Mistral-Multimodal-Embed-1B (`mistral_contrastive`)**: embeddings multimodales de texto, imagen y video de 1024 dimensiones via `/v1/embeddings`.
- **Lanzador clone-and-run (`LITOR.bat`)**:
  - Detecta Python 3 (crea `.venv` e instala `requirements.txt` automaticamente si faltan dependencias), detecta GPU NVIDIA y modelos GGUF locales o descarga directamente desde Hugging Face con reanudacion.
  - Si falta `litor-engine.exe`, ofrece compilarlo automaticamente con CMake + Ninja + CUDA.
- **LITOR Studio (Web UI + API OpenAI y Anthropic)**:
  - **Model Hub** integrado con busqueda en Hugging Face, filtros por arquitectura, ficha tecnica y descargas reanudables.
  - **Busqueda web autonoma** (`web_search` / `web_fetch`): el modelo decide cuando consultar internet o leer URLs y cita fuentes inline.
  - **Panel de telemetria en vivo**: VRAM, RAM, temperatura, tok/s, uso exacto de contexto, cambio en caliente de modelo, perfil (`basico`, `mediano`, `alto`), contexto y checkbox **Modo Turbo** opt-in (`POST /api/runtime`).

## Inicio rapido (Windows)

```bat
git clone https://github.com/ilitor/litor.git
cd litor
LITOR.bat
```

Opciones de linea de comandos:
- `LITOR.bat ruta\al\modelo.gguf` - iniciar directamente con un archivo `.gguf`.
- `LITOR.bat --rapido` - omitir menu y arrancar con la ultima configuracion guardada.
- `LITOR.bat --red` - escuchar en `0.0.0.0` para acceso desde red local.
- `LITOR.bat --turbo` / `--lossless` - activar Modo Turbo (poda leve + atencion Q4) o forzar modo 100% lossless.

## Compilacion manual del motor CUDA

Requisitos: Visual Studio 2022 (MSVC x64), CMake 3.24+, Ninja, CUDA Toolkit 12.x+.

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

Ajusta `-DCMAKE_CUDA_ARCHITECTURES` segun tu GPU (por ejemplo `61` para Pascal GTX 10xx, `75` para Turing, `86` para Ampere RTX 30xx, `89` para Ada RTX 40xx, `120` para Blackwell RTX 50xx).

## API y endpoints

El servidor expone APIs compatibles para clientes externos y para LITOR Studio en `http://127.0.0.1:8095`:

- `POST /v1/chat/completions` - API compatible con OpenAI (streaming, tool calling, vision).
- `POST /v1/messages` - API compatible con Anthropic.
- `POST /v1/embeddings` - embeddings multimodales (`mistral_contrastive`).
- `GET /v1/models` y `GET /v1/telemetry` - modelos activos y telemetria en vivo.
- `GET / POST /api/runtime` - cambio en caliente de modelo, perfil de recursos y contexto.
- `GET /api/hf/search`, `GET /api/hf/downloads` - Model Hub de Hugging Face.

## Estructura del proyecto

| Ruta | Descripcion |
|---|---|
| `LITOR.bat` | Lanzador global con instalacion automatica de dependencias y TUI interactiva |
| `app/litor.py` | TUI, deteccion de GPU y modelos, compilacion asistida y configuracion |
| `engine/` | Motor CUDA/C++20 basado en Strata (`litor-engine`, `litor-vision`) |
| `server/` | Servidor HTTP (OpenAI, Anthropic, Model Hub, busqueda web autonoma, embeddings, panel) |
| `web/` | Interfaz web LITOR Studio |
| `litor_ctl/` | Gestion de perfiles, ajuste a VRAM, tuning y utilidades de runtime |
| `litor_cli/` | CLI y monitor de estado |
| `BENCHMARKS.md` | Tablas detalladas de velocidad, comparativas de motores y calidad (KLD) |

## Base tecnologica y licencia

- Motor CUDA/C++20 basado en **[Strata](https://github.com/Niko1221/Strata)** (licencia MIT).
- LITOR se distribuye bajo licencia MIT - ver [LICENSE](LICENSE).
