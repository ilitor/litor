[English](../../README.md) | **Español** | [Português](../pt/README.md)

# LITOR

Motor de inferencia CUDA local 100% lossless basado en [Strata](https://github.com/Niko1221/Strata) y estudio web (**LITOR Studio**) para ejecutar modelos GGUF en GPUs NVIDIA de consumo.

> **Base del motor:** `litor-engine` es un motor CUDA/C++20 derivado de **Strata** (MIT), extendido con kernels nativos lossless, soporte directo de GGUF en VRAM, KV elastico hasta 256K, servicio concurrente multi-slot, decodificacion especulativa MTP, Modo Turbo v2 opt-in y backends dedicados para **Ternary-Bonsai-2.5-27B** (`qwen35`), **Inkling-2-Mini** (`inkling2_loop`), **LFM2 / LFM2-MoE** (`lfm2`, `lfm2moe`) y **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`).

- [Modelos soportados y comparativa](#modelos-soportados-y-comparativa)
- [Velocidad y benchmarks](#velocidad-y-benchmarks) ([ver tabla completa en BENCHMARKS.md](BENCHMARKS.md))
- [Caracteristicas](#caracteristicas)
- [Inicio rapido (Windows)](#inicio-rapido-windows)
- [Compilacion manual del motor CUDA](#compilacion-manual-del-motor-cuda)
- [API y endpoints](#api-y-endpoints)
- [Estructura del proyecto e idiomas](#estructura-del-proyecto-e-idiomas)
- [Base tecnologica y licencia](#base-tecnologica-y-licencia)

## Modelos soportados y comparativa

| Modelo | Arquitectura | Cuantizacion / formato | Tamano aprox. | Contexto max. | Decode (RTX 3060 12 GB) | Prefill 2K (RTX 3060 12 GB) | Notas clave |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario), `Q4_0` | ~7.9 GB | 32K (12 GB) / 64K-131K (16 GB+) | **72 - 135 tok/s** solo / **95.5 agg** (`2x16K`) | **1,400+ tok/s** | Kernels IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8, **paralelo 1-8 slots** (bit-exact) |
| **Inkling-2-Mini** (recomendado 12 GB) | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | **91.1** (lossless) / **114.8 - 115.5 tok/s** (Turbo v2) | **1,388 / 1,475 tok/s** | Todos los expertos en VRAM (`3,072/3,072`), MMQ INT8, KV elastico, Single Mega-Graph, vision (`mmproj-F16`) |
| **Inkling-2-Mini** (equilibrado) | `inkling2_loop` | `UD-IQ3_XXS` | ~10.9 - 11.7 GB | 256K | **74.6** (lossless) / **98.5 tok/s** (Turbo v2) | **917 / 1,054 tok/s** | Mejor calidad/GB en 12 GB (KLD 0.0275 vs SQ-20) |
| **Inkling-2-Mini** (alta precision) | `inkling2_loop` | `UD-Q4_K_XL` / `UD-Q4_K_M` | ~17.6 GB | 256K | **37.1** (lossless) / **79.7 tok/s** (Turbo v2) | **403 / 584 tok/s** | Hibrido en 12 GB (`1,970 - 2,202` expertos VRAM); supera a Maya **+19%** lossless y **2.58x** en Turbo v2 |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Segun variante | 128K | En medicion | En medicion | Runtime nativo CUDA con ShortConv, GQA y ruteo MoE |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1B params | - | Embeddings 1024-d | - | Texto, imagen y video via `/v1/embeddings` y pestana dedicada |

## Velocidad y benchmarks

Resumen de mediciones en **RTX 3060 12 GB** y **GTX 1070 8 GB**. Los datos detallados por contexto, KLD/Top-1 de Turbo v2, paralelo en Bonsai, proyecciones (RTX 5060 Ti 16 GB y GTX 1070 8 GB) y comparativas contra otros motores estan en **[BENCHMARKS.md](BENCHMARKS.md)**:

| Configuracion / comparativa | Modelo / archivo | Decode | Prefill 2K | Contexto | Detalle |
|---|---|---|---|---|---|
| **LITOR (`qwen35` solo)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--spec 4`) | **130+ tok/s** greedy / **72 - 99** chat | **1,400+ tok/s** | 32K (12 GB) / 64K (16 GB+) | [Resumen por modelo](BENCHMARKS.md#resumen-por-modelo-rtx-3060-12-gb) |
| **LITOR (`qwen35` paralelo)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--batch 2` / `4`) | **95.5 agg** (`2x16K`) / **92.0 agg** (`4x8K`) | **1,400+ tok/s** | 16K/slot (`2x`) / 8K/slot (`4x`) | [Bonsai en paralelo](BENCHMARKS.md#servicio-en-paralelo-en-ternary-bonsai-qwen35) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (Lossless / Turbo v2) | **37.1** / **79.7 tok/s** (**2.15x**) | **403 / 584 tok/s** | 32K - 262K | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-IQ3_XXS` (Lossless / Turbo v2) | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | 256K (KV INT8) | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q2_K_XL` (Lossless / Turbo v2) | **91.1** / **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | 256K (KV INT8) | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop`)** - GTX 1070 8 GB | `Inkling-2-Mini-UD-Q2_K_XL` | **42.7 - 50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | 172K | [Resultados GTX 1070](BENCHMARKS.md#rendimiento-en-gtx-1070-8-gb-pascal-sm_61) |
| Maya v1.1.75 - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (offload) | 24 - 35 tok/s (prom. 30.9) | - | 32K - 262K | [Q4 vs Q4 contra Maya](BENCHMARKS.md#comparativa-de-motores-en-inkling-2-mini-rtx-3060-12-gb) |

## Caracteristicas

- **Motor CUDA nativo (`litor-engine`, basado en Strata) - 100% lossless por defecto**:
  - **Qwen3.5 / Ternary-Bonsai-2.5-27B (`qwen35`)**: kernels IMMA INT8 fusionados (`T128B2`), FlashAttention prefill XOR-swizzled, GDN Tensor Core scan coalescido, KV Q8, decodificacion especulativa MTP (`--spec 4`) y **servicio paralelo multi-slot (`--batch 1..8`)** con pools KV/SSM/conv aislados por slot, CUDA Graphs por slot y limites de contexto seguros segun VRAM.
  - **Inkling-2-Mini (`inkling2_loop`)**: expertos in-place `NVFP4`, `MXFP4`, `Q8_0`, `Q4_K`, `Q5_K`, `IQ4_NL`, `IQ3_XXS`, `IQ2_*`, `IQ1_S`, `Q2_0` con `MMQ` INT8 Tensor Core, `Q8_0` empaquetado sin perdida, KV elastico hasta **256K**, Single Mega-Graph, cache de conversaciones en RAM y **Modo Turbo v2** opt-in (poda por capas, renormalizacion exacta L2-RMS, prefill zero-skip, throttling cold en capas externas y compactacion `Q8_0 -> NVFP4`).
  - **LFM2 / LFM2-MoE (`lfm2`, `lfm2moe`)**: soporte nativo CUDA para capas ShortConv, GQA y MoE.
  - **Mistral-Multimodal-Embed-1B (`mistral_contrastive`)**: embeddings multimodales de texto, imagen y video de 1024 dimensiones via `/v1/embeddings`.
- **Lanzador clone-and-run (`LITOR.bat`)**:
  - Detecta Python 3 (crea `.venv` e instala `requirements.txt` automaticamente si faltan dependencias), detecta GPU NVIDIA y modelos GGUF locales o descarga directamente desde Hugging Face con reanudacion.
  - Si falta `litor-engine.exe`, ofrece compilarlo automaticamente con CMake + Ninja + CUDA.
- **LITOR Studio (Web UI + API OpenAI y Anthropic)**:
  - **Interfaz en 3 idiomas en vivo (`EN` / `ES` / `PT`)**: cambio instantaneo via `web/i18n.js` + `web/locales/{en,es,pt}.json` con autodeteccion del navegador y sin recargar la pagina.
  - **3 modos de vista del chat**: **Centrado** (`760px`), **Comodo** (`1020px`) y **Amplio** (`1680px` / pantalla completa) desde la barra de sesion, guardado en `localStorage`.
  - **Model Hub** integrado con busqueda en Hugging Face, filtros por arquitectura, ficha tecnica y descargas reanudables.
  - **Busqueda web autonoma** (`web_search` / `web_fetch`): el modelo decide cuando consultar internet o leer URLs y cita fuentes inline.
  - **Deteccion automatica y carpetas personalizadas**: escanea automaticamente `models/`, `~/Models`, **Unsloth**, **LM Studio**, **Ollama** (manifests y blobs), **Hugging Face Hub**, **llama.cpp**, **Jan** y **GPT4All**, ademas de carpetas personalizadas desde el Panel (`POST /api/model-dirs`), CLI (`--models-dir`) o `LITOR_MODEL_DIRS`.
  - **Panel de telemetria en vivo**: VRAM, RAM, temperatura, tok/s, uso exacto de contexto, cambio en caliente de modelo, perfil (`basico`, `mediano`, `alto`), slots paralelos (`1 / 2 / 4 / 8`), **selector de Cache KV (`Q8 Lossless` / `Q4 256K Largo`)**, checkbox **Modo Turbo** opt-in (`POST /api/runtime`) y **comprobador de actualizaciones por GitHub Releases** (opt-in, verificado con SHA-256, conserva `models/` y `data/`).

## Inicio rapido (Windows)

### Release portable 1-click (Recomendado)

1. Descarga el ultimo `LITOR-v*-win64-cuda12.zip` desde **[GitHub Releases](https://github.com/ilitor/litor/releases)** (incluye Python portable, motor CUDA 12 multi-arquitectura para GTX 10xx / RTX 20xx / 30xx / 40xx / 50xx y LITOR Studio).
2. Descomprime donde quieras y haz doble clic en **`LITOR.bat`**.

### Desde el codigo fuente

```bat
git clone https://github.com/ilitor/litor.git
cd litor
LITOR.bat
```

Opciones de linea de comandos:
- `LITOR.bat ruta\al\modelo.gguf` - iniciar directamente con un archivo `.gguf`.
- `LITOR.bat --models-dir D:\MisModelos` - agregar una carpeta personalizada de GGUF (queda guardada).
- `LITOR.bat --rapido` - omitir menu y arrancar con la ultima configuracion guardada.
- `LITOR.bat --red` - escuchar en `0.0.0.0` para acceso desde red local.
- `LITOR.bat --turbo` / `--lossless` - activar Modo Turbo v2 opt-in o forzar modo 100% lossless.
- `LITOR.bat --kv-q4` / `--kv-q8` - elegir `Q4 256K Largo` (Full-Attention Q4 + SWA Q8, ahorra ~2 GB VRAM a 256K) o cache KV `Q8 Lossless` por defecto en Inkling.
- `LITOR.bat --no-update-check` - desactivar la comprobacion de releases al iniciar (o ajustarlo desde **Panel -> Actualizaciones de LITOR**).

## Compilacion manual del motor CUDA

Requisitos: Visual Studio 2022 (MSVC x64), CMake 3.24+, Ninja, CUDA Toolkit 12.x+.

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

Ajusta `-DCMAKE_CUDA_ARCHITECTURES` segun tu GPU (`61` Pascal GTX 10xx, `75` Turing, `86` Ampere RTX 30xx, `89` Ada RTX 40xx, `120` Blackwell RTX 50xx).

## API y endpoints

El servidor expone APIs compatibles para clientes externos y para LITOR Studio en `http://127.0.0.1:8095`:

- `POST /v1/chat/completions` - API compatible con OpenAI (streaming, tool calling, vision, slots paralelos).
- `POST /v1/messages` - API compatible con Anthropic.
- `POST /v1/embeddings` - embeddings multimodales (`mistral_contrastive`).
- `GET /v1/models` y `GET /v1/telemetry` - modelos activos y telemetria en vivo.
- `GET / POST /api/runtime` - cambio en caliente de modelo, perfil, contexto, slots paralelos y Modo Turbo.
- `GET / POST /api/model-dirs` - ver carpetas autodetectadas y agregar/quitar/reescanear rutas personalizadas.
- `GET / POST /api/update` - consultar GitHub Releases, omitir versiones, configurar auto-chequeo, descargar/verificar SHA-256 y aplicar actualizaciones.
- `GET /api/hf/search`, `GET /api/hf/downloads` - Model Hub de Hugging Face.

## Estructura del proyecto e idiomas

| Ruta | Descripcion |
|---|---|
| `LITOR.bat` | Lanzador global con instalacion automatica de dependencias y TUI interactiva |
| `app/litor.py` | TUI, deteccion de GPU y modelos, compilacion asistida y configuracion |
| `engine/` | Motor CUDA/C++20 basado en Strata (`litor-engine`, `litor-vision`) |
| `server/` | Servidor HTTP (OpenAI, Anthropic, Model Hub, busqueda web autonoma, embeddings, panel) |
| `web/` | Interfaz web LITOR Studio (`index.html`, `styles.css`, `app.js`, `theme.js`, `i18n.js`, `locales/{en,es,pt}.json`) |
| `docs/es/`, `docs/pt/` | Traducciones limpias y espejadas de `README.md` y `BENCHMARKS.md` (ingles en la raiz) |
| `litor_ctl/`, `litor_cli/` | Gestion de perfiles, ajuste a VRAM y monitor CLI |
| `BENCHMARKS.md` | Tablas completas de velocidad, KLD, paralelo y comparativas de motores |

> **Como agregar otro idioma sin desorden:** crea `web/locales/<lang>.json` (con las mismas claves que `en.json`) y agrega `docs/<lang>/README.md` + `docs/<lang>/BENCHMARKS.md`.

## Base tecnologica y licencia

- Motor CUDA/C++20 basado en **[Strata](https://github.com/Niko1221/Strata)** (licencia MIT).
- LITOR se distribuye bajo licencia MIT - ver [LICENSE](../../LICENSE).
