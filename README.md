**English** | [Español](docs/es/README.md) | [Português](docs/pt/README.md)

# LITOR

100% lossless local CUDA inference engine derived from [Strata](https://github.com/Niko1221/Strata) and web studio (**LITOR Studio**) for running GGUF models on consumer NVIDIA GPUs.

> **Engine foundation:** `litor-engine` is a CUDA/C++20 engine derived from **Strata** (MIT), extended with native lossless kernels, direct VRAM GGUF loading, elastic KV up to 256K, multi-slot concurrent serving, MTP speculative decoding, opt-in Turbo Mode v2, and dedicated backends for **Ternary-Bonsai-2.5-27B** (`qwen35`), **Inkling-2-Mini** (`inkling2_loop`), **LFM2 / LFM2-MoE** (`lfm2`, `lfm2moe`), and **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`).

- [Supported Models & Overview](#supported-models--overview)
- [Speed & Benchmarks](#speed--benchmarks) ([full tables in BENCHMARKS.md](BENCHMARKS.md))
- [Key Features](#key-features)
- [Quick Start (Windows)](#quick-start-windows)
- [Manual CUDA Build](#manual-cuda-build)
- [API & Endpoints](#api--endpoints)
- [Project Structure & Translations](#project-structure--translations)
- [Upstream Base & License](#upstream-base--license)

## Supported Models & Overview

| Model | Architecture | Quantization / Format | Approx. Size | Max Context | Decode (RTX 3060 12 GB) | Prefill 2K (RTX 3060 12 GB) | Key Notes |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternary), `Q4_0` | ~7.9 GB | 32K (12 GB) / 64K-131K (16 GB+) | **72 - 135 tok/s** solo / **95.5 agg** (`2x16K`) | **1,400+ tok/s** | IMMA INT8 `T128B2`, XOR-swizzled FlashAttention, GDN Tensor Core scan, KV Q8, **parallel 1-8 slots** (bit-exact) |
| **Inkling-2-Mini** (recommended 12 GB) | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | **91.1** (lossless) / **114.8 - 115.5 tok/s** (Turbo v2) | **1,388 / 1,475 tok/s** | 100% experts in VRAM (`3,072/3,072`), MMQ INT8, elastic KV, Single Mega-Graph, vision (`mmproj-F16`) |
| **Inkling-2-Mini** (balanced) | `inkling2_loop` | `UD-IQ3_XXS` | ~10.9 - 11.7 GB | 256K | **74.6** (lossless) / **98.5 tok/s** (Turbo v2) | **917 / 1,054 tok/s** | Best quality/GB on 12 GB (KLD 0.0275 vs SQ-20) |
| **Inkling-2-Mini** (high precision) | `inkling2_loop` | `UD-Q4_K_XL` / `UD-Q4_K_M` | ~17.6 GB | 256K | **37.1** (lossless) / **79.7 tok/s** (Turbo v2) | **403 / 584 tok/s** | Hybrid 12 GB (`1,970 - 2,202` VRAM experts); beats Maya **+19%** lossless and **2.58x** in Turbo v2 |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Varies | 128K | Measuring | Measuring | Native CUDA runtime with ShortConv, GQA, and MoE routing |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | Native GGUF | ~1B params | - | 1024-d embeddings | - | Text, image, and video via `/v1/embeddings` and dedicated Studio tab |

## Speed & Benchmarks

Summary measured on **RTX 3060 12 GB** and **GTX 1070 8 GB**. Full context scaling, Turbo v2 KLD/Top-1 metrics, Bonsai parallel benchmarks, GPU projections (RTX 5060 Ti 16 GB & GTX 1070 8 GB), and engine comparisons are in **[BENCHMARKS.md](BENCHMARKS.md)**:

| Configuration / Comparison | Model / File | Decode | Prefill 2K | Context | Details |
|---|---|---|---|---|---|
| **LITOR (`qwen35` solo)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--spec 4`) | **130+ tok/s** greedy / **72 - 99** chat | **1,400+ tok/s** | 32K (12 GB) / 64K (16 GB+) | [Model Summary](BENCHMARKS.md#model-summary-rtx-3060-12-gb) |
| **LITOR (`qwen35` parallel)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--batch 2` / `4`) | **95.5 agg** (`2x16K`) / **92.0 agg** (`4x8K`) | **1,400+ tok/s** | 16K/slot (`2x`) / 8K/slot (`4x`) | [Bonsai Parallel](BENCHMARKS.md#ternary-bonsai-qwen35-parallel-serving) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (Lossless / Turbo v2) | **37.1** / **79.7 tok/s** (**2.15x**) | **403 / 584 tok/s** | 32K - 262K | [Turbo Mode v2](BENCHMARKS.md#turbo-mode-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-IQ3_XXS` (Lossless / Turbo v2) | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | 256K (KV INT8) | [Turbo Mode v2](BENCHMARKS.md#turbo-mode-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q2_K_XL` (Lossless / Turbo v2) | **91.1** / **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | 256K (KV INT8) | [Turbo Mode v2](BENCHMARKS.md#turbo-mode-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop`)** - GTX 1070 8 GB | `Inkling-2-Mini-UD-Q2_K_XL` | **42.7 - 50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | 172K | [GTX 1070 Results](BENCHMARKS.md#gtx-1070-8-gb-pascal-sm_61-performance) |
| Maya v1.1.75 - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (offload) | 24 - 35 tok/s (avg 30.9) | - | 32K - 262K | [Q4 vs Q4 against Maya](BENCHMARKS.md#engine-comparison-on-inkling-2-mini-rtx-3060-12-gb) |

## Key Features

- **Native CUDA engine (`litor-engine`, derived from Strata) - 100% lossless default**:
  - **Qwen3.5 / Ternary-Bonsai-2.5-27B (`qwen35`)**: fused IMMA INT8 kernels (`T128B2`), XOR-swizzled FlashAttention prefill, coalesced GDN Tensor Core scan, KV Q8, MTP speculative decoding (`--spec 4`), and **multi-slot concurrent serving (`--batch 1..8`)** with isolated per-slot KV/SSM/conv pools, per-slot CUDA Graphs, and VRAM-safe automatic per-slot context limits.
  - **Inkling-2-Mini (`inkling2_loop`)**: in-place `NVFP4`, `MXFP4`, `Q8_0`, `Q4_K`, `Q5_K`, `IQ4_NL`, `IQ3_XXS`, `IQ2_*`, `IQ1_S`, `Q2_0` experts with `MMQ` INT8 Tensor Core, lossless packed `Q8_0`, elastic KV up to **256K**, Single Mega-Graph, RAM conversation cache, and opt-in **Turbo Mode v2** (layer-aware pruning, exact L2-RMS weight renormalization, prefill zero-weight skipping, outer cold throttling, and `Q8_0 -> NVFP4` compaction).
  - **LFM2 / LFM2-MoE (`lfm2`, `lfm2moe`)**: native CUDA runtime for ShortConv, GQA, and MoE layers.
  - **Mistral-Multimodal-Embed-1B (`mistral_contrastive`)**: 1024-d multimodal text, image, and video embeddings via `/v1/embeddings`.
- **Clone-and-run launcher (`LITOR.bat`)**:
  - Auto-detects Python 3 (creates `.venv` and installs `requirements.txt` if needed), detects NVIDIA GPUs and local GGUF models, or downloads directly from Hugging Face with resume support.
  - If `litor-engine.exe` is missing, offers assisted compilation with CMake + Ninja + CUDA.
- **LITOR Studio (Web UI + OpenAI & Anthropic API)**:
  - **3-Language Live UI (`EN` / `ES` / `PT`)**: instant switching via `web/i18n.js` + `web/locales/{en,es,pt}.json` with browser language auto-detection and zero reload.
  - **3 Chat Width Layouts**: **Centered** (`760px`), **Comfortable** (`1020px`), and **Wide** (`1680px` / full width) directly from the session bar, persisted in `localStorage`.
  - **Integrated Model Hub**: Hugging Face search, architecture filters, model specs, and resumable downloads.
  - **Autonomous Web Search (`web_search` / `web_fetch`)**: the model decides when to search the web or fetch URLs and cites sources inline.
  - **Automatic Model Discovery & Custom Folders**: automatically scans `models/`, `~/Models`, **Unsloth**, **LM Studio**, **Ollama** (manifests + blobs), **Hugging Face Hub**, **llama.cpp**, **Jan**, and **GPT4All** caches, plus unlimited user-defined folders in the Panel UI (`POST /api/model-dirs`), CLI (`--models-dir`), or `LITOR_MODEL_DIRS`.
  - **Live Telemetry & Hot Runtime Controls**: VRAM, RAM, GPU temp, tok/s, exact context usage, hot model switching, resource profiles (`basico`, `mediano`, `alto`), parallel slots (`1 / 2 / 4 / 8`), **KV Cache selector (`Q8 Lossless` / `Q4 256K Long`)**, opt-in **Turbo Mode** checkbox (`POST /api/runtime`), and **built-in GitHub Release update checker** (opt-in, SHA-256 verified, preserves `models/` and `data/`).

## Quick Start (Windows)

### 1-Click Portable Release (Recommended)

1. Download the latest `LITOR-v*-win64-cuda12.zip` from **[GitHub Releases](https://github.com/ilitor/litor/releases)** (includes portable Python, multi-arch CUDA 12 engine for GTX 10xx / RTX 20xx / 30xx / 40xx / 50xx, and LITOR Studio).
2. Extract anywhere and double-click **`LITOR.bat`**.

### From Source

```bat
git clone https://github.com/ilitor/litor.git
cd litor
LITOR.bat
```

Command-line flags:
- `LITOR.bat path\to\model.gguf` - launch directly with a `.gguf` file.
- `LITOR.bat --models-dir D:\MyModels` - add a custom GGUF folder (persisted for future runs).
- `LITOR.bat --rapido` - skip menu and boot with the last saved configuration.
- `LITOR.bat --red` - listen on `0.0.0.0` for LAN access.
- `LITOR.bat --turbo` / `--lossless` - enable opt-in Turbo Mode v2 or enforce 100% lossless mode.
- `LITOR.bat --kv-q4` / `--kv-q8` - select `Q4 256K Long` (Full-Attention Q4 + SWA Q8, saves ~2 GB VRAM at 256K) or default `Q8 Lossless` KV cache on Inkling.
- `LITOR.bat --no-update-check` - disable the startup GitHub Releases check (or toggle it in **Panel -> LITOR updates**).

## Manual CUDA Build

Requirements: Visual Studio 2022 (MSVC x64), CMake 3.24+, Ninja, CUDA Toolkit 12.x+.

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

Set `-DCMAKE_CUDA_ARCHITECTURES` for your GPU (`61` Pascal GTX 10xx, `75` Turing, `86` Ampere RTX 30xx, `89` Ada RTX 40xx, `120` Blackwell RTX 50xx).

## API & Endpoints

The server exposes compatible APIs and LITOR Studio at `http://127.0.0.1:8095`:

- `POST /v1/chat/completions` - OpenAI-compatible API (streaming, tool calling, vision, parallel slots).
- `POST /v1/messages` - Anthropic-compatible API.
- `POST /v1/embeddings` - multimodal embeddings (`mistral_contrastive`).
- `GET /v1/models` and `GET /v1/telemetry` - active models and live telemetry.
- `GET / POST /api/runtime` - hot-switch model, profile, context, parallel slots, and Turbo mode.
- `GET / POST /api/model-dirs` - inspect auto-detected model directories and add/remove/rescan custom folders.
- `GET / POST /api/update` - check GitHub Releases, skip versions, toggle auto-check, download/verify SHA-256, and apply updates.
- `GET /api/hf/search`, `GET /api/hf/downloads` - Hugging Face Model Hub.

## Project Structure & Translations

| Path | Description |
|---|---|
| `LITOR.bat` | Clone-and-run launcher with automatic Python dependency setup and interactive TUI |
| `app/litor.py` | TUI, GPU/model detection, assisted CUDA build, and runtime config |
| `engine/` | CUDA/C++20 engine derived from Strata (`litor-engine`, `litor-vision`) |
| `server/` | HTTP server (OpenAI, Anthropic, Model Hub, autonomous web search, embeddings, panel) |
| `web/` | LITOR Studio UI (`index.html`, `styles.css`, `app.js`, `theme.js`, `i18n.js`, `locales/{en,es,pt}.json`) |
| `docs/es/`, `docs/pt/` | Clean mirrored translations of `README.md` and `BENCHMARKS.md` (English stays at root) |
| `litor_ctl/`, `litor_cli/` | Profile management, VRAM tuning, and CLI status monitor |
| `BENCHMARKS.md` | Full speed, KLD, parallel serving, and cross-engine comparison tables |

> **Adding another language:** create `web/locales/<lang>.json` (matching the key set in `en.json`) and add `docs/<lang>/README.md` + `docs/<lang>/BENCHMARKS.md`.

## Upstream Base & License

- CUDA/C++20 engine derived from **[Strata](https://github.com/Niko1221/Strata)** (MIT license).
- LITOR is distributed under the MIT License - see [LICENSE](LICENSE).
