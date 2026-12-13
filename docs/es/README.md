[English](../../README.md) | **Español** | [Português](../pt/README.md)

# LITOR

Motor local de inferencia CUDA (`litor-engine`, derivado de [Strata](https://github.com/Niko1221/Strata)) + interfaz web **LITOR Studio** (`EN` / `ES` / `PT`).

## Modelos Soportados (RTX 3060 12 GB)

| Modelo | Arq | Quants | Tamaño | Ctx Máx | RAM Est. | Decode (Lossless / Turbo) | Prefill |
|---|---|---|---|---|---|---|---|
| **Swift-Qwen4-35B-A3B** | `qwen4exp` | `IQ3_XXS`, `IQ2_XXS`, `Q4_K_XL` | ~10.6-23 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 24 GB | **89.1 tok/s** (32K) / **74.9** (248K lossless) | **1,537 - 1,676 tok/s** |
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-IQ3_XXS` (`23` quants Unsloth) | ~15.5 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 24 GB | **71.8 - 80.5 tok/s** (8K-128K) / **52.2** (256K) | **1,204 - 1,536 tok/s** |
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-Q4_K_XL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | ~22-36 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 32 GB | **55.3 - 62.6 tok/s** (32K-128K) / **44.2** (256K) | **863 - 1,048 tok/s** |
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `PTQ1_0`, `PQ2_0`, `Q2_0-mtp`, `Q4_0` | ~5.9-7.9 GB | 128K-256K (`KV Q4`) / 32K-64K (`Q8`) | 16 GB | **72 - 135 tok/s** solo / **95.5 agg** (`2x`) | **1,400+ tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | 16 GB | **105.4** (248K) / **115.5 - 125.8 tok/s** | **1,388 / 1,475 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~11.7 GB | 256K | 16 GB | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` | ~17.6 GB | 256K | 32 GB | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Variable | 128K | Peso + 2 GB | CUDA nativo | CUDA nativo |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1.3 GB | - | 4 GB | Embeddings 1024-d | - |

Tablas completas y auditoría KLD: **[BENCHMARKS.md](BENCHMARKS.md)**.

## Velocidad de Decode (RTX 3060 12 GB, tok/s)

```text
Ternary-Bonsai-2.5-27B (Q2_0-mtp, greedy)  |########################################| 135.0
Inkling-2-Mini UD-Q2_K_XL (Turbo)          |#####################################   | 125.8
Inkling-2-Mini UD-Q2_K_XL (Lossless 248K)  |###############################         | 105.4
Inkling-2-Mini UD-IQ3_XXS (Turbo v2)       |#############################           |  98.5
Swift-Qwen4-35B-A3B IQ3_XXS (Lossless 32K) |##########################              |  89.1
Qwen4-35B-A3B UD-IQ3_XXS (Lossless 8K-64K) |########################                |  80.5
Inkling-2-Mini UD-Q4_K_XL (Turbo v2)       |########################                |  79.7
Swift-Qwen4-35B-A3B IQ3_XXS (Lossless 248K)|######################                  |  74.9
Qwen4-35B-A3B UD-Q4_K_XL (Lossless 32K-64K)|###################                     |  62.6
Qwen4-35B-A3B UD-Q4_K_XL (1M Ctx, KV Q4)   |############                            |  40.8
```

## Capacidades

| Área | Detalles |
|---|---|
| **Qwen4 y Swift-Qwen4 (`qwen4exp`)** | GDN nativo + atención dispersa QSA + PLE `direct-nvme` (`KLD 0.000000`), kernels IQ `P2` bank-striped, GGUF split, KV elástico hasta 1M (`Q8`/`Q4`), RAM en 3 niveles + `mmap` AVX2, MTP `--spec 4` + PLD 4/3/2-gram + CUDA Graphs de 40 capas (`318.5 tok/s` en `sm_80`), Modo Turbo opt-in en capas medias `L6..30` (`KLD 0.0175`) |
| **Bonsai (`qwen35`)** | `PTQ1_0` / `PQ2_0` / `Q2_0-mtp` / `Q4_0`, IMMA INT8 `T128B2`, KV `Q8`/`Q4`, paralelo `1..8` slots bit-exact, MTP `--spec 4/5` |
| **Inkling (`inkling2_loop`)** | Expertos `NVFP4`/`MXFP4`/`Q8_0`/`Q4_K`/`IQ*`, `DP4A` en Pascal `sm_61` (`3.75x` prefill bit-exact), KV elástico 256K (`Q8` / `Q4 Full + Q8 SWA`), Single Mega-Graph, caché de chats en RAM, Turbo v2 opt-in (`KLD 0.025`) |
| **LITOR Studio** | UI en vivo `EN`/`ES`/`PT`, aviso explícito de Modo Turbo no lossless, Panel con KPIs (`min/max/avg/actual`), APIs OpenAI + Anthropic, Model Hub con catálogo E2E pineado + borrado en disco, búsqueda web, delta updater SHA-256 |

## Inicio Rápido (Windows)

| Método | Pasos |
|---|---|
| **Release Portable** | Descargar `LITOR-v*-win64-cuda12.zip` de [GitHub Releases](https://github.com/ilitor/litor/releases), extraer y abrir `LITOR.bat` |
| **Desde Código** | `git clone https://github.com/ilitor/litor.git && cd litor && LITOR.bat` |

### Flags CLI

| Flag | Efecto |
|---|---|
| `LITOR.bat ruta\modelo.gguf` | Arranca directo con el GGUF (parte 1 en Qwen4 split) |
| `--models-dir D:\Models` | Agrega carpeta GGUF persistente |
| `--rapido` / `--red` | Salta TUI / escucha en `0.0.0.0` (LAN) |
| `--turbo` / `--lossless` | Activa Turbo o fuerza 100% lossless (default) |
| `--kv-q4` / `--kv-q8` | Elige `KV Q4` (256K-1M) o `KV Q8` lossless |
| `--no-update-check` | Desactiva chequeo de updates al inicio |

### Compilación Manual CUDA

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

| Arq | GPUs |
|---|---|
| `61` | GTX 10xx (Pascal) |
| `75` | RTX 20xx (Turing) |
| `86` | RTX 30xx (Ampere) |
| `89` | RTX 40xx (Ada) |
| `120` | RTX 50xx (Blackwell) |

## Endpoints API (`http://127.0.0.1:8095`)

| Endpoint | Uso |
|---|---|
| `POST /v1/chat/completions` | Chat OpenAI, streaming, tools, visión, reasoning |
| `POST /v1/messages` | API Anthropic Messages (compatible con Claude CLI / Desktop) |
| `POST /v1/embeddings` | Embeddings multimodales (`mistral_contrastive`) |
| `GET /v1/models`, `GET /v1/telemetry` | Modelos activos y telemetría GPU/RAM/tok/s |
| `GET / POST /api/runtime` | Cambio en caliente de modelo, perfil, ctx (`32K..1M`), slots, KV, Turbo |
| `GET / POST /api/model-dirs` | Carpetas autodetectadas y personalizadas |
| `GET / POST /api/update` | Verificador y delta updater SHA-256 de GitHub Releases |
| `GET /api/hf/search`, `POST /api/hf/delete` | Model Hub integrado con Hugging Face + borrado en disco |

## Licencia

MIT - motor derivado de [Strata](https://github.com/Niko1221/Strata) (MIT). Ver [LICENSE](../../LICENSE).
