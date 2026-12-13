**English** | [Español](docs/es/README.md) | [Português](docs/pt/README.md)

# LITOR

Local CUDA inference engine (`litor-engine`, derived from [Strata](https://github.com/Niko1221/Strata)) + **LITOR Studio** web UI (`EN` / `ES` / `PT`).

## Supported Models (RTX 3060 12 GB)

| Model | Arch | Quants | Size | Max Ctx | Est. RAM | Decode (Lossless / Turbo) | Prefill |
|---|---|---|---|---|---|---|---|
| **Swift-Qwen4-35B-A3B** | `qwen4exp` | `IQ3_XXS`, `IQ2_XXS`, `Q4_K_XL` | ~10.6-23 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 24 GB | **89.1 tok/s** (32K) / **74.9** (248K lossless) | **1,537 - 1,676 tok/s** |
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-IQ3_XXS` (`23` Unsloth quants) | ~15.5 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 24 GB | **71.8 - 80.5 tok/s** (8K-128K) / **52.2** (256K) | **1,204 - 1,536 tok/s** |
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-Q4_K_XL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | ~22-36 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 32 GB | **55.3 - 62.6 tok/s** (32K-128K) / **44.2** (256K) | **863 - 1,048 tok/s** |
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `PTQ1_0`, `PQ2_0`, `Q2_0-mtp`, `Q4_0` | ~5.9-7.9 GB | 128K-256K (`KV Q4`) / 32K-64K (`Q8`) | 16 GB | **72 - 135 tok/s** solo / **95.5 agg** (`2x`) | **1,400+ tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | 16 GB | **105.4** (248K) / **115.5 - 125.8 tok/s** | **1,388 / 1,475 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~11.7 GB | 256K | 16 GB | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` | ~17.6 GB | 256K | 32 GB | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Variable | 128K | Size + 2 GB | Native CUDA | Native CUDA |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | Native GGUF | ~1.3 GB | - | 4 GB | 1024-d text/img/video | - |

Full tables & KLD audits: **[BENCHMARKS.md](BENCHMARKS.md)**.

## Decode Throughput (RTX 3060 12 GB, tok/s)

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

## Capabilities

| Area | Details |
|---|---|
| **Qwen4 & Swift-Qwen4 (`qwen4exp`)** | Native GDN + QSA sparse attention + PLE `direct-nvme` (`KLD 0.000000`), bank-striped `P2` IQ kernels, split GGUF, elastic 1M KV (`Q8`/`Q4`), 3-tier RAM + zero-copy `mmap` AVX2, MTP `--spec 4` + PLD 4/3/2-gram + 40-layer CUDA Graphs (`318.5 tok/s` on `sm_80`), opt-in mid-layer `L6..30` Turbo (`KLD 0.0175`) |
| **Bonsai (`qwen35`)** | `PTQ1_0` / `PQ2_0` / `Q2_0-mtp` / `Q4_0`, IMMA INT8 `T128B2`, KV `Q8`/`Q4`, parallel `1..8` slots bit-exact, MTP `--spec 4/5` |
| **Inkling (`inkling2_loop`)** | In-place `NVFP4`/`MXFP4`/`Q8_0`/`Q4_K`/`IQ*`, Pascal `sm_61` `DP4A` (`3.75x` prefill bit-exact), elastic 256K KV (`Q8` / `Q4 Full + Q8 SWA`), Single Mega-Graph, RAM chat cache, opt-in Turbo v2 (`KLD 0.025`) |
| **LITOR Studio** | `EN`/`ES`/`PT` live UI, non-lossless Turbo indicator, Panel KPI cards (`min/max/avg/current`), OpenAI + Anthropic APIs, Model Hub with pinned E2E lineup + disk delete, web search, SHA-256 delta updater |

## Quick Start (Windows)

| Method | Steps |
|---|---|
| **Portable Release** | Download `LITOR-v*-win64-cuda12.zip` from [GitHub Releases](https://github.com/ilitor/litor/releases), extract, run `LITOR.bat` |
| **From Source** | `git clone https://github.com/ilitor/litor.git && cd litor && LITOR.bat` |

### CLI Flags

| Flag | Effect |
|---|---|
| `LITOR.bat path\to\model.gguf` | Launch directly with GGUF (part 1 for split Qwen4) |
| `--models-dir D:\Models` | Persist custom GGUF folder |
| `--rapido` / `--red` | Skip TUI / bind `0.0.0.0` for LAN |
| `--turbo` / `--lossless` | Toggle Turbo mode (default = 100% lossless) |
| `--kv-q4` / `--kv-q8` | Select `KV Q4` (256K-1M) or `KV Q8` lossless |
| `--no-update-check` | Skip startup GitHub Releases check |

### Manual CUDA Build

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

| Arch | GPUs |
|---|---|
| `61` | GTX 10xx (Pascal) |
| `75` | RTX 20xx (Turing) |
| `86` | RTX 30xx (Ampere) |
| `89` | RTX 40xx (Ada) |
| `120` | RTX 50xx (Blackwell) |

## API Endpoints (`http://127.0.0.1:8095`)

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat, streaming, tools, vision, reasoning |
| `POST /v1/messages` | Anthropic Messages API (Claude CLI / Desktop compatible) |
| `POST /v1/embeddings` | Multimodal embeddings (`mistral_contrastive`) |
| `GET /v1/models`, `GET /v1/telemetry` | Active models and live GPU/RAM/tok/s telemetry |
| `GET / POST /api/runtime` | Hot-switch model, profile, ctx (`32K..1M`), slots, KV, Turbo |
| `GET / POST /api/model-dirs` | Auto-detected and custom GGUF folders |
| `GET / POST /api/update` | GitHub Release checker and SHA-256 delta updater |
| `GET /api/hf/search`, `POST /api/hf/delete` | Integrated Hugging Face Model Hub + disk delete |

## License

MIT - engine derived from [Strata](https://github.com/Niko1221/Strata) (MIT). See [LICENSE](LICENSE).
