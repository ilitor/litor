[English](../../README.md) | [Español](../es/README.md) | **Português**

# LITOR

Motor local de inferência CUDA (`litor-engine`, derivado de [Strata](https://github.com/Niko1221/Strata)) + interface web **LITOR Studio** (`EN` / `ES` / `PT`).

## Modelos Suportados (RTX 3060 12 GB)

| Modelo | Arq | Quants | Tamanho | Ctx Máx | RAM Est. | Decode (Lossless / Turbo) | Prefill |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-IQ3_XXS` (`23` quants Unsloth) | ~15.5 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 24 GB | **71.8 - 80.5 tok/s** (8K-128K) / **52.2** (256K) | **1,038 - 1,204 tok/s** |
| **Qwen4-35B-A3B** | `qwen4exp` | `UD-Q4_K_XL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` | ~22-36 GB | **1M** (`KV Q4`) / 256K (`Q8`) | 16 GB (`mmap`) / 32 GB | **55.3 - 62.6 tok/s** (32K-128K) / **44.2** (256K) | **863 - 1,048 tok/s** |
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `PTQ1_0`, `PQ2_0`, `Q2_0-mtp`, `Q4_0` | ~5.9-7.9 GB | 128K-256K (`KV Q4`) / 32K-64K (`Q8`) | 16 GB | **72 - 135 tok/s** solo / **95.5 agg** (`2x`) | **1,400+ tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | 16 GB | **91.1** / **115.5 tok/s** | **1,388 / 1,475 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~11.7 GB | 256K | 16 GB | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` | ~17.6 GB | 256K | 32 GB | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Variável | 128K | Tamanho + 2 GB | CUDA nativo | CUDA nativo |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1.3 GB | - | 4 GB | Embeddings 1024-d | - |

Tabelas completas e auditoria KLD: **[BENCHMARKS.md](BENCHMARKS.md)**.

## Velocidade de Decode (RTX 3060 12 GB, tok/s)

```text
Ternary-Bonsai-2.5-27B (Q2_0-mtp, greedy)  |########################################| 135.0
Inkling-2-Mini UD-Q2_K_XL (Turbo v2)       |##################################      | 115.5
Inkling-2-Mini UD-IQ3_XXS (Turbo v2)       |#############################           |  98.5
Inkling-2-Mini UD-Q2_K_XL (Lossless)       |###########################             |  91.1
Qwen4-35B-A3B UD-IQ3_XXS (Lossless 8K-64K) |########################                |  80.5
Inkling-2-Mini UD-Q4_K_XL (Turbo v2)       |########################                |  79.7
Qwen4-35B-A3B UD-IQ3_XXS (Lossless 128K)   |######################                  |  75.8
Qwen4-35B-A3B UD-Q4_K_XL (Lossless 32K-64K)|###################                     |  62.6
Qwen4-35B-A3B UD-IQ3_XXS (Lossless 256K)   |###############                         |  52.2
Qwen4-35B-A3B UD-Q4_K_XL (1M Ctx, KV Q4)   |############                            |  40.8
```

## Recursos

| Área | Detalhes |
|---|---|
| **Qwen4 (`qwen4exp`)** | GDN nativo + atenção esparsa QSA + PLE `direct-nvme` (`KLD 0.000000`), GGUF split, KV elástico até 1M (`Q8`/`Q4`), RAM em 3 níveis + `mmap` AVX2 para 16 GB RAM, MTP `--spec 2` + draft proxy, Turbo 100% lossless |
| **Bonsai (`qwen35`)** | `PTQ1_0` / `PQ2_0` / `Q2_0-mtp` / `Q4_0`, IMMA INT8 `T128B2`, KV `Q8`/`Q4`, paralelo `1..8` slots bit-exact, MTP `--spec 4/5` |
| **Inkling (`inkling2_loop`)** | Experts `NVFP4`/`MXFP4`/`Q8_0`/`Q4_K`/`IQ*`, KV elástico 256K (`Q8` / `Q4 Full + Q8 SWA`), Single Mega-Graph, cache de chats em RAM, Turbo v2 opt-in (`KLD 0.025`) |
| **LITOR Studio** | UI ao vivo `EN`/`ES`/`PT`, Painel com KPIs (`min/max/méd/atual`), APIs OpenAI + Anthropic, Model Hub com exclusão em disco, busca web, delta updater SHA-256 |

## Início Rápido (Windows)

| Método | Passos |
|---|---|
| **Release Portátil** | Baixar `LITOR-v*-win64-cuda12.zip` de [GitHub Releases](https://github.com/ilitor/litor/releases), extrair e executar `LITOR.bat` |
| **Do Código** | `git clone https://github.com/ilitor/litor.git && cd litor && LITOR.bat` |

### Flags CLI

| Flag | Efeito |
|---|---|
| `LITOR.bat caminho\modelo.gguf` | Inicia direto com o GGUF (parte 1 no Qwen4 split) |
| `--models-dir D:\Models` | Salva pasta GGUF personalizada |
| `--rapido` / `--red` | Pula TUI / escuta em `0.0.0.0` (LAN) |
| `--turbo` / `--lossless` | Alterna Modo Turbo (padrão = 100% lossless) |
| `--kv-q4` / `--kv-q8` | Seleciona `KV Q4` (256K-1M) ou `KV Q8` lossless |
| `--no-update-check` | Desativa verificação de updates ao iniciar |

### Compilação Manual CUDA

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
| `POST /v1/chat/completions` | Chat OpenAI, streaming, tools, visão, reasoning |
| `POST /v1/messages` | API Anthropic Messages (compatível com Claude CLI / Desktop) |
| `POST /v1/embeddings` | Embeddings multimodais (`mistral_contrastive`) |
| `GET /v1/models`, `GET /v1/telemetry` | Modelos ativos e telemetria GPU/RAM/tok/s |
| `GET / POST /api/runtime` | Troca quente de modelo, perfil, ctx (`32K..1M`), slots, KV, Turbo |
| `GET / POST /api/model-dirs` | Pastas autodetectadas e personalizadas |
| `GET / POST /api/update` | Verificador e delta updater SHA-256 de GitHub Releases |
| `GET /api/hf/search`, `POST /api/hf/delete` | Model Hub integrado com Hugging Face + exclusão em disco |

## Licença

MIT - motor derivado de [Strata](https://github.com/Niko1221/Strata) (MIT). Ver [LICENSE](../../LICENSE).
