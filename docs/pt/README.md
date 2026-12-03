[English](../../README.md) | [Español](../es/README.md) | **Português**

# LITOR

Motor de inferencia CUDA local 100% lossless baseado em [Strata](https://github.com/Niko1221/Strata) e estudio web (**LITOR Studio**) para executar modelos GGUF em GPUs NVIDIA de consumo.

> **Base do motor:** `litor-engine` e um motor CUDA/C++20 derivado do **Strata** (MIT), estendido com kernels nativos lossless, carregamento direto de GGUF na VRAM, KV elastico ate 256K, servico paralelo multi-slot, decodificacao especulativa MTP, Modo Turbo v2 opt-in e backends dedicados para **Ternary-Bonsai-2.5-27B** (`qwen35`), **Inkling-2-Mini** (`inkling2_loop`), **LFM2 / LFM2-MoE** (`lfm2`, `lfm2moe`) e **Mistral-Multimodal-Embed-1B** (`mistral_contrastive`).

- [Modelos suportados e visao geral](#modelos-suportados-e-visao-geral)
- [Velocidade e benchmarks](#velocidade-e-benchmarks) ([ver tabelas completas em BENCHMARKS.md](BENCHMARKS.md))
- [Recursos](#recursos)
- [Inicio rapido (Windows)](#inicio-rapido-windows)
- [Compilacao manual do motor CUDA](#compilacao-manual-do-motor-cuda)
- [API e endpoints](#api-e-endpoints)
- [Estrutura do projeto e idiomas](#estrutura-do-projeto-e-idiomas)
- [Base tecnologica e licenca](#base-tecnologica-e-licenca)

## Modelos suportados e visao geral

| Modelo | Arquitetura | Quantizacao / formato | Tamanho aprox. | Contexto max. | Decode (RTX 3060 12 GB) | Prefill 2K (RTX 3060 12 GB) | Notas principais |
|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternario), `Q4_0` | ~7.9 GB | 32K (12 GB) / 64K-131K (16 GB+) | **72 - 135 tok/s** solo / **95.5 agg** (`2x16K`) | **1,400+ tok/s** | Kernels IMMA INT8 `T128B2`, FlashAttention XOR-swizzled, GDN Tensor Core scan, KV Q8, **paralelo 1-8 slots** (bit-exact) |
| **Inkling-2-Mini** (recomendado 12 GB) | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | 256K | **91.1** (lossless) / **114.8 - 115.5 tok/s** (Turbo v2) | **1,388 / 1,475 tok/s** | Todos os especialistas na VRAM (`3,072/3,072`), MMQ INT8, KV elastico, Single Mega-Graph, visao (`mmproj-F16`) |
| **Inkling-2-Mini** (equilibrado) | `inkling2_loop` | `UD-IQ3_XXS` | ~10.9 - 11.7 GB | 256K | **74.6** (lossless) / **98.5 tok/s** (Turbo v2) | **917 / 1,054 tok/s** | Melhor qualidade/GB em 12 GB (KLD 0.0275 vs SQ-20) |
| **Inkling-2-Mini** (alta precisao) | `inkling2_loop` | `UD-Q4_K_XL` / `UD-Q4_K_M` | ~17.6 GB | 256K | **37.1** (lossless) / **79.7 tok/s** (Turbo v2) | **403 / 584 tok/s** | Hibrido em 12 GB (`1,970 - 2,202` especialistas VRAM); supera Maya **+19%** lossless e **2.58x** no Turbo v2 |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0` | Variavel | 128K | Em medicao | Em medicao | Runtime CUDA nativo com ShortConv, GQA e roteamento MoE |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | GGUF nativo | ~1B params | - | Embeddings 1024-d | - | Texto, imagem e video via `/v1/embeddings` e aba dedicada |

## Velocidade e benchmarks

Resumo das medicoes em **RTX 3060 12 GB** e **GTX 1070 8 GB**. Dados detalhados por contexto, KLD/Top-1 do Turbo v2, paralelo no Bonsai, projecoes por GPU (RTX 5060 Ti 16 GB e GTX 1070 8 GB) e comparativos de motores estao em **[BENCHMARKS.md](BENCHMARKS.md)**:

| Configuracao / comparativo | Modelo / arquivo | Decode | Prefill 2K | Contexto | Detalhe |
|---|---|---|---|---|---|
| **LITOR (`qwen35` solo)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--spec 4`) | **130+ tok/s** greedy / **72 - 99** chat | **1,400+ tok/s** | 32K (12 GB) / 64K (16 GB+) | [Resumo por modelo](BENCHMARKS.md#resumo-por-modelo-rtx-3060-12-gb) |
| **LITOR (`qwen35` paralelo)** - RTX 3060 12 GB | `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`--batch 2` / `4`) | **95.5 agg** (`2x16K`) / **92.0 agg** (`4x8K`) | **1,400+ tok/s** | 16K/slot (`2x`) / 8K/slot (`4x`) | [Bonsai em paralelo](BENCHMARKS.md#servico-paralelo-no-ternary-bonsai-qwen35) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (Lossless / Turbo v2) | **37.1** / **79.7 tok/s** (**2.15x**) | **403 / 584 tok/s** | 32K - 262K | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-IQ3_XXS` (Lossless / Turbo v2) | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | 256K (KV INT8) | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop` Turbo v2)** - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q2_K_XL` (Lossless / Turbo v2) | **91.1** / **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | 256K (KV INT8) | [Modo Turbo v2](BENCHMARKS.md#modo-turbo-v2-opt-in-vs-turbo-v1-vs-100-lossless) |
| **LITOR (`inkling2_loop`)** - GTX 1070 8 GB | `Inkling-2-Mini-UD-Q2_K_XL` | **42.7 - 50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | 172K | [Resultados GTX 1070](BENCHMARKS.md#desempenho-na-gtx-1070-8-gb-pascal-sm_61) |
| Maya v1.1.75 - RTX 3060 12 GB | `Inkling-2-Mini-UD-Q4_K_XL` (offload) | 24 - 35 tok/s (media 30.9) | - | 32K - 262K | [Q4 vs Q4 contra Maya](BENCHMARKS.md#comparativo-de-motores-no-inkling-2-mini-rtx-3060-12-gb) |

## Recursos

- **Motor CUDA nativo (`litor-engine`, baseado no Strata) - padrao 100% lossless**:
  - **Qwen3.5 / Ternary-Bonsai-2.5-27B (`qwen35`)**: kernels IMMA INT8 fundidos (`T128B2`), FlashAttention prefill XOR-swizzled, GDN Tensor Core scan coalescido, KV Q8, decodificacao especulativa MTP (`--spec 4`) e **servico paralelo multi-slot (`--batch 1..8`)** com pools KV/SSM/conv isolados por slot, CUDA Graphs por slot e limites seguros de contexto por VRAM.
  - **Inkling-2-Mini (`inkling2_loop`)**: especialistas in-place `NVFP4`, `MXFP4`, `Q8_0`, `Q4_K`, `Q5_K`, `IQ4_NL`, `IQ3_XXS`, `IQ2_*`, `IQ1_S`, `Q2_0` com `MMQ` INT8 Tensor Core, `Q8_0` empacotado sem perdas, KV elastico ate **256K**, Single Mega-Graph, cache de conversas em RAM e **Modo Turbo v2** opt-in (poda por camadas, renormalizacao exata L2-RMS, prefill zero-skip, controle de especialistas cold externos e compactacao `Q8_0 -> NVFP4`).
  - **LFM2 / LFM2-MoE (`lfm2`, `lfm2moe`)**: suporte CUDA nativo para camadas ShortConv, GQA e MoE.
  - **Mistral-Multimodal-Embed-1B (`mistral_contrastive`)**: embeddings multimodais de texto, imagem e video em 1024 dimensoes via `/v1/embeddings`.
- **Lancador clone-and-run (`LITOR.bat`)**:
  - Detecta Python 3 (cria `.venv` e instala `requirements.txt` automaticamente se faltarem dependencias), detecta GPU NVIDIA e modelos GGUF locais ou baixa direto do Hugging Face com retomada.
  - Se faltar `litor-engine.exe`, oferece compilacao assistida com CMake + Ninja + CUDA.
- **LITOR Studio (Web UI + API OpenAI e Anthropic)**:
  - **Interface em 3 idiomas ao vivo (`EN` / `ES` / `PT`)**: troca instantanea via `web/i18n.js` + `web/locales/{en,es,pt}.json` com deteccao automatica do navegador e sem recarregar.
  - **3 modos de largura do chat**: **Centralizado** (`760px`), **Confortavel** (`1020px`) e **Amplo** (`1680px` / tela cheia) direto na barra da sessao, salvo em `localStorage`.
  - **Model Hub** integrado com busca no Hugging Face, filtros por arquitetura, ficha tecnica e downloads retomaveis.
  - **Busca web autonoma** (`web_search` / `web_fetch`): o modelo decide quando consultar a web ou ler URLs e cita fontes inline.
  - **Deteccao automatica e pastas personalizadas**: escaneia automaticamente `models/`, `~/Models`, **Unsloth**, **LM Studio**, **Ollama** (manifests e blobs), **Hugging Face Hub**, **llama.cpp**, **Jan** e **GPT4All**, alem de pastas personalizadas no Painel (`POST /api/model-dirs`), CLI (`--models-dir`) ou `LITOR_MODEL_DIRS`.
  - **Painel de telemetria ao vivo**: VRAM, RAM, temperatura, tok/s, uso exato de contexto, troca a quente de modelo, perfil (`basico`, `mediano`, `alto`), slots paralelos (`1 / 2 / 4 / 8`), **seletor de Cache KV (`Q8 Lossless` / `Q4 256K Longo`)**, checkbox **Modo Turbo** opt-in (`POST /api/runtime`) e **verificador de atualizacoes via GitHub Releases** (opt-in, verificado por SHA-256, preserva `models/` e `data/`).

## Inicio rapido (Windows)

### Release portatil 1-click (Recomendado)

1. Baixe o ultimo `LITOR-v*-win64-cuda12.zip` em **[GitHub Releases](https://github.com/ilitor/litor/releases)** (inclui Python portatil, motor CUDA 12 multi-arquitetura para GTX 10xx / RTX 20xx / 30xx / 40xx / 50xx e LITOR Studio).
2. Extraia onde preferir e clique duas vezes em **`LITOR.bat`**.

### A partir do codigo-fonte

```bat
git clone https://github.com/ilitor/litor.git
cd litor
LITOR.bat
```

Opcoes de linha de comando:
- `LITOR.bat caminho\para\modelo.gguf` - iniciar diretamente com um arquivo `.gguf`.
- `LITOR.bat --models-dir D:\MeusModelos` - adicionar uma pasta personalizada de GGUF (salva automaticamente).
- `LITOR.bat --rapido` - pular menu e iniciar com a ultima configuracao salva.
- `LITOR.bat --red` - escutar em `0.0.0.0` para acesso na rede local.
- `LITOR.bat --turbo` / `--lossless` - ativar Modo Turbo v2 opt-in ou forcar modo 100% lossless.
- `LITOR.bat --kv-q4` / `--kv-q8` - escolher `Q4 256K Longo` (Full-Attention Q4 + SWA Q8, economiza ~2 GB VRAM a 256K) ou cache KV `Q8 Lossless` padrao no Inkling.
- `LITOR.bat --no-update-check` - desativar a verificacao de releases ao iniciar (ou alternar em **Painel -> Atualizacoes do LITOR**).

## Compilacao manual do motor CUDA

Requisitos: Visual Studio 2022 (MSVC x64), CMake 3.24+, Ninja, CUDA Toolkit 12.x+.

```bat
cmake -S engine -B build\sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build\sm86 --target litor-engine -j
```

Ajuste `-DCMAKE_CUDA_ARCHITECTURES` conforme sua GPU (`61` Pascal GTX 10xx, `75` Turing, `86` Ampere RTX 30xx, `89` Ada RTX 40xx, `120` Blackwell RTX 50xx).

## API e endpoints

O servidor expoe APIs compativeis e o LITOR Studio em `http://127.0.0.1:8095`:

- `POST /v1/chat/completions` - API compativel com OpenAI (streaming, tool calling, visao, slots paralelos).
- `POST /v1/messages` - API compativel com Anthropic.
- `POST /v1/embeddings` - embeddings multimodais (`mistral_contrastive`).
- `GET /v1/models` e `GET /v1/telemetry` - modelos ativos e telemetria ao vivo.
- `GET / POST /api/runtime` - troca a quente de modelo, perfil, contexto, slots paralelos e Modo Turbo.
- `GET / POST /api/model-dirs` - listar pastas detectadas automaticamente e adicionar/remover/reescanear caminhos personalizados.
- `GET / POST /api/update` - consultar GitHub Releases, ignorar versoes, configurar verificacao automatica, baixar/verificar SHA-256 e aplicar atualizacoes.
- `GET /api/hf/search`, `GET /api/hf/downloads` - Model Hub do Hugging Face.

## Estrutura do projeto e idiomas

| Caminho | Descricao |
|---|---|
| `LITOR.bat` | Lancador clone-and-run com instalacao automatica de dependencias e TUI interativa |
| `app/litor.py` | TUI, deteccao de GPU e modelos, compilacao assistida e configuracao |
| `engine/` | Motor CUDA/C++20 baseado no Strata (`litor-engine`, `litor-vision`) |
| `server/` | Servidor HTTP (OpenAI, Anthropic, Model Hub, busca web autonoma, embeddings, painel) |
| `web/` | Interface web LITOR Studio (`index.html`, `styles.css`, `app.js`, `theme.js`, `i18n.js`, `locales/{en,es,pt}.json`) |
| `docs/es/`, `docs/pt/` | Traducoes limpas e espelhadas de `README.md` e `BENCHMARKS.md` (ingles na raiz) |
| `litor_ctl/`, `litor_cli/` | Gestao de perfis, ajuste de VRAM e monitor CLI |
| `BENCHMARKS.md` | Tabelas completas de velocidade, KLD, paralelo e comparativos de motores |

> **Como adicionar outro idioma:** crie `web/locales/<lang>.json` (com as mesmas chaves de `en.json`) e adicione `docs/<lang>/README.md` + `docs/<lang>/BENCHMARKS.md`.

## Base tecnologica e licenca

- Motor CUDA/C++20 baseado em **[Strata](https://github.com/Niko1221/Strata)** (licenca MIT).
- LITOR e distribuido sob a licenca MIT - veja [LICENSE](../../LICENSE).
