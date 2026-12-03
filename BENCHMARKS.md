**English** | [Español](docs/es/BENCHMARKS.md) | [Português](docs/pt/BENCHMARKS.md)

# LITOR - Benchmarks & Comparisons

Measured performance and quality data for `litor-engine` (CUDA/C++20 engine derived from [Strata](https://github.com/Niko1221/Strata)). Back to [README](README.md).

- [Model Summary (RTX 3060 12 GB)](#model-summary-rtx-3060-12-gb)
- [Ternary-Bonsai (`qwen35`) Parallel Serving](#ternary-bonsai-qwen35-parallel-serving)
- [Turbo Mode v2 (Opt-In) vs Turbo v1 vs 100% Lossless](#turbo-mode-v2-opt-in-vs-turbo-v1-vs-100-lossless)
- [True Lossless Fidelity Audit (FP32 Reference & Sampler)](#true-lossless-fidelity-audit-fp32-reference--sampler)
- [Engine Comparison on Inkling-2-Mini (RTX 3060 12 GB)](#engine-comparison-on-inkling-2-mini-rtx-3060-12-gb)
- [Estimated GPU Projections (RTX 5060 Ti 16 GB & GTX 1070 8 GB)](#estimated-gpu-projections-rtx-5060-ti-16-gb--gtx-1070-8-gb)
- [Context Scaling & RAM Session Cache (RTX 3060 12 GB)](#context-scaling--ram-session-cache-rtx-3060-12-gb)
- [GTX 1070 8 GB (Pascal `sm_61`) Performance](#gtx-1070-8-gb-pascal-sm_61-performance)
- [Quality per GB (KLD vs SQ-20 Reference)](#quality-per-gb-kld-vs-sq-20-reference)
- [Test Environment & Notes](#test-environment--notes)

## Model Summary (RTX 3060 12 GB)

| Model | Architecture | File / Quant | File Size | Est. System RAM (DDR4) | Max Context | Decode (Lossless / Turbo v2) | Prefill 2K (Lossless / Turbo v2) | Notes |
|---|---|---|---|---|---|---|---|---|
| **Ternary-Bonsai-2.5-27B** | `qwen35` | `Q2_0-mtp` (ternary) | ~7.9 GB | ~9 - 11 GB | 32K (`1x`), 16K (`2x`), 8K (`4x`) | **72 - 135 tok/s** solo / **95.5 agg** (`2x`) | **1,400+ tok/s** | 100% lossless; IMMA INT8 `T128B2`, XOR-swizzled FlashAttention, GDN Tensor Core scan, KV Q8, parallel `1..8` |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q2_K_XL` | ~9.1 GB | ~10 - 12 GB (+2-4 GB optional chat cache) | 256K (KV INT8) | **91.1** / **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | `3,072/3,072` experts in VRAM, MMQ INT8, Single Mega-Graph |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-IQ3_XXS` | ~10.9 - 11.7 GB | ~13 - 15 GB | 256K (KV INT8) | **74.6** / **98.5 tok/s** | **917 / 1,054 tok/s** | `2,819 - 2,929/3,072` VRAM experts on 12 GB, best quality/GB on 12 GB |
| **Inkling-2-Mini** | `inkling2_loop` | `UD-Q4_K_XL` (12 GB hybrid) | ~17.6 GB | ~19 - 22 GB | 256K (elastic KV) | **37.1** / **79.7 tok/s** | **403 / 584 tok/s** | `1,970` (Lossless) / `2,202` (Turbo v2) VRAM experts on 12 GB, zero slowdown from 32K to 262K |
| **LFM2 / LFM2-MoE** | `lfm2` / `lfm2moe` | `Q8_0` / `Q4_K` / `Q5_K` | Variable | File size + ~2 GB | 128K | Pending | Pending | Native CUDA runtime |
| **Mistral-Multimodal-Embed-1B** | `mistral_contrastive` | Native GGUF | ~0.7 - 1.3 GB | ~1.5 - 2.5 GB | - | 1024-d embeddings | - | Text, image, and video via `/v1/embeddings` |

## Ternary-Bonsai (`qwen35`) Parallel Serving

Measured live on **RTX 3060 12 GB** with `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` (`--spec 4 --kv q8 --prefill 1024`), isolated per-slot KV + SSM + conv pools and per-slot CUDA Graphs (`g_verify`, `g_rest`):

| Configuration | Active Slots | Per-Slot Context | Aggregate Decode | Per-Slot Decode | Free VRAM | Greedy Parity vs Solo | Cancellation (`BSTOP`) |
|---|---|---|---|---|---|---|---|
| Solo default (`--batch 1`) | 1 | 32,768 | **72 - 135 tok/s** | **72 - 135 tok/s** | ~3.0 GB | Reference (100%) | Instant |
| **Parallel 2x (`--batch 2`)** | 2 concurrent | 16,384 / slot | **95.5 tok/s** | **47.8 tok/s** | **2,057 MiB** | **96 / 96 bit-exact** (both slots) | Slot 0 cancelled (`reused=26`), slot 1 finished cleanly |
| **Parallel 4x (`--batch 4`)** | 4 concurrent | 8,192 / slot | **92.0 tok/s** | **23.0 tok/s** | **1,574 MiB** | **96 / 96 bit-exact** (all slots) | Independent per slot |
| Parallel 2x high-ctx (`--batch 2`) | 2 concurrent | 32,768 / slot | **95.5 tok/s** | **47.8 tok/s** | 957 MiB | **96 / 96 bit-exact** | Auto-capped to `2x16K` on 12 GB for WDDM headroom |

Automatic VRAM-safe per-slot context caps (`qwen35_ctx_limit`):
- **12 GB GPU (e.g., RTX 3060)**: `1x32K`, `2x16K`, `4x8K`, `8x4K`.
- **16 GB GPU (e.g., RTX 5060 Ti 16 GB)**: `1x131K` (default 64K), `2x64K`, `4x32K`, `8x16K`.

## Turbo Mode v2 (Opt-In) vs Turbo v1 vs 100% Lossless

LITOR's default mode (`turbo=False`) is **100% lossless** (no expert pruning and no GGUF weight requantization). Enabling the **Turbo Mode** checkbox in LITOR Studio (or `--turbo` in `LITOR.bat` / `turbo: true` in `POST /api/runtime`) activates **Turbo Mode v2** on Inkling MoE models:
- **Layer-aware routing thresholds**: `--expert-min 0.085` on outer layers (`blk.0..5, 18..23`) while keeping the 3x-looped core (`blk.6..17`, 36 of 48 visits) gentler at `LITOR_INK_CORE_MIN=0.075`, guarded by cumulative mass cap `LITOR_INK_ROUTE_MASS=0.45` and top-2 protection.
- **Exact L2-RMS-preserving weight renormalization (`LITOR_INK_EXPERT_RENORM=2`)**: restores residual variance (`sqrt(sum(s_all^2) / sum(s_kept^2))`) in both `route_token` and outer cold-pull pruning without the residual overshoot that causes loops under naive L1 renormalization.
- **Prefill zero-weight skipping**: `sort_kernel`, `mmq_gather`, `situ_quantize`, `situ_f16`, and `sum_kernel` skip pruned experts before gather/quant/MMQ GEMM, directly boosting 2K+ prefill `tok/s`.
- **Outer cold throttling + NVFP4 compaction**: `LITOR_INK_COLD_MIN=0.14`, `LITOR_INK_COLD_CAP=1`, `LITOR_INK_COLD_MASS=0.30` (outer layers only), `LITOR_INK_EXP_NVFP4=1` (`Q8_0 -> NVFP4` on `blk.20..23`), and `--attn-quant q4_k` (advanced CLI flag `--attn-quant smart` is also available to preserve `attn_k/v/rel` in `Q6_K`).
- On `qwen35` (Ternary-Bonsai), Turbo Mode only raises `--spec 4` -> `--spec 5`, remaining **100% lossless**.

Measured on **RTX 3060 12 GB** (teacher-forced exact top-16 KLD & Top-1 agreement over 889 mixed code/math/Spanish tokens + 2K 4-needle recall + real code/prose decode):

| Model (`Inkling-2-Mini`) | Mode | VRAM Experts | Decode (`tok/s`) | Prefill 2K (`tok/s`) | KLD vs Lossless | Top-1 Match | Recall 2K | Loops |
|---|---|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` (12 GB hybrid) | **Lossless** (default) | 1,970 / 3,072 | 37.1 tok/s | 402.5 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-Q4_K_XL` (12 GB hybrid) | Turbo v1 (previous) | 2,202 / 3,072 | 69.3 tok/s | 534.8 - 566.4 tok/s | `0.02641` | 94.3% | 4/4 | 0% |
| `UD-Q4_K_XL` (12 GB hybrid) | **Turbo v2** | 2,202 / 3,072 | **79.7 tok/s** (**+15% vs v1**, **2.15x**) | **583.8 tok/s** (**+9.2% vs v1**, **+45%**) | **`0.02568`** | **95.2%** | **4/4** | **0%** |
| `UD-IQ3_XXS` | **Lossless** (default) | 2,819 / 3,072 | 74.6 tok/s | 916.7 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-IQ3_XXS` | Turbo v1 (previous) | 2,929 / 3,072 | 97.0 tok/s | 1,040.7 tok/s | `0.02681` | 95.5% | 4/4 | 0% |
| `UD-IQ3_XXS` | **Turbo v2** | 2,929 / 3,072 | **98.5 tok/s** (**+32%**) | **1,054.0 tok/s** (**+15%**) | **`0.02544`** (**-5.1%**) | 95.3% | **4/4** | **0%** |
| `UD-Q2_K_XL` | **Lossless** (default) | 3,072 / 3,072 | 91.1 tok/s | 1,387.7 tok/s | `0.00000` | 100.0% | 4/4 | 0% |
| `UD-Q2_K_XL` | Turbo v1 (previous) | 3,072 / 3,072 | 114.2 tok/s | 1,258.7 - 1,467.4 tok/s | `0.02412` | 93.5% | 4/4 | 0% |
| `UD-Q2_K_XL` | **Turbo v2** | 3,072 / 3,072 | **114.8 - 115.5 tok/s** (**+26%**) | **1,474.7 tok/s** (**+17.2% vs old v1**) | `0.02888` (`0.02370` w/ `smart`) | **93.8%** | **4/4** | **0%** |

## True Lossless Fidelity Audit (FP32 Reference & Sampler)

Measured on **RTX 3060 12 GB** directly against `--experts ref` (FP32 reference experts) and full-vocab logits. Switching LITOR's lossless defaults to **Q8 KV cache** (both full and SWA), **2-bit / 4096 head proxy** (`0/20` top-20 misses across 21 consecutive decode steps vs `6-7/20` and `28-31/64` under 1-bit), exact **FP32 cuBLAS accumulation** (`LITOR_INK_GEMM16=0`), exact **FP16 router & loop controllers** (`ROUTER8=0, CTRL8=0`), deterministic **Gumbel-Max `top_k=0` sampling** across all 4,096 candidates (and full-vocab fallback), and official Unsloth `inkling2_loop` sampling (`temperature=1.0, top_p=1.0, top_k=0`) delivered massive fidelity gains with near-zero VRAM or speed cost up to 262K:

| Model (`Inkling-2-Mini`) | Previous Default (Q4 KV + 1b Head) | **New True Lossless (Q8 KV + 2b/4096 Head)** | KLD Reduction | Top-1 vs FP32 Ref | Top-20 Head Misses (21 steps) | Decode 32K - 262K |
|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` | `KLD 0.10387` (FP32) / `0.04453` (287t) | **`KLD 0.00527`** (FP32) / **`0.00587`** (287t) | **19.7x** / **7.6x** | **100.0%** (was 91.7%) | **0 / 420** (0/1,344 top-64) | 33.9 - 37.2 tok/s (`72.0 - 75.4` Turbo v2) |
| `UD-IQ3_XXS` | `KLD 0.06745` (FP32) / `0.05036` (287t) | **`KLD 0.00880`** (FP32) / **`0.01204`** (287t) | **7.7x** / **4.2x** | **100.0%** (was 87.5%) | **0 / 420** (1/1,344 top-64) | 71.6 - 73.9 tok/s (`96.4 - 96.8` Turbo v2) |
| `UD-Q2_K_XL` | `KLD 0.05780` (FP32) / `0.03562` (287t) | **`KLD 0.01942`** (FP32) / **`0.00686`** (287t) | **3.0x** / **5.2x** | 87.5% / **94.8%** (287t) | **0 / 420** (1/1,344 top-64) | 91.3 - 91.5 tok/s (`114.6 - 115.0` Turbo v2) |

## Engine Comparison on Inkling-2-Mini (RTX 3060 12 GB)

Measured on the same **RTX 3060 12 GB** (PCIe 3.0 x16, DDR4 system memory).

> **Quantization parity note:** the Maya v1.1.75 comparison uses the exact **same `UD-Q4_K_XL.gguf` file** (~17.6 GB, hybrid VRAM+RAM on 12 GB) on both engines, showing both LITOR **100% Lossless** (default) and **Turbo Mode v2** (opt-in). `UD-Q2_K_XL` (~9.1 GB, 100% resident in 12 GB VRAM) is included as reference.

### Decode & Prefill (CLI / Synthetic Benchmark)

| Engine | File | VRAM Experts | Decode (short) | Decode (2K) | Decode (20K) | Prefill 2K | Prefill 20K | Context |
|---|---|---|---|---|---|---|---|---|
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Turbo v2) | 3,072 / 3,072 | **115.5 tok/s** | **110.5 tok/s** | **92.0 tok/s** | **1,475 tok/s** | **1,240+ tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q2_K_XL.gguf` (Lossless) | 3,072 / 3,072 | **91.1 tok/s** | **88.9 tok/s** | 77.2 tok/s | **1,388 tok/s** | **1,168 tok/s** | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Turbo v2) | 2,929 / 3,072 | **98.5 tok/s** | **95.0 tok/s** | - | **1,054 - 1,150 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-IQ3_XXS.gguf` (Lossless) | 2,819 / 3,072 | **74.6 tok/s** | **76.4 tok/s** | - | **917 - 1,098 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Turbo v2) | 2,202 / 3,072 | **79.7 tok/s** | **82.0+ tok/s** | - | **584 tok/s** | - | **262,144** |
| **LITOR (`litor-engine`)** | `UD-Q4_K_XL.gguf` (Lossless) | 1,970 / 3,072 | **37.1 tok/s** | **51.0 tok/s** | - | **403 tok/s** | - | **262,144** |
| Strata upstream 0.1.65 | `SQ-10.strata` | 3,072 / 3,072 | 33.3 tok/s | 31.5 tok/s | 27.4 tok/s | 532 tok/s | 305 tok/s | ~30K (auto) |
| Strata upstream 0.1.66 | `SQ-10.strata` (with DSpark) | 2,710 / 3,072 | 34.4 tok/s | - | - | 214.9 tok/s | - | 32,768 |
| Strata upstream 0.1.66 | `UD-Q2_K_XL.gguf` (`--draft off`) | 1,246 / 3,072 | 12.5 tok/s | - | - | 29.9 tok/s | - | 32,768 |
| Strata upstream 0.1.71 | `SQv2-20` (hybrid RAM+VRAM) | 1,213 / 3,072 | 25.9 tok/s | - | 10.0 tok/s (16K) | 360 tok/s (4K) | 344 tok/s (16K) | 60K (3.8 dec) |

### Real-Task Decode: Same `UD-Q4_K_XL` File vs Maya v1.1.75 (Greedy 900 Tokens)

| Scenario | **LITOR (`UD-Q4_K_XL`, Turbo v2)** | **LITOR (`UD-Q4_K_XL`, Lossless)** | Maya v1.1.75 (`UD-Q4_K_XL`, no drafter) | Maya v1.1.75 (`UD-Q4_K_XL`, with drafter) | Ref. LITOR (`UD-Q2_K_XL`, 100% VRAM) |
|---|---|---|---|---|---|
| New code (ctx 32K) | **78.0 - 80.9 tok/s** | 35.0 tok/s | 35.1 tok/s | 23.6 tok/s | 110.7 tok/s |
| Prose (ctx 32K) | **79.7 - 83.5 tok/s** | 39.7 tok/s | 23.9 tok/s | 9.7 tok/s | 110.5 tok/s |
| File edit (ctx 32K) | **78.5+ tok/s** | 35.7 tok/s | 33.9 tok/s | 22.0 tok/s | 105.0 tok/s |
| New code (ctx 262K) | **77.8+ tok/s** | 34.9 tok/s | 34.4 tok/s | 21.6 tok/s | 109.9 tok/s |
| Prose (ctx 262K) | **79.5+ tok/s** | 39.5 tok/s | 24.0 tok/s | 9.3 tok/s | 109.9 tok/s |
| File edit (ctx 262K) | **78.0+ tok/s** | 35.4 tok/s | 33.8 tok/s | 18.6 tok/s | 104.6 tok/s |
| **Average (`UD-Q4_K_XL`)** | **~79.7 tok/s** (**2.58x** Maya) | **36.7 tok/s** (**+19%** Maya) | 30.9 tok/s | 17.5 tok/s | 108.4 tok/s |

## Estimated GPU Projections (RTX 5060 Ti 16 GB & GTX 1070 8 GB)

> **Methodology note:** rows marked **Measured** come from real runs on physical GPUs; rows marked **Estimated** are analytical roofline projections calibrated against our RTX 3060 12 GB (360 GB/s, PCIe 3.0 x16, `sm_86`) and GTX 1070 8 GB (256 GB/s, `sm_61`) measurements, factoring GDDR7 bandwidth (448 GB/s on RTX 5060 Ti 16 GB, `sm_120`), 32 MB L2 cache, 16 GB VRAM capacity (+4 GB resident experts), and Blackwell Tensor Core prefill throughput.

| GPU | Model | Experts / VRAM | Decode Lossless | Decode Turbo v2 | Prefill 2K | Type |
|---|---|---|---|---|---|---|
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Ternary-Bonsai-2.5-27B` (`1x64K` / `2x64K` / `4x32K`) | 100% VRAM (~5.6 GB free) | ~165 - 185 tok/s (greedy) / ~95 - 130 chat | ~170 - 190 tok/s (`--spec 5`) | ~2,500 - 3,200 tok/s | Estimated |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | ~125 - 140 tok/s | ~155 - 170 tok/s | ~2,400 - 2,800 tok/s | Estimated |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 3,072 / 3,072 (100% VRAM) | ~100 - 115 tok/s | ~130 - 145 tok/s | ~2,000 - 2,400 tok/s | Estimated |
| **RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | ~2,850 - 2,950 / 3,072 (~94% VRAM) | ~75 - 95 tok/s | ~110 - 130 tok/s | ~1,200 - 1,550 tok/s | Estimated |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (256K) | 1,970 / 2,202 of 3,072 | **37.1 tok/s** | **79.7 tok/s** | **403 / 584 tok/s** | **Measured** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (256K) | 2,819 / 2,929 of 3,072 | **74.6 tok/s** | **98.5 tok/s** | **917 / 1,054 tok/s** | **Measured** |
| **RTX 3060 12 GB** (`sm_86`, 360 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (256K) | 3,072 / 3,072 (100% VRAM) | **91.1 tok/s** | **114.8 - 115.5 tok/s** | **1,388 / 1,475 tok/s** | **Measured** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q2_K_XL` (172K) | Partial + elastic KV | **42.7 tok/s** | **50.9 tok/s** (CLI) / **35 - 44** (srv) | **124 tok/s** | **Measured** |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-IQ3_XXS` (64K) | ~1,650 / 3,072 (~54% VRAM) | ~20 - 28 tok/s | ~38 - 48 tok/s | ~90 - 115 tok/s | Estimated |
| **GTX 1070 8 GB** (`sm_61`, 256 GB/s) | `Inkling-2-Mini-UD-Q4_K_XL` (32K) | ~1,050 / 3,072 (~34% VRAM) | ~10 - 15 tok/s | ~22 - 32 tok/s | ~50 - 70 tok/s | Estimated |

## Context Scaling & RAM Session Cache (RTX 3060 12 GB)

### Real Traffic Through LITOR Server (`Inkling-2-Mini-UD-Q2_K_XL`, ctx 262K)

| Request | Prompt Read | Decode |
|---|---|---|
| Chat A (3,508-token prompt) | 3,508 tok in 3.38 s (~1,038 tok/s) | **105.8 tok/s** |
| Chat B (29-token prompt) | 29 tok in 0.30 s | **115.4 tok/s** |
| Back to Chat A (restored from RAM) | 22 new tok in 0.37 s | **105.9 tok/s** |
| Thinking enabled (`17 x 23`) | - | **115.8 tok/s** |
| Vision (`mmproj-F16` + image) | 234 tok in 0.58 s | **112.6 tok/s** |
| Long context (64K active, KV INT8 in VRAM) | - | **~75 tok/s** |

### Heavy Long-Context Scaling (65K / 130K / 259K Full Active Context, RTX 3060 12 GB)

Measured with real repository code corpora and an embedded audit needle (`ALPHA-7942-DELTA`) across full active contexts (WDDM-aware elastic VRAM guard + 2-pass coalesced `kv_q8t` + optional `Q4 Full + Q8 SWA` KV mode):

| Model (`Inkling-2-Mini`) | Active Context | KV / Mode | VRAM Experts | Prefill (`tok/s`) | Decode (`tok/s`) | Needle | 65K PF / DEC KLD vs Legacy Q8 |
|---|---|---|---|---|---|---|---|
| `UD-Q2_K_XL` | **65,000** | `Q8 Lossless` | 2,872 / 3,072 | **1,262.0 tok/s** (+4.8%) | **66.30 tok/s** (+10.8%) | **OK** | **`0.00000` / `0.00306`** |
| `UD-Q2_K_XL` | **130,000** | `Q8 Lossless` | 2,393 / 3,072 | **962.5 tok/s** (+6.7%) | **48.40 tok/s** (+26.2%) | **OK** | - |
| `UD-Q2_K_XL` | **259,000** | `Q8 Lossless` | 1,570 / 3,072 | **583.7 tok/s** (zero stall) | **26.62 tok/s** | **OK** | - |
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

### Parked Conversation RAM Cache (`--conversation-cache-mib 4096`)

Alternating between Chat A (~2K tokens) and Chat B (~2K tokens) with full greedy parity:

| Turn | Without Cache (Full Re-read) | With RAM Cache |
|---|---|---|
| A2 (after B1) | 1,971 tok read - 2.19 s | 9 new tok (1,962 restored) - **0.45 s** |
| B2 (after A2) | 2,032 tok read - 2.21 s | 9 new tok - **0.45 s** |
| A3 (after B2) | 2,003 tok read - 2.20 s | 9 new tok - **0.45 s** |

## GTX 1070 8 GB (Pascal `sm_61`) Performance

Tested with `Inkling-2-Mini-UD-Q2_K_XL.gguf`, context **172,032**:

| Scenario | Measured Speed | Notes |
|---|---|---|
| CLI decode (34-tok prompt, 128 tok) | **50.9 tok/s** | 42.7 tok/s lossless |
| CLI decode (2,000-tok prompt, 128 tok) | **40.4 tok/s** | 34.1 tok/s lossless |
| CLI prefill (2,000 tokens) | **124 tok/s** | Pascal `sm_61` |
| LITOR Server + vision reader loaded | **35 - 44 tok/s** | ~800 MiB reserved for `litor-vision` |
| Restore parked chat from RAM | **0.14 - 0.56 s** | Zero history re-read |

### Parity Against `llama.cpp` (5 Prompts x 24 Tokens = 120 Tokens, GTX 1070)

| Configuration | Identical Greedy Tokens | Mean Top-k KL |
|---|---|---|
| Base `litor-engine` (lossless) | **120 / 120** | `0.00058` |
| `--expert-min 0.075` | 116 / 120 | `0.00211` |
| `--attn-quant q4_k --expert-min 0.075` | **120 / 120** | `0.00416` |

## Quality per GB (KLD vs SQ-20 Reference)

Evaluated with `--kld-eval` against `SQ-20` reference logits over 2,728 positions (code: 830, English: 949, Spanish: 949). Lower KLD means closer to the lossless reference; `Top-1` measures exact match of the most probable token.

| File | Size | KLD code / en / es | Mean KLD | Top-1 code / en / es |
|---|---|---|---|---|
| **Unsloth `UD-IQ3_XXS`** (supported by LITOR) | 11.66 GB | 0.0249 / 0.0256 / 0.0319 | **0.0275** | 95.9% / 94.2% / 91.8% |
| GSQ-RCO `IQ3_S` | 11.43 GB | 0.0233 / 0.0354 / 0.0578 | 0.0388 | 95.9% / 90.8% / 87.9% |
| **Unsloth `UD-Q2_K_XL`** (recommended 12 GB) | 9.14 GB | 0.0417 / 0.0588 / 0.0752 | **0.0586** | 93.0% / 91.4% / 86.6% |
| GSQ-RCO `Q2_K_XL` | 9.79 GB | 0.0468 / 0.0676 / 0.1184 | 0.0776 | 94.3% / 89.8% / 85.6% |
| `SQ-20` (reference) | 19.37 GB | 0 / 0 / 0 | 0 | 100% |

## Test Environment & Notes

- **Reference hardware & estimated RAM requirements:**
  - NVIDIA GeForce RTX 3060 12 GB (Ampere `sm_86`, PCIe 3.0 x16, DDR4 system memory), Windows, CUDA 12.9, MSVC 2022.
  - NVIDIA GeForce GTX 1070 8 GB (Pascal `sm_61`, DDR4 system memory), Windows, CUDA 12.9, MSVC 2022.
  - **Estimated system RAM per model**: 16 GB system RAM is sufficient for `Ternary-Bonsai-2.5-27B` (~9 - 11 GB), `Inkling-2-Mini-UD-Q2_K_XL` (~10 - 12 GB), and `UD-IQ3_XXS` (~13 - 15 GB); 32 GB system RAM is recommended for hybrid `UD-Q4_K_XL` on 12 GB GPUs (~19 - 22 GB resident/mapped footprint plus optional 4 GB parked chat cache).
- **Updates:** tables for **LFM2 / LFM2-MoE** and additional **Ternary-Bonsai (`qwen35`)** variants will expand with upcoming releases.
