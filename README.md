<a id="top"></a>

<p align="center">
  <a href="https://github.com/garciarsdiego/capylabs-strata">
    <img src="docs/assets/capylabs/capylabs-banner.jpg" alt="CapyLabs Strata Banner" width="100%" />
  </a>
</p>

# CapyLabs Strata (`garciarsdiego/capylabs-strata`) — 3-Architecture Engineering Fork (`2× RTX 5060 Ti sm_120a` + `RTX 3060 6 GB sm_86` + `GTX 1060 6 GB sm_61`, v1 → v5.2)

[![Lab](https://img.shields.io/badge/lab-CapyLabs-10b981)](https://github.com/garciarsdiego/capylabs-strata)
[![Version](https://img.shields.io/badge/release-v5.2--upstream--port-0ab887)](docs/UPSTREAM_V52_PORT_BENCHMARKS.md#english)
[![Desktop GPU](https://img.shields.io/badge/Desktop-2x%20RTX%205060%20Ti%20sm__120a-3b82f6)](docs/DESKTOP_SM120_V5_BENCHMARKS.md#english)
[![Laptop Ampere](https://img.shields.io/badge/Laptop-RTX%203060%206GB%20sm__86-76b900)](docs/RTX3060_6GB_BENCHMARKS.md#english)
[![Laptop Pascal](https://img.shields.io/badge/Pascal-GTX%201060%206GB%20sm__61-f59e0b)](#en-pascal-results)
[![Adaptive Looped](https://img.shields.io/badge/Qwen4-Adaptive--Looped%20v3-8b5cf6)](docs/DESKTOP_SM120_V5_BENCHMARKS.md#en-looped)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

> **Language / Idioma:** [**🇺🇸 English (below)**](#english) · [**🇧🇷 Ir para Português (PT-BR)**](#portugues)

### Navigation Menu / Menu de Navegação

| # | 🇺🇸 English Section | 🇧🇷 Equivalente em Português |
| :-: | :--- | :--- |
| 1 | [Real-World Results (2× RTX 5060 Ti · RTX 3060 6 GB · GTX 1060 6 GB)](#en-results) | [Resultados Reais (2× RTX 5060 Ti · RTX 3060 6 GB · GTX 1060 6 GB)](#pt-resultados) |
| 2 | [Key Engineering Evolution (v1 → v5.2)](#en-evolution) | [Principais Evoluções do Fork (v1 → v5.2)](#pt-evolucao) |
| 3 | [How to Build (Windows + CUDA 13.3 / 12.9)](#en-build) | [Como Compilar (Windows + CUDA 13.3 / 12.9)](#pt-compilar) |
| 4 | [Running the OpenAI / Anthropic API & Session Logger](#en-api) | [Como Subir a API OpenAI / Anthropic e Log de Sessão](#pt-api) |
| 5 | [Repository Branches & Tags](#en-branches) | [Branches e Tags do Repositório](#pt-branches) |
| 6 | [AI Engineering Effort, Tokens & API Cost (`v1 → v5.1`)](#en-cost) | [Esforço de Engenharia IA, Tokens e Custo API (`v1 → v5.1`)](#pt-custo) |
| 7 | [Credits & License](#en-credits) | [Créditos e Licença](#pt-creditos) |
| — | [v5.2 Upstream Port Report (EN/PT)](docs/UPSTREAM_V52_PORT_BENCHMARKS.md#english) · [v5 Desktop 2×5060 Ti Report (EN/PT)](docs/DESKTOP_SM120_V5_BENCHMARKS.md#english) · [v4 Laptop 6 GB Report (EN/PT)](docs/RTX3060_6GB_BENCHMARKS.md#english) · [Interactive Dashboard](docs/benchmark_dashboard.html) | [Relatório Port v5.2 (PT-BR)](docs/UPSTREAM_V52_PORT_BENCHMARKS.md#portugues) · [Relatório Desktop v5 (PT-BR)](docs/DESKTOP_SM120_V5_BENCHMARKS.md#portugues) · [Relatório Notebook v4 (PT-BR)](docs/RTX3060_6GB_BENCHMARKS.md#portugues) · [README Original (Upstream)](docs/UPSTREAM_README.md) |

---

<a id="english"></a>
# 🇺🇸 English

> **CapyLabs** engineering fork (**[`garciarsdiego/capylabs-strata`](https://github.com/garciarsdiego/capylabs-strata)**) of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (now **v5.2**, selectively ported from `Niko1221/Strata @ 7db50583b` on top of `v5.1-3gpu-lab`) running **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`, `UD-Q4_K_XL`, and custom `Q4_K_M-imatrix` fine-tunes) + 20B Engram + DFlash 2 + Adaptive-Looped Qwen4 v3** at up to **128K context** across **three dedicated Windows 11 single-arch builds** (plus dual-arch `strata.exe`):
> - **Desktop (`strata-sm120.exe`, `52.36 MiB`, pure `sm_120a` + Zen 5 AVX-512/BF16):** **2× RTX 5060 Ti 16 GB** (PP2 `K=20`, 100% 10,240/10,240 VRAM experts, **261.6 tok/s** Python / **5,606.9 tok/s** 38.6K prefill `+11.8%` via `K8V4_TC`, **16 MiB** dynamic L2 persist, native **Adaptive-Looped v3 + `commit_p1`**, persistent streaming `--session-log`).
> - **Ampere Laptop (`strata-rtx3060.exe`, `46.03 MiB`, pure `sm_86`, 0 runtime cuBLAS):** **RTX 3060 Laptop 6 GB** + Intel i7-11800H (Tiger Lake AVX-512) + 64 GB DDR4 (**85.6–91.4 tok/s** Python / **1,273.2 tok/s** 20K prefill `+7.5%`, **2,961** 128K VRAM slots via `ELASTIC_IX` **`+52 slots / +60 MiB`**, zero-eviction **128K `MFlashKV`**, and **`Adaptive-Looped` v3 fitting inside 6 GB VRAM** at `37.5 tok/s`!).
> - **Pascal Laptop (`strata-gtx1060.exe`, `47.33 MiB`, pure `sm_61` via CUDA 12.9):** **2016 GTX 1060 6 GB** (Predator Helios 300, i7-8750H AVX2, 32 GB DDR4, NVMe, **no Tensor Cores**) — **39.5 tok/s** `think-code` (`38.1 tok/s` Python 512t, `80.5–89.1%` draft acc), **238.2 tok/s** prefill, **2,751** 128K VRAM slots via `ELASTIC_IX` **`+52 slots / +60 MiB`**, and **128K `MFlashKV`** (`209.0 PP · 27.2 dec`, only `19.5–20.0/31.8 GiB` RAM via auto `--ple-io direct`).

---

<a id="en-results"></a>
## 1. Real-World Results (2× RTX 5060 Ti · RTX 3060 6 GB · GTX 1060 6 GB)

[🇧🇷 Ler esta seção em Português](#pt-resultados) · [↑ Top Menu](#top)

![55B at 128K Context Across 3 NVIDIA Generations](docs/assets/capylabs/benchmarks/bench-02-3gpu-matrix.png)

### 1A. Desktop — 2× RTX 5060 Ti 16 GB (`sm_120a`) + Ryzen 9 9950X + 64 GB DDR5 (`v5 / v5.1`, `128K k8v4`, PP2 `K=20`, DFlash 2)

| Scenario (`strata-sm120.exe`, `temp=0`, `reasoning=none`) | v4 Baseline (`strata.exe`) | **v5 / v5.1 Default (`strata-sm120.exe`)** | Key Win / Notes |
| :--- | :---: | :---: | :--- |
| **`qwen4-tunadao` Python LRU+TTL (512t)** | `695.5` PP · `244.6` dec | **`711.2` PP · `261.6` dec** | **+7.0% decode** (`84.19%` draft acc, 10,240/10,240 slots) |
| **`qwen4-tunadao` PT-BR Short (128t)** | `302.6` PP · `170.7` dec | **`338.0` PP · `175.8` dec** | **+3.0% decode** · **+11.7% PP** (exact greedy match) |
| **`qwen4-tunadao` 11.5K Prefill (3×4K)** | `4,083.7` PP · `175.6` dec | **`4,123.6` PP · `169.8` dec** | **+4.2% dec** vs. Arm 2 @ identical 62.8% acc (`Q5_0 PLE_COMPACT`) |
| **Combined VRAM (GPU 0 / GPU 1)** | `14,200 / 13,622 MiB` | **`13,835 / 13,416 MiB`** | **`-571 MiB` saved** (`2,216 / 2,635 MiB` free), **16 MiB L2 persist** (7.1×) |
| **`Qwen4-35B-A3B` (`UD-Q4_K_XL`) + `Adaptive-Looped` v3** | Not supported | **`267.8` (`T=1`) / `148.4` (`adaptive`) / `149.5` (`T=3`)** | **`commit_p1` saves `936 MiB` KV VRAM**; `T=3` passes 4/4 Python asserts |
| **Pure `sm_120a` Binary / CUDA Spills** | `130.8 MiB` / `8` violations | **`51.89 MiB` / `0` violations** *(3,600 kernels)* | **62/62 `sm_120a` ELFs, 0 PTX**, 19 speed switches auto-ON |

### 1B. Ampere Laptop — RTX 3060 Laptop 6 GB (`sm_86`) + i7-11800H + 64 GB DDR4 (`v5.1` live head-to-head vs. `v4`)

![RTX 3060 6 GB Evolution and Windows WDDM VRAM Recovery](docs/assets/capylabs/benchmarks/bench-01-rtx3060-wddm.png)

| Scenario (`strata-rtx3060.exe`, `IQ3_XXS`, `--no-think`) | Upstream (`#9`) | v4 Same-Session Control | **v5.1 Default (`3a3996eaa`)** | `qwen4-bare` 4.1 | `llama.cpp` 6 GB *(doc.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM Expert Slots (`64K / 128K`)** | `0` | `2,902 / 2,895` | **`2,902 / 2,911`** *(MTP: `2,964`)* | `~2,519 – 2,798` | `~0 – 500` *(≤8K)* |
| **PT-BR Short (`38t → 59t`, 64K)** | `5.8 tok/s` | `69.7` PP · `52.8` dec | **`79.1` PP (+13.5%) · `55.7` dec (+5.5%)** | `27.1 – 37.3 tok/s` | `~8 – 15 tok/s` |
| **~1K Prefill (`bench-prefill-630`, 64K)** | `7.6 tok/s` | `626.8` PP · `71.0` dec | **`641.8` PP (+2.4%) · `74.9` dec (+5.5%)** *(peak `701.9`)* | `304.9` PP · `36.2` dec | `~100 – 250` PP |
| **Python Code Decode (512t, DF2)** | `5.8 tok/s` | `91.9` PP · `90.4` dec | **`96.8` PP (+5.3%) · `85.6–91.4` dec** | `31.75 tok/s` | `~8 – 15 tok/s` |
| **128K Context (`MFlashKV`, `1.27 MiB` KV)** | OOM | `653.6` PP · `59.3–65.7` dec | **`614.9` PP · `51.2–60.3` dec** *(0 evictions)* | `34.75 – 37.26 tok/s` | Infeasible on 6 GB |
| **`Adaptive-Looped` v3 in 6 GB (`commit_p1`)** | N/A | N/A | **`2,704` slots · `46.5` (`off`) / `37.5` (`adaptive`, `avg=1.795`)** | N/A | N/A |
| **Pure `sm_86` Binary / Spills / cuBLAS** | `135 MB` | `45.1 MiB` / `0` | **`45.63 MiB` / `0` violations** *(3,574 kernels, 0 runtime cuBLAS)* | `19.5 MB` / `0` | `~55 MB` |

<a id="en-pascal-results"></a>
### 1C. Pascal Laptop (2016 GPU!) — GTX 1060 6 GB (`sm_61`) + i7-8750H (AVX2) + 32 GB DDR4 + NVMe (`v5.1`)

Running `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS`) + 20B Engram + DFlash 2 + `MFlashKV` on a **2016 Pascal GPU with zero Tensor Cores** via `strata-gtx1060.exe` (`47.12 MiB`, `60/60 sm_61` ELFs compiled with CUDA 12.9) and zero manual env vars (`run-laptop-6gb-api.ps1` auto-enables `--ple-io direct`, `ConvCache=2048 MiB`, and `Pascal auto-MFlashKV`):

| Scenario (`strata-gtx1060.exe`, `IQ3_XXS`, `--ple-io direct` NVMe) | Context / KV | VRAM Slots | PP (`tok/s`) | Decode (`tok/s`) | Draft Acc | VRAM / System RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PT-BR Short (GPU / RAM-SSD)** | `64K` `q4_0_ram` | `2,734 – 2,736` | `55.3 – 57.6` | **`25.4 – 26.5`** | `38.8 – 45.0%` | `5,787 MiB` / `19.7 / 31.8 GiB` |
| **~1K Prefill (`bench-prefill-630`, 1,038t)** | `64K` `q4_0_ram` | `2,734 – 2,736` | **`215.2 – 238.2`** | **`30.5 – 31.1`** | `65.4 – 67.5%` | `5,901 MiB` / `19.7 / 31.8 GiB` |
| **Python LRU+TTL (512t, DF2)** | `64K` `q4_0_ram` | `2,734 – 2,736` | `54.9 – 55.1` | **`37.6 – 38.1`** | **`80.0 – 80.5%`** | `5,901 MiB` / `19.7 / 31.8 GiB` |
| **128K Long Context (`MFlashKV`)** | **`128K`** `q4_0_ram` | **`2,702`** | **`202.2`** | **`22.5 – 23.2`** | **`69.6%`** | `5,901 MiB` / `19.5 / 31.8 GiB` |

*(Out-of-the-box **`38.1 tok/s`** on a 2016 GTX 1060 6 GB with 12.1 GiB of free RAM remaining out of 32 GB!)*

### 1D. v5.2 Selective Upstream Port Highlights (`Niko1221/Strata @ 7db50583b` — Live 3-GPU A/B)

![Strata v5.2 Selective Anti-Zebra Port A/B Gains](docs/assets/capylabs/benchmarks/bench-03-v52-ab-gains.png)

| Host / GPU | Mode / Scenario | v5.1 Baseline | **v5.2 Ported (`feat/upstream-cherry-v5.2`)** | Delta / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Desktop 2× RTX 5060 Ti** | `prefill11k` / `prefill38k` (`qwen4-tunadao`, `k8v4`) | `3,980.0` / `5,014.3` PP | **`4,265.5` (+7.2%) / `5,606.9` (+11.8%) PP** (`146.1` dec) | `STRATA_QSA_K8V4_TC=1` (default ON `sm_80+`), identical greedy text |
| **RTX 3060 6 GB (`nb-3060`)** | `64K k8v4` `long20k` (`20,361t`) | `2,901` slots · `1,184.0` PP | **`2,918` (+17) slots · `1,273.2` (+7.5%) PP** | `ELASTIC_IX + K8V4_TC` default ON; 100% lossless |
| **RTX 3060 6 GB (`nb-3060`)** | `128K MFlashKV` (`bench630` / `long20k`) | `2,909` slots · `48.2` / `53.1` dec | **`2,961` (+52, +60 MiB) · `54.4` (+12.9%) / `57.9` (+9.0%) dec** | `STRATA_Q4_ELASTIC_IX=1` (default ON), `bench630` PP `638.9` (+11.5%) |
| **GTX 1060 6 GB (`nb-1060`)** | `128K MFlashKV` (`bench630` / `think-code`) | `2,699–2,701` slots · `26.4` dec | **`2,751` (+52, +60 MiB) · `27.2` (+3.0%) dec** | `EMPTY-0229` (`think-code` **`39.5 dec`** on 1060, `62.5` on 3060, `244.6` on 5060 Ti) |

- **v5.2 selective upstream port report (all 3-GPU A/B tables, default/opt-in flags & anti-zebra exclusions):** [docs/UPSTREAM_V52_PORT_BENCHMARKS.md](docs/UPSTREAM_V52_PORT_BENCHMARKS.md#english)
- **v5 Desktop 2× RTX 5060 Ti full report (PP2 vs. EP2, Adaptive-Looped v3, zero-spill audit, streaming `--session-log`):** [docs/DESKTOP_SM120_V5_BENCHMARKS.md](docs/DESKTOP_SM120_V5_BENCHMARKS.md#english)
- **v1→v4 Laptop RTX 3060 6 GB full report & comparisons vs. `qwen4-bare` & public engines:** [docs/RTX3060_6GB_BENCHMARKS.md](docs/RTX3060_6GB_BENCHMARKS.md#english)
- **Interactive HTML dashboard:** [docs/benchmark_dashboard.html](docs/benchmark_dashboard.html) · **Upstream README:** [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

---

<a id="en-evolution"></a>
## 2. Key Engineering Evolution (v1 → v5.2)

[🇧🇷 Ler esta seção em Português](#pt-evolucao) · [↑ Top Menu](#top)

### v5.2 — *Selective Upstream Port from `Niko1221/Strata @ 7db50583b`* (`feat/upstream-cherry-v5.2`)
- **235 upstream commits audited (`7f7dda380..7db50583b`), ~220+ anti-zebra skipped:** Kept `.strata`/`q4lite`-only kernels (`SpecMoEOff++`, `MoRE`, `Q4S`), `1.125*2^e` bucket graphs, Ward clustering (`512 B` spill), `UniEP`/`SPLIT_DFLASH2`, and dead cache-bridge code out of our GGUF + DFlash 2 + `MFlashKV` stack.
- **P0 Reliability Fixes (Always ON):** `EMPTY-0229` `_quoted_think_end` fence-state fix (`terminal/serve/frontend.py`, verified across all 3 GPUs), Web Monitor 1-token decode guards + About `NaN` fix (`app.js`), Windows `WinError 32` retry + `/health` dead-engine check (`runtime.py`/`runner.py`), and DFlash 2 OOM narrow-window retry re-staging `ver.set_draft_probs(dprob.data(), T - 1)` so `STRATA_VERIFY_TRUNC_TAU` stays intact (`generate.cpp`).
- **Promoted Default ON (after 3-GPU A/B validation):** `STRATA_Q4_ELASTIC_IX` (VMM `ElasticPool` `kvg.ix_only` stacked with `FP16 idx_pooled` + `+64` tail-block guard for both `--kv-grow` and `MFlashKV`, reclaiming **+52 slots / +60 MiB VRAM** at 128K on RTX 3060 & GTX 1060 and **+17 slots** at 64K `k8v4` on RTX 3060; opt-out `=0`) and `STRATA_QSA_K8V4_TC` (`m16n8k32` IMMA `k8v4` prompt attention on `sm_80+`, **+7.2% / +11.8%** PP on 2× RTX 5060 Ti and **+7.5%** PP on RTX 3060, `0` spills, cleanly skipped on `sm_61`; opt-out `=0` or `STRATA_EXACT=1`).
- **Kept Opt-In OFF:** `STRATA_QSA_LSA_SCAN=1` (`MIN_TOK=65536`, `FP16` template + `SORT_OUT=true` + `sm_61` FP32 fallback, 12/12 parity; slower <64K), `STRATA_QSA_VERIFY_SHARE=1` (0-spill `M=2..9`, regressed <32K decode on 3060), and `--prefill-yield-tokens N` / `STRATA_PREFILL_YIELD_TOKENS` (`0%` single-stream overhead, cuts `--serve --batch >= 2` p99 ITL).
- **Gates:** `cpu-check-native` **241/241 PASS**, Python `unittest` **45/45 PASS** + `node --check app.js`, `check_cuda_spills.py` **0 violations** across all 3 CUDA 13.3 presets, `qsa_parity` **0 fail** (`12/12` LSA on both `sm_120a` & `sm_61`), `ple_q5_dequant_test` OK, `loop_v3_parity_test` **228/228 OK**.

### v5.1 — *3-GPU Lab Validation: Zero-Regression `sm_86` + First-Class Pascal GTX 1060 (`sm_61`)* (`feat/qwen4-v5.1-3060-1060` → `main`)
- **Eliminated all v5→`sm_86` regressions measured live on RTX 3060 6 GB (`nb-3060`):** restored HIP-only default for `STRATA_PIN_BY_NEED` (`+14%` PP / `+6.7%` dec on 64 GB WDDM), capped register-resident `block_scores_rows_kernel` to `nq <= 4` on `< sm_120` (keeping `nq <= 8` on Blackwell while restoring 44-REG `block_scores_multi_kernel` for `T=5..8` on `sm_86`/`sm_61`), fast sequential `memcpy` path in `PleTable::gather_raw_compact` when PLE is RAM-resident (skipping 14-thread dedup overhead in RAM while keeping dedup for NVMe `--ple-io direct`), and flat `#pragma unroll` `gdn_tc.cuh` on `< sm_120`. Result: v5.1 beat v4 head-to-head (`+13.5%` short PP, `+5.5%` bench630 decode) AND ran **`Adaptive-Looped` v3 (`commit_p1`) inside 6 GB VRAM (`2,704` slots, `37.5 tok/s`)**!
- **First-Class Pascal `sm_61` (GTX 1060 6 GB) Support:** added dedicated `sm_61` tuning bundle + `adapt_fetch_default_card` + `<= 6.5 GiB` `STRATA_MTP_SHORTLIST_SHARED=1` in `nv_defaults.cpp`, new `windows-sm61-only` CMake preset (`61-real`, `STRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.9 → `47.12 MiB` `strata-gtx1060.exe`, 60/60 `sm_61` ELFs), and upgraded `run-laptop-6gb-api.ps1` with auto-selection (`8.6`/`6.1`/`12.x`), RAM-aware `--ple-io direct` + `ConvCache=2048 MiB` on ≤40 GB hosts, `Pascal auto-MFlashKV`, `-LoopSidecar`/`-LoopMode`, and `-LogSession`.

### v5 — *Blackwell `sm_120` Desktop + 2× GPU PP2 + Adaptive-Looped Qwen4 v3* (`feat/qwen4-sm120-2gpu-v5`, tag `v5.0-sm120-desktop`)
- **First-Class RTX 5060 Ti 16 GB (`sm_120a`) + Zen 5 Unlock:** Promoted 36-SM RTX 5060 Ti across `nv8211` (`sku=4`), `bw_q4` (`sku=6`, tile floor `64→36`), `fused_tile_rule`, and 36-SM `native_mmvq` (`1.75×–2.46×` on `Q4_K`/`Q6_K` `T=4`). Dynamic L2 persistence (`16.00 MiB` granted vs. `2.25 MiB` cap = **7.1×**). Dedicated `windows-sm120-only` preset (`strata-sm120.exe`, `51.89 MiB`, 62/62 pure `sm_120a` ELFs, 0 PTX, host `/arch:AVX512` + BF16).
- **Blackwell Kernel Surgery & 0 CUDA Spills Across All 3 Presets:** Eliminated **17 `sm_120` spills (up to 56 B)** in `native_gu_swiglu_kernel` + all 3 pre-existing CUDA 13.3 unowned spills (`gdn_tc_scan_kernel`, `qsa_tree_compact_kv_layers_kernel`, `k_attn_prep_{q4,q8,h}` via 93-bit Cody-Waite `rope_sincosf`) with `tools/cuda_spill_baseline.json` untouched. Added register-resident QSA scorer (`1.56×–1.76×` at 131K ctx), 3-barrier + `__stcs` GDN verify-rollback, `gr_up75_kernel` 4 blk/SM occupancy, and opt-in `dflash2_verify_trunc_mask` (`--verify-trunc-tau`).
- **2× RTX 5060 Ti WDDM PP2 Handoff:** Per-stage async `commit()` on both stages overlapping `DFlash2::draft`, persistent `SplitOverlapWorker` (`STRATA_SPLIT_OVERLAP=1` default ON), coalesced 2D `gather_taps`, `STRATA_HANDOFF_PIPE=4` WDDM prefill default, `add_hc_skip` multi-GPU fix (`STRATA_HC_Q8=1`), and removed false `1,000 MiB` `kDrafterMib` reserve (`-571 MiB` total VRAM saved).
- **RAM/PLE `Q5_0`, Zen 5 2-CCD Pool & Native `Adaptive-Looped` Qwen4 v3:** GPU `ple_q5_0_dequant` + `gather_raw_compact` + 128-token dedup + IQ4_NL AVX fix + Ryzen 9 9950X 2-CCD L3 affinity + 16 GiB WDDM pin cap. Native [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) v3 (`workspace_entry`, sparse `cross_pass_mixers.{15,19,23,27}`, 4-stream HC syndrome early-exit `tau1/tau2`, `commit_p1` saving **936 MiB** KV VRAM, OpenAI/Anthropic `loop_mode` + `loop_avg_passes`).
- **Persistent Streaming `--session-log` & Exporter:** Atomic per-turn JSONL logger (`terminal/serve/session_log.py`) recording TPS, PP, TTFT, reasoning, draft acc, expert hit, `loop_avg_passes`, errors, and **`tool_names` even under `stream: true`**, paired with [`scripts/portable/export-session-log.py`](scripts/portable/export-session-log.py).

### v4 — *RTX 3060 Max-Residency Edition* (`feat/qwen4-sm86-v4`, tag `v4.0-rtx3060`)
- **Contiguous `NativeDense` + `STRATA_HC_Q8` arenas (`+554 MiB` real VRAM)**, **Native Ampere WMMA without `cuBLAS`** (`-248 MiB` steady / `-312 MiB` peak, `6.36×` cold prefill, `/DELAYLOAD:cublas64_13.dll`), **RAM-Tiered 128K `MFlashKV`** (`1.27 MiB` KV VRAM, `0` evictions), **NVML WDDM Guard** (`256 MiB` physical default on `6g`), **1-dispatch fused CPU Pool (`+21.1%` BW)**, **0 MB shared `65536+33` MTP Shortlist (`+171 MiB`)**, and [`tools/convert_spro_to_strp.py`](tools/convert_spro_to_strp.py).

### v1 → v3 — *`sm_86` Foundation, 6 GB DFlash 2 & `GSQ-RCO-IQ3_XXS`*
- **v3 (`feat/qwen4-sm86-v3`):** `windows-sm86-only` lean binary, 100% Tiger Lake AVX-512 VNNI `_x4` coverage across all `IQ3_XXS` quants, GA106 L2 persist (`2.25 MiB`), 3-class DP bucketing.
- **v2 (`feat/qwen4-sm86-v2`):** Host-mapped `Q4_0` DFlash 2 (`-68.2 MiB` VRAM, `2.05 ms/round`), Elastic 64K KV (`--kv-grow`), RAM-shadowed `--prefill-head-alias`, O(1) `SuffixDrafter`.
- **v1 (`feat/qwen4-sm86-opt`):** Windows `--ple-io ram` `VirtualAlloc` + 16 MiB `ReadFile` fix (**58×** load speedup), Tiger Lake AVX-512 unlock, host-mapped MTP experts.

---

<a id="en-build"></a>
## 3. How to Build (Windows 11 + VS 2022 Build Tools + CUDA 13.3 / 12.9)

[🇧🇷 Ler esta seção em Português](#pt-compilar) · [↑ Top Menu](#top)

Open **x64 Native Tools Command Prompt for VS 2022** (or load `vcvars64.bat`) and pick a preset:

```powershell
# 1) Pure Blackwell Desktop binary (RTX 5060 Ti sm_120a-real + Zen 5 AVX-512, 52.36 MiB, CUDA 13.3):
cmake --preset windows-sm120-only -S engine
cmake --build --preset windows-sm120-only --target strata

# 2) Lean Ampere Laptop binary (RTX 3060 sm_86-real, 46.03 MiB, delay-loaded cuBLAS, CUDA 13.3):
cmake --preset windows-sm86-only -S engine
cmake --build --preset windows-sm86-only --target strata

# 3) Pascal Laptop binary (GTX 1060 sm_61-real, 47.33 MiB, requires CUDA Toolkit 12.8 or 12.9):
cmake --preset windows-sm61-only -S engine -DCUDAToolkit_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9"
cmake --build --preset windows-sm61-only --target strata

# 4) Dual-arch portable binary (sm_86 + sm_120/sm_120a, 133.44 MiB, CUDA 13.3):
cmake --preset windows-dual-86-120 -S engine
cmake --build --preset windows-dual-86-120 --target strata

# 5) CPU unit tests (241/241 PASS) + CUDA spill audit (0 violations across all 3 CUDA 13.3 presets):
cmake --preset cpu-check-native -S engine
cmake --build --preset cpu-check-native
ctest --preset cpu-check-native --output-on-failure
python tools/check_cuda_spills.py --build engine/build/windows-sm120-only
python tools/check_cuda_spills.py --build engine/build/windows-sm86-only
```

---

<a id="en-api"></a>
## 4. Running the OpenAI / Anthropic API & Session Logger ([`scripts/portable/`](scripts/portable/))

[🇧🇷 Ler esta seção em Português](#pt-api) · [↑ Top Menu](#top)

```powershell
# Desktop 2x RTX 5060 Ti — Max-speed 128K PP2 + DFlash 2 (auto-selects strata-sm120.exe + logs every turn):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-desktop-api.ps1" `
  -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-tunadao" `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 -LogSession

# Desktop 2x RTX 5060 Ti — Base Qwen4-35B-A3B with Adaptive-Looped v3 (commit_p1, switchable per-request via loop_mode):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-desktop-api.ps1" `
  -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b" -Model q4_k_xl `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 `
  -LoopSidecar "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors" `
  -LoopMode adaptive -LoopKvMode commit_p1 -LogSession

# Laptop RTX 3060 6 GB or GTX 1060 6 GB — unified v5.1 launcher (auto-selects strata-rtx3060.exe / strata-gtx1060.exe,
# auto-selects --ple-io direct on <=40 GB RAM, auto-MFlashKV on Pascal & 128K, supports -LoopMode adaptive & -LogSession):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\path\to\qwen4-35b-a3b" -LogSession
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\path\to\qwen4-35b-a3b" -LongContext128K -LogSession
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\path\to\qwen4-35b-a3b" -LoopMode adaptive -LogSession

# Export any JSONL session log to Markdown (TPS, PP, TTFT, streaming tool_names, loop_avg_passes, errors):
python ".\scripts\portable\export-session-log.py" ".\logs\session-YYYYMMDD-HHMMSS.jsonl" -o session_report.md
```

- **OpenAI API:** `http://127.0.0.1:8080/v1/chat/completions` · **Anthropic API:** `/v1/messages` · **Responses API:** `/v1/responses` · **Web UI:** `http://127.0.0.1:8080/`

---

<a id="en-branches"></a>
## 5. Repository Branches & Tags

[🇧🇷 Ler esta seção em Português](#pt-branches) · [↑ Top Menu](#top)

| Branch / Tag | Contents |
| :--- | :--- |
| **`feat/upstream-cherry-v5.2`** | **v5.2 selective upstream port** from `Niko1221/Strata @ 7db50583b` (`EMPTY-0229`, `ELASTIC_IX`, `K8V4_TC`, opt-in `LSA_SCAN` / `VERIFY_SHARE` / `--prefill-yield-tokens`, 3-GPU A/B verified) |
| **`main`** / **`v5.1-3gpu-lab`** | Stable v5.1 release (**3-GPU Lab: 2× RTX 5060 Ti `sm_120a` + Zero-Regression RTX 3060 `sm_86` + First-Class Pascal GTX 1060 `sm_61` + Adaptive-Looped v3 + Session Log**) |
| **`v5.0-sm120-desktop`** | v5.0 Desktop Blackwell release tag |
| **`v4.0-rtx3060`** | Frozen v4 release tag (*RTX 3060 Max-Residency Edition*) |
| **`upstream-main`** | Untouched mirror of the original [`Niko1221/Strata`](https://github.com/Niko1221/Strata) base commit (`7f7dda380`) |
| `feat/qwen4-v5.1-3060-1060` | v5.1 3-GPU lab engineering branch (`3a3996eaa` + docs) |
| `feat/qwen4-sm120-2gpu-v5` | v5.0 engineering history (`44e8a5e13`) |
| `feat/qwen4-sm86-opt` / `v2` / `v3` / `v4` | Full `v1 → v4` engineering history |

---

<a id="en-cost"></a>
## 6. AI Engineering Effort, Token Usage & Equivalent API Cost (`v1 → v5.1`)

[🇧🇷 Ler esta seção em Português](#pt-custo) · [↑ Top Menu](#top)

![1-Man-Lab Telemetry and Real 10-Turn Agent Session on RTX 3060 6 GB](docs/assets/capylabs/benchmarks/bench-04-1manlab-session.png)

Measured directly from local `transcript.jsonl` execution logs across all **44 Strata-only agents** (`+20,775 / -2,734` lines across 99 files vs. `upstream-main`):

| Scope | Agents | LLM Calls | Active Wall-Clock | Agent-Hours | Total Tokens (Cache Hit) | Equiv. Gemini 4 API Cost | Without Caching |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v1 → v4`** *(Laptop RTX 3060 6 GB)* | 27 | 3,122 | 11.81 h | 20.57 h | 742.12 M *(96.18%)* | **USD 240.24** | USD 2,228.52 |
| **Post-v4 Docs / Fine-tune Prep** | *(coord)* | 26 | 0.17 h | 0.17 h | 5.12 M *(90.23%)* | **USD 3.32** | USD 18.65 |
| **`v5.0`** *(Desktop 2×5060 Ti + Looped)* | 14 *(12 new)* | 906 | 2.59 h | 5.07 h | 248.82 M *(96.37%)* | **USD 77.36** | USD 739.35 |
| **`v5.1`** *(SSH 3-GPU Lab: `sm_86` fixes + GTX 1060 `sm_61`)* | 6 *(5 new)* | 219 | 1.07 h | 1.66 h | 61.85 M *(91.96%)* | **USD 18.37** | USD 128.77 |
| **TOTAL (`v1 → v5.1`)** | **44** | **4,273** | **15.65 h** | **26.83 h** | **1,057.91 M** *(95.96%)* | **USD 339.29** | **USD 3,115.29** |

> Context caching saved **USD 2,776.00 (89.1%)** across `v1 → v5.1`. Full per-phase and per-model breakdowns: [v5 Desktop Report](docs/DESKTOP_SM120_V5_BENCHMARKS.md#en-cost) · [v1–v4 Laptop Report](docs/RTX3060_6GB_BENCHMARKS.md#en-cost).

---

<a id="en-credits"></a>
## 7. Credits & License

[🇧🇷 Ler esta seção em Português](#pt-creditos) · [↑ Top Menu](#top)

Built on top of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License — see [LICENSE](LICENSE) and [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)). Blackwell kernel engineering inspired by [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization/). Tested models & sidecars: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL`, `garciarsdiego/qwen4-tunadaodamassa-gguf`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`.

---
---

<a id="portugues"></a>
# 🇧🇷 Português (PT-BR)

> Fork de engenharia da **CapyLabs** (**[`garciarsdiego/capylabs-strata`](https://github.com/garciarsdiego/capylabs-strata)**) baseado em **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (agora **v5.2**, com port seletivo de `Niko1221/Strata @ 7db50583b` sobre a `v5.1-3gpu-lab`) rodando **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`, `UD-Q4_K_XL` e fine-tunes `Q4_K_M-imatrix`) + 20B Engram + DFlash 2 + Adaptive-Looped Qwen4 v3** em até **128K de contexto** com **três binários dedicados single-arch no Windows 11** (além do dual-arch `strata.exe`):
> - **Desktop (`strata-sm120.exe`, `52,36 MiB`, `sm_120a` puro + Zen 5 AVX-512/BF16):** **2× RTX 5060 Ti 16 GB** (PP2 `K=20`, 100% dos 10.240/10.240 experts em VRAM, **261,6 tok/s** Python / **5.606,9 tok/s** prefill 38,6K `+11,8%` via `K8V4_TC`, **16 MiB** de L2 persistente dinâmico, **Adaptive-Looped v3 + `commit_p1`** nativo e `--session-log` em streaming).
> - **Notebook Ampere (`strata-rtx3060.exe`, `46,03 MiB`, `sm_86` puro, 0 cuBLAS em runtime):** **RTX 3060 Laptop 6 GB** + Intel i7-11800H (Tiger Lake AVX-512) + 64 GB DDR4 (**85,6–91,4 tok/s** Python / **1.273,2 tok/s** prefill 20K `+7,5%`, **2.961** slots em 128K via `ELASTIC_IX` **`+52 slots / +60 MiB`**, **128K `MFlashKV`** com 0 evictions e **`Adaptive-Looped` v3 cabendo dentro de 6 GB VRAM** a `37,5 tok/s`!).
> - **Notebook Pascal (`strata-gtx1060.exe`, `47,33 MiB`, `sm_61` puro via CUDA 12.9):** **GTX 1060 6 GB de 2016** (Predator Helios 300, i7-8750H AVX2, 32 GB DDR4, NVMe, **sem Tensor Cores**) — **39,5 tok/s** `think-code` (`38,1 tok/s` Python 512t, `80,5–89,1%` draft acc), **238,2 tok/s** prefill, **2.751** slots em 128K via `ELASTIC_IX` **`+52 slots / +60 MiB`** e **128K `MFlashKV`** (`209,0 PP · 27,2 dec`, usando só `19,5–20,0/31,8 GiB` de RAM via `--ple-io direct` automático).

> **Ir rapidamente / Quick Jump:** [🇺🇸 Voltar para English](#english) · [1. Resultados](#pt-resultados) · [2. Evolução v1→v5.2](#pt-evolucao) · [3. Compilar](#pt-compilar) · [4. API & Log](#pt-api) · [5. Branches](#pt-branches) · [6. Esforço & Custo IA](#pt-custo) · [7. Créditos](#pt-creditos) · [↑ Menu Principal](#top)

---

<a id="pt-resultados"></a>
## 1. Resultados Reais (2× RTX 5060 Ti · RTX 3060 6 GB · GTX 1060 6 GB)

[🇺🇸 Read this section in English](#en-results) · [↑ Menu Principal](#top)

![55B em 128K de Contexto em 3 Gerações NVIDIA](docs/assets/capylabs/benchmarks/bench-02-3gpu-matrix.png)

### 1A. Desktop — 2× RTX 5060 Ti 16 GB (`sm_120a`) + Ryzen 9 9950X + 64 GB DDR5 (`v5 / v5.1`, `128K k8v4`, PP2 `K=20`, DFlash 2)

| Cenário (`strata-sm120.exe`, `temp=0`, `reasoning=none`) | Baseline v4 (`strata.exe`) | **v5 / v5.1 Padrão (`strata-sm120.exe`)** | Destaque / Observação |
| :--- | :---: | :---: | :--- |
| **`qwen4-tunadao` Python LRU+TTL (512t)** | `695,5` PP · `244,6` dec | **`711,2` PP · `261,6` dec** | **+7,0% decode** (`84,19%` draft acc, 10.240/10.240 slots) |
| **`qwen4-tunadao` PT-BR Curto (128t)** | `302,6` PP · `170,7` dec | **`338,0` PP · `175,8` dec** | **+3,0% decode** · **+11,7% PP** (paridade greedy exata) |
| **`qwen4-tunadao` Prefill 11,5K (3×4K)** | `4.083,7` PP · `175,6` dec | **`4.123,6` PP · `169,8` dec** | **+4,2% dec** vs. Braço 2 c/ mesma acc 62,8% (`Q5_0 PLE_COMPACT`) |
| **VRAM Combinada (GPU 0 / GPU 1)** | `14.200 / 13.622 MiB` | **`13.835 / 13.416 MiB`** | **`-571 MiB` salvos** (`2.216 / 2.635 MiB` livres), **16 MiB L2 persist** (7,1×) |
| **`Qwen4-35B-A3B` (`UD-Q4_K_XL`) + `Adaptive-Looped` v3** | Não suportado | **`267,8` (`T=1`) / `148,4` (`adaptive`) / `149,5` (`T=3`)** | **`commit_p1` economiza `936 MiB` KV VRAM**; `T=3` passa 4/4 asserts Python |
| **Binário `sm_120a` puro / Spills CUDA** | `130,8 MiB` / `8` violações | **`51,89 MiB` / `0` violações** *(3.600 kernels)* | **62/62 ELFs `sm_120a`, 0 PTX**, 19 speed switches auto-ON |

### 1B. Notebook Ampere — RTX 3060 Laptop 6 GB (`sm_86`) + i7-11800H + 64 GB DDR4 (`v5.1` ao vivo vs. `v4`)

![Evolução na RTX 3060 6 GB e Raio-X WDDM](docs/assets/capylabs/benchmarks/bench-01-rtx3060-wddm.png)

| Cenário (`strata-rtx3060.exe`, `IQ3_XXS`, `--no-think`) | Upstream (`#9`) | v4 Controle (mesma sessão) | **v5.1 Padrão (`3a3996eaa`)** | `qwen4-bare` 4.1 | `llama.cpp` 6 GB *(doc.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Slots VRAM (`64K / 128K`)** | `0` | `2.902 / 2.895` | **`2.902 / 2.911`** *(MTP: `2.964`)* | `~2.519 – 2.798` | `~0 – 500` *(≤8K)* |
| **PT-BR Curto (`38t → 59t`, 64K)** | `5,8 tok/s` | `69,7` PP · `52,8` dec | **`79,1` PP (+13,5%) · `55,7` dec (+5,5%)** | `27,1 – 37,3 tok/s` | `~8 – 15 tok/s` |
| **Prefill ~1K (`bench-prefill-630`, 64K)** | `7,6 tok/s` | `626,8` PP · `71,0` dec | **`641,8` PP (+2,4%) · `74,9` dec (+5,5%)** *(pico `701,9`)* | `304,9` PP · `36,2` dec | `~100 – 250` PP |
| **Decode Código Python (512t, DF2)** | `5,8 tok/s` | `91,9` PP · `90,4` dec | **`96,8` PP (+5,3%) · `85,6–91,4` dec** | `31,75 tok/s` | `~8 – 15 tok/s` |
| **Contexto 128K (`MFlashKV`, `1,27 MiB` KV)** | OOM | `653,6` PP · `59,3–65,7` dec | **`614,9` PP · `51,2–60,3` dec** *(0 evictions)* | `34,75 – 37,26 tok/s` | Inviável em 6 GB |
| **`Adaptive-Looped` v3 em 6 GB (`commit_p1`)** | N/A | N/A | **`2.704` slots · `46,5` (`off`) / `37,5` (`adaptive`, `avg=1.795`)** | N/A | N/A |
| **Binário `sm_86` puro / Spills / cuBLAS** | `135 MB` | `45,1 MiB` / `0` | **`45,63 MiB` / `0` violações** *(3.574 kernels, 0 cuBLAS runtime)* | `19,5 MB` / `0` | `~55 MB` |

<a id="pt-pascal-resultados"></a>
### 1C. Notebook Pascal (GPU de 2016!) — GTX 1060 6 GB (`sm_61`) + i7-8750H (AVX2) + 32 GB DDR4 + NVMe (`v5.1`)

Rodando `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS`) + 20B Engram + DFlash 2 + `MFlashKV` numa **GTX 1060 de 2016 sem Tensor Cores** com `strata-gtx1060.exe` (`47,12 MiB`, `60/60 ELFs sm_61` compilados no CUDA 12.9) e zero variáveis manuais (`run-laptop-6gb-api.ps1` ativa `--ple-io direct`, `ConvCache=2048 MiB` e `Pascal auto-MFlashKV` automaticamente):

| Cenário (`strata-gtx1060.exe`, `IQ3_XXS`, `--ple-io direct` NVMe) | Contexto / KV | Slots VRAM | PP (`tok/s`) | Decode (`tok/s`) | Draft Acc | VRAM / RAM Sistema |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PT-BR Curto (GPU / RAM-SSD)** | `64K` `q4_0_ram` | `2.734 – 2.736` | `55,3 – 57,6` | **`25,4 – 26,5`** | `38,8 – 45,0%` | `5.787 MiB` / `19,7 / 31,8 GiB` |
| **Prefill ~1K (`bench-prefill-630`, 1.038t)** | `64K` `q4_0_ram` | `2.734 – 2.736` | **`215,2 – 238,2`** | **`30,5 – 31,1`** | `65,4 – 67,5%` | `5.901 MiB` / `19,7 / 31,8 GiB` |
| **Python LRU+TTL (512t, DF2)** | `64K` `q4_0_ram` | `2.734 – 2.736` | `54,9 – 55,1` | **`37,6 – 38,1`** | **`80,0 – 80,5%`** | `5.901 MiB` / `19,7 / 31,8 GiB` |
| **Contexto Longo 128K (`MFlashKV`)** | **`128K`** `q4_0_ram` | **`2.702`** | **`202,2`** | **`22,5 – 23,2`** | **`69,6%`** | `5.901 MiB` / `19,5 / 31,8 GiB` |

*(**`38,1 tok/s`** out-of-the-box numa GTX 1060 de 2016 — superando o `qwen4-bare` na RTX 3060 — ainda deixando `12,1 GiB` livres de 32 GB de RAM!)*

### 1D. Destaques do Port Seletivo Upstream v5.2 (`Niko1221/Strata @ 7db50583b` — A/B 3-GPU ao Vivo)

![Ganhos A/B Reais da Strata v5.2 nas 3 GPUs](docs/assets/capylabs/benchmarks/bench-03-v52-ab-gains.png)

| Host / GPU | Modo / Cenário | Baseline v5.1 | **v5.2 Portado (`feat/upstream-cherry-v5.2`)** | Delta / Notas |
| :--- | :--- | :---: | :---: | :--- |
| **Desktop 2× RTX 5060 Ti** | `prefill11k` / `prefill38k` (`qwen4-tunadao`, `k8v4`) | `3.980,0` / `5.014,3` PP | **`4.265,5` (+7,2%) / `5.606,9` (+11,8%) PP** (`146,1` dec) | `STRATA_QSA_K8V4_TC=1` (padrão ON `sm_80+`), texto greedy idêntico |
| **RTX 3060 6 GB (`nb-3060`)** | `64K k8v4` `long20k` (`20.361t`) | `2.901` slots · `1.184,0` PP | **`2.918` (+17) slots · `1.273,2` (+7,5%) PP** | `ELASTIC_IX + K8V4_TC` padrão ON; 100% lossless |
| **RTX 3060 6 GB (`nb-3060`)** | `128K MFlashKV` (`bench630` / `long20k`) | `2.909` slots · `48,2` / `53,1` dec | **`2.961` (+52, +60 MiB) · `54,4` (+12,9%) / `57,9` (+9,0%) dec** | `STRATA_Q4_ELASTIC_IX=1` (padrão ON), `bench630` PP `638,9` (+11,5%) |
| **GTX 1060 6 GB (`nb-1060`)** | `128K MFlashKV` (`bench630` / `think-code`) | `2.699–2.701` slots · `26,4` dec | **`2.751` (+52, +60 MiB) · `27,2` (+3,0%) dec** | `EMPTY-0229` (`think-code` **`39,5 dec`** na 1060, `62,5` na 3060, `244,6` na 5060 Ti) |

- **Relatório completo do port upstream v5.2 (tabelas A/B nas 3 GPUs, flags padrão/opt-in e exclusões anti-zebra):** [docs/UPSTREAM_V52_PORT_BENCHMARKS.md](docs/UPSTREAM_V52_PORT_BENCHMARKS.md#portugues)
- **Relatório completo Desktop v5 (PP2 vs. EP2, Adaptive-Looped v3, zero-spill, `--session-log`):** [docs/DESKTOP_SM120_V5_BENCHMARKS.md](docs/DESKTOP_SM120_V5_BENCHMARKS.md#portugues)
- **Relatório completo Notebook RTX 3060 6 GB v1→v4 e comparativos vs. `qwen4-bare`:** [docs/RTX3060_6GB_BENCHMARKS.md](docs/RTX3060_6GB_BENCHMARKS.md#portugues)
- **Painel HTML interativo:** [docs/benchmark_dashboard.html](docs/benchmark_dashboard.html) · **README upstream:** [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

---

<a id="pt-evolucao"></a>
## 2. Principais Evoluções do Fork (v1 → v5.2)

[🇺🇸 Read this section in English](#en-evolution) · [↑ Menu Principal](#top)

### v5.2 — *Port Seletivo Upstream de `Niko1221/Strata @ 7db50583b`* (`feat/upstream-cherry-v5.2`)
- **235 commits upstream auditados (`7f7dda380..7db50583b`), ~220+ descartados (anti-zebra):** mantidos fora da nossa stack GGUF + DFlash 2 + `MFlashKV` os kernels exclusivos de `.strata`/`q4lite` (`SpecMoEOff++`, `MoRE`, `Q4S`), grafos `1.125*2^e`, Ward clustering (`512 B` spill), `UniEP`/`SPLIT_DFLASH2` e cache-bridge morto.
- **Correções P0 de Confiabilidade (Sempre ON):** fix `EMPTY-0229` em `_quoted_think_end` (`terminal/serve/frontend.py`, validado nas 3 GPUs), guardas de 1-token e `NaN` no Web Monitor (`app.js`), retry `WinError 32` + checagem `/health` no launcher Windows (`runtime.py`/`runner.py`) e retry de OOM do DFlash 2 rechamando `ver.set_draft_probs(dprob.data(), T - 1)` para preservar `STRATA_VERIFY_TRUNC_TAU` (`generate.cpp`).
- **Promovidos a Padrão ON (após validação A/B nas 3 GPUs):** `STRATA_Q4_ELASTIC_IX` (`ElasticPool` VMM `kvg.ix_only` empilhado com `FP16 idx_pooled` + guarda `+64` blocos em `--kv-grow` e `MFlashKV`, recuperando **+52 slots / +60 MiB VRAM** em 128K na RTX 3060 e GTX 1060 e **+17 slots** em 64K `k8v4` na RTX 3060; opt-out `=0`) e `STRATA_QSA_K8V4_TC` (atenção IMMA `m16n8k32` `k8v4` em `sm_80+`, **+7,2% / +11,8%** PP nas 2× RTX 5060 Ti e **+7,5%** PP na RTX 3060, `0` spills, ignorado na `sm_61`; opt-out `=0` ou `STRATA_EXACT=1`).
- **Mantidos Opt-In OFF:** `STRATA_QSA_LSA_SCAN=1` (`MIN_TOK=65536`, template `FP16` + `SORT_OUT=true` + fallback FP32 `sm_61`, paridade 12/12; mais lento `<64K`), `STRATA_QSA_VERIFY_SHARE=1` (`M=2..9` zero-spill, regrediu `<32K` na 3060) e `--prefill-yield-tokens N` / `STRATA_PREFILL_YIELD_TOKENS` (`0%` overhead single-stream, reduz ITL p99 em `--serve --batch >= 2`).
- **Gates:** `cpu-check-native` **241/241 PASS**, Python `unittest` **45/45 PASS** + `node --check app.js`, `check_cuda_spills.py` **0 violações** nos 3 presets CUDA 13.3, `qsa_parity` **0 falhas** (`12/12` LSA em `sm_120a` e `sm_61`), `ple_q5_dequant_test` OK, `loop_v3_parity_test` **228/228 OK**.

### v5.1 — *Validação no Lab 3-GPU: Zero Regressão `sm_86` + Pascal GTX 1060 (`sm_61`) de 1ª Classe* (`feat/qwen4-v5.1-3060-1060` → `main`)
- **Zero regressões da v5 na RTX 3060 6 GB (`nb-3060`):** `STRATA_PIN_BY_NEED` restrito ao HIP/WDDM (`+14%` PP / `+6,7%` dec em 64 GB RAM), scorer `block_scores_rows_kernel` limitado a `nq <= 4` em `< sm_120` (mantendo `nq <= 8` no Blackwell e restaurando `block_scores_multi_kernel` de 44 regs para `T=5..8` na 3060/1060), `memcpy` direto rápido no `PleTable::gather_raw_compact` quando PLE já está em RAM (mantendo dedup paralelo para `--ple-io direct` NVMe) e `#pragma unroll` plano em `gdn_tc.cuh` para `< sm_120`. Resultado: v5.1 venceu a v4 cara a cara (`+13,5%` PP curto, `+5,5%` decode `bench630`) E rodou **`Adaptive-Looped` v3 (`commit_p1`) dentro de 6 GB VRAM (`2.704` slots, `37,5 tok/s`)**!
- **Suporte de 1ª Classe à Pascal `sm_61` (GTX 1060 6 GB):** bundle Pascal `sm_61` + `adapt_fetch_default_card` + `STRATA_MTP_SHORTLIST_SHARED=1` (`<= 6,5 GiB`) em `nv_defaults.cpp`, novo preset CMake `windows-sm61-only` (`61-real`, `STRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.9 → `strata-gtx1060.exe` `47,12 MiB`, 60/60 ELFs `sm_61`), e upgrade do `run-laptop-6gb-api.ps1` com auto-seleção (`8.6`/`6.1`/`12.x`), `--ple-io direct` + `ConvCache=2048 MiB` automático em ≤40 GB RAM, `Pascal auto-MFlashKV`, `-LoopSidecar`/`-LoopMode` e `-LogSession`.

### v5 — *Blackwell `sm_120` Desktop + 2× GPU PP2 + Adaptive-Looped Qwen4 v3* (`feat/qwen4-sm120-2gpu-v5`, tag `v5.0-sm120-desktop`)
- **Desbloqueio de 1ª Classe da RTX 5060 Ti 16 GB (`sm_120a`) + Zen 5:** Promoção da RTX 5060 Ti (36 SMs) em `nv8211` (`sku=4`), `bw_q4` (`sku=6`, piso `64→36`), `fused_tile_rule` e `native_mmvq` 36-SM (`1,75×–2,46×` em `Q4_K`/`Q6_K` `T=4`). Persistência L2 dinâmica (**`16,00 MiB`** concedidos vs. `2,25 MiB` = **7,1×**). Preset dedicado `windows-sm120-only` (`strata-sm120.exe`, `51,89 MiB`, 62/62 ELFs `sm_120a`, 0 PTX, host `/arch:AVX512` + BF16).
- **Cirurgia de Kernels Blackwell & 0 Spills CUDA nos 3 Presets:** Eliminados **17 spills `sm_120` (até 56 B)** em `native_gu_swiglu_kernel` + os 3 spills pré-existentes no CUDA 13.3 (`gdn_tc_scan_kernel`, `qsa_tree_compact_kv_layers_kernel`, `k_attn_prep_{q4,q8,h}` via `rope_sincosf` Cody-Waite 93-bit) mantendo `tools/cuda_spill_baseline.json` intacto. Adicionados scorer QSA em registradores (`1,56×–1,76×` em 131K ctx), GDN verify-rollback 3-barrier + `__stcs`, `gr_up75_kernel` 4 blk/SM e `dflash2_verify_trunc_mask` opt-in (`--verify-trunc-tau`).
- **Handoff 2× RTX 5060 Ti WDDM PP2:** `commit()` assíncrono em ambos os estágios sobreposto ao `DFlash2::draft`, `SplitOverlapWorker` persistente (`STRATA_SPLIT_OVERLAP=1` padrão ON), `gather_taps` 2D coalescido, `STRATA_HANDOFF_PIPE=4` padrão no prefill WDDM, correção de `add_hc_skip` multi-GPU (`STRATA_HC_Q8=1`) e remoção do double-charge falso de `1.000 MiB` em `kDrafterMib` (`-571 MiB` de VRAM salvos).
- **RAM/PLE `Q5_0`, Pool Zen 5 2-CCD e `Adaptive-Looped` Qwen4 v3 Nativo:** `ple_q5_0_dequant` em GPU + `gather_raw_compact` + dedup 128 tokens + fix AVX do IQ4_NL + afinidade L3 2-CCD no Ryzen 9 9950X + pin cap WDDM de 16 GiB. Integração nativa do [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) v3 (`workspace_entry`, `cross_pass_mixers.{15,19,23,27}`, *early-exit* por síndrome HC `tau1/tau2`, `commit_p1` economizando **936 MiB** de KV VRAM, `loop_mode` e `loop_avg_passes` na API).
- **Logger `--session-log` em Streaming & Exportador:** Logger atômico JSONL por turno (`terminal/serve/session_log.py`) registrando TPS, PP, TTFT, reasoning, draft acc, expert hit, `loop_avg_passes`, erros e **`tool_names` mesmo em `stream: true`**, junto do [`scripts/portable/export-session-log.py`](scripts/portable/export-session-log.py).

### v4 — *RTX 3060 Max-Residency Edition* (`feat/qwen4-sm86-v4`, tag `v4.0-rtx3060`)
- **Arenas contíguas `NativeDense` + `STRATA_HC_Q8` (`+554 MiB` VRAM reais)**, **WMMA Ampere nativo sem `cuBLAS`** (`-248 MiB` steady / `-312 MiB` pico, `6,36×` prefill frio, `/DELAYLOAD:cublas64_13.dll`), **`MFlashKV` RAM-Tiered 128K** (`1,27 MiB` KV VRAM, `0` evictions), **NVML WDDM Guard** (`256 MiB` físicos padrão em `6g`), **CPU Pool 1-dispatch (`+21,1%` BW)**, **MTP Shortlist `65536+33` 0 MB (`+171 MiB`)** e [`tools/convert_spro_to_strp.py`](tools/convert_spro_to_strp.py).

### v1 → v3 — *Fundação `sm_86`, DFlash 2 em 6 GB e `GSQ-RCO-IQ3_XXS`*
- **v3 (`feat/qwen4-sm86-v3`):** Binário enxuto `windows-sm86-only`, 100% AVX-512 VNNI `_x4` Tiger Lake em todos os quants do `IQ3_XXS`, GA106 L2 persist (`2,25 MiB`), bucketing DP em 3 classes.
- **v2 (`feat/qwen4-sm86-v2`):** DFlash 2 `Q4_0` em RAM mapeada (`-68,2 MiB` VRAM, `2,05 ms/rodada`), Elastic 64K KV (`--kv-grow`), `--prefill-head-alias` em RAM, `SuffixDrafter` O(1).
- **v1 (`feat/qwen4-sm86-opt`):** Fix Windows `--ple-io ram` (`VirtualAlloc` + `ReadFile` 16 MiB, **58×** mais rápido), desbloqueio AVX-512 Tiger Lake e experts MTP em host-mapped.

---

<a id="pt-compilar"></a>
## 3. Como Compilar (Windows 11 + VS 2022 Build Tools + CUDA 13.3 / 12.9)

[🇺🇸 Read this section in English](#en-build) · [↑ Menu Principal](#top)

Abra o **x64 Native Tools Command Prompt for VS 2022** (ou carregue `vcvars64.bat`) e escolha o preset:

```powershell
# 1) Binário Blackwell Desktop puro (RTX 5060 Ti sm_120a-real + Zen 5 AVX-512, 52,36 MiB, CUDA 13.3):
cmake --preset windows-sm120-only -S engine
cmake --build --preset windows-sm120-only --target strata

# 2) Binário Notebook Ampere enxuto (RTX 3060 sm_86-real, 46,03 MiB, cuBLAS delay-loaded, CUDA 13.3):
cmake --preset windows-sm86-only -S engine
cmake --build --preset windows-sm86-only --target strata

# 3) Binário Notebook Pascal (GTX 1060 sm_61-real, 47,33 MiB, requer CUDA Toolkit 12.8 ou 12.9):
cmake --preset windows-sm61-only -S engine -DCUDAToolkit_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9"
cmake --build --preset windows-sm61-only --target strata

# 4) Binário dual-arch portátil (sm_86 + sm_120/sm_120a, 133,44 MiB, CUDA 13.3):
cmake --preset windows-dual-86-120 -S engine
cmake --build --preset windows-dual-86-120 --target strata

# 5) Testes CPU (241/241 PASS) + auditoria CUDA spills (0 violações nos 3 presets CUDA 13.3):
cmake --preset cpu-check-native -S engine
cmake --build --preset cpu-check-native
ctest --preset cpu-check-native --output-on-failure
python tools/check_cuda_spills.py --build engine/build/windows-sm120-only
python tools/check_cuda_spills.py --build engine/build/windows-sm86-only
```

---

<a id="pt-api"></a>
## 4. Como Subir a API OpenAI / Anthropic e Log de Sessão ([`scripts/portable/`](scripts/portable/))

[🇺🇸 Read this section in English](#en-api) · [↑ Menu Principal](#top)

```powershell
# Desktop 2x RTX 5060 Ti — Máxima velocidade 128K PP2 + DFlash 2 (auto-seleciona strata-sm120.exe + log por turno):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-desktop-api.ps1" `
  -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-tunadao" `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 -LogSession

# Desktop 2x RTX 5060 Ti — Qwen4-35B-A3B base com Adaptive-Looped v3 (commit_p1, alternável por request via loop_mode):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-desktop-api.ps1" `
  -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b" -Model q4_k_xl `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 `
  -LoopSidecar "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors" `
  -LoopMode adaptive -LoopKvMode commit_p1 -LogSession

# Notebook RTX 3060 6 GB ou GTX 1060 6 GB — launcher unificado v5.1 (auto-seleciona strata-rtx3060.exe / strata-gtx1060.exe,
# ativa --ple-io direct em <=40 GB RAM, auto-MFlashKV no Pascal e em 128K, suporta -LoopMode adaptive e -LogSession):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\caminho\para\qwen4-35b-a3b" -LogSession
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\caminho\para\qwen4-35b-a3b" -LongContext128K -LogSession
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\caminho\para\qwen4-35b-a3b" -LoopMode adaptive -LogSession

# Exportar log JSONL da sessão para Markdown (TPS, PP, TTFT, tool_names em streaming, loop_avg_passes, erros):
python ".\scripts\portable\export-session-log.py" ".\logs\session-YYYYMMDD-HHMMSS.jsonl" -o relatorio_sessao.md
```

- **OpenAI API:** `http://127.0.0.1:8080/v1/chat/completions` · **Anthropic API:** `/v1/messages` · **Responses API:** `/v1/responses` · **Web UI:** `http://127.0.0.1:8080/`

---

<a id="pt-branches"></a>
## 5. Branches e Tags do Repositório

[🇺🇸 Read this section in English](#en-branches) · [↑ Menu Principal](#top)

| Branch / Tag | Conteúdo |
| :--- | :--- |
| **`feat/upstream-cherry-v5.2`** | **Port seletivo upstream v5.2** de `Niko1221/Strata @ 7db50583b` (`EMPTY-0229`, `ELASTIC_IX`, `K8V4_TC`, opt-ins `LSA_SCAN` / `VERIFY_SHARE` / `--prefill-yield-tokens`, validado A/B em 3 GPUs) |
| **`main`** / **`v5.1-3gpu-lab`** | Release estável v5.1 (**Lab 3-GPU: 2× RTX 5060 Ti `sm_120a` + RTX 3060 `sm_86` zero-regressão + Pascal GTX 1060 `sm_61` + Adaptive-Looped v3 + Session Log**) |
| **`v5.0-sm120-desktop`** | Tag da release v5.0 Desktop Blackwell |
| **`v4.0-rtx3060`** | Tag congelada da v4 (*RTX 3060 Max-Residency Edition*) |
| **`upstream-main`** | Espelho intacto do commit base do upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`7f7dda380`) |
| `feat/qwen4-v5.1-3060-1060` | Branch de engenharia da v5.1 (`3a3996eaa` + docs) |
| `feat/qwen4-sm120-2gpu-v5` | Histórico da v5.0 (`44e8a5e13`) |
| `feat/qwen4-sm86-opt` / `v2` / `v3` / `v4` | Histórico completo `v1 → v4` |

---

<a id="pt-custo"></a>
## 6. Esforço de Engenharia IA, Uso de Tokens e Custo Equivalente na API (`v1 → v5.1`)

[🇺🇸 Read this section in English](#en-cost) · [↑ Menu Principal](#top)

![Telemetria 1-Man-Lab e Sessão Real de 10 Turnos na RTX 3060 6 GB](docs/assets/capylabs/benchmarks/bench-04-1manlab-session.png)

Medido diretamente nos logs locais (`transcript.jsonl`) de todos os **44 agentes exclusivos do fork Strata** (`+20.775 / -2.734` linhas em 99 arquivos vs. `upstream-main`):

| Escopo | Agentes | Chamadas LLM | Wall-Clock Ativo | Horas-Agente | Tokens Totais (Cache Hit) | Custo API Gemini 4 Est. | Sem Cache |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v1 → v4`** *(Notebook RTX 3060 6 GB)* | 27 | 3.122 | 11,81 h | 20,57 h | 742,12 M *(96,18%)* | **USD 240,24** | USD 2.228,52 |
| **Pós-v4 Docs / Prep Fine-tune** | *(coord)* | 26 | 0,17 h | 0,17 h | 5,12 M *(90,23%)* | **USD 3,32** | USD 18,65 |
| **`v5.0`** *(Desktop 2×5060 Ti + Looped)* | 14 *(12 novos)* | 906 | 2,59 h | 5,07 h | 248,82 M *(96,37%)* | **USD 77,36** | USD 739,35 |
| **`v5.1`** *(Lab 3-GPU SSH: fixes `sm_86` + GTX 1060 `sm_61`)* | 6 *(5 novos)* | 219 | 1,07 h | 1,66 h | 61,85 M *(91,96%)* | **USD 18,37** | USD 128,77 |
| **TOTAL (`v1 → v5.1`)** | **44** | **4.273** | **15,65 h** | **26,83 h** | **1.057,91 M** *(95,96%)* | **USD 339,29** | **USD 3.115,29** |

> O cache de contexto economizou **USD 2.776,00 (89,1%)** ao longo da `v1 → v5.1`. Detalhamento completo por fase e modelo: [Relatório Desktop v5](docs/DESKTOP_SM120_V5_BENCHMARKS.md#pt-custo) · [Relatório Notebook v1–v4](docs/RTX3060_6GB_BENCHMARKS.md#pt-custo).

---

<a id="pt-creditos"></a>
## 7. Créditos e Licença

[🇺🇸 Read this section in English](#en-credits) · [↑ Menu Principal](#top)

Baseado no excelente projeto open-source **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (licença MIT — veja [LICENSE](LICENSE) e [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)). Otimizações de kernels Blackwell inspiradas em [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization/). Modelos e sidecars testados: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL`, `garciarsdiego/qwen4-tunadaodamassa-gguf`, `RadixArk/Qwen4-35B-A3B-Dflash2` e `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`.
