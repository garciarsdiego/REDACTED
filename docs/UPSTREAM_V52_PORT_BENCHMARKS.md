<a id="top"></a>
# Strata v5.2 Selective Upstream Port — Engineering Audit & 3-GPU Lab Benchmarks (`Niko1221/Strata @ 7db50583b`)

> **Language / Idioma:** [**🇺🇸 English (below)**](#english) · [**🇧🇷 Ir para Português (PT-BR)**](#portugues)

### Navigation Menu / Menu de Navegação

| # | 🇺🇸 English Section | 🇧🇷 Equivalente em Português |
| :-: | :--- | :--- |
| 1 | [Scope, Fork Lineage & Anti-Zebra Discipline](#en-overview) | [Escopo, Linhagem do Fork e Disciplina Anti-Zebra](#pt-visao) |
| 2 | [Ported Features & Default Switch Policy](#en-ported) | [Mudanças Portadas e Política de Padrões](#pt-portados) |
| 3 | [Explicit Anti-Zebra Exclusions (~220+ Upstream Commits)](#en-excluded) | [Exclusões Anti-Zebra Explícitas (~220+ Commits Upstream)](#pt-excluidos) |
| 4 | [Live Desktop A/B Benchmarks — 2× RTX 5060 Ti 16 GB (`sm_120a`)](#en-desktop) | [Benchmarks A/B no Desktop — 2× RTX 5060 Ti 16 GB (`sm_120a`)](#pt-desktop) |
| 5 | [Live 6 GB Laptop A/B Benchmarks — RTX 3060 (`sm_86`) & GTX 1060 (`sm_61`)](#en-laptops) | [Benchmarks A/B em Notebooks 6 GB — RTX 3060 (`sm_86`) e GTX 1060 (`sm_61`)](#pt-notebooks) |
| 6 | [Automated Verification Gates, Parity & Binary Sizes](#en-gates) | [Gates Automatizados, Paridade e Tamanhos dos Binários](#pt-gates) |
| — | [Back to README](../README.md#english) · [v5 Desktop Report](DESKTOP_SM120_V5_BENCHMARKS.md#english) · [v1–v4 Laptop Report](RTX3060_6GB_BENCHMARKS.md#english) | [Voltar ao README](../README.md#portugues) · [Relatório Desktop v5](DESKTOP_SM120_V5_BENCHMARKS.md#portugues) · [Relatório Notebook v1–v4](RTX3060_6GB_BENCHMARKS.md#portugues) |

---

<a id="english"></a>
# 🇺🇸 English

> Engineering audit and live 3-GPU validation of **Strata v5.2** on branch `feat/upstream-cherry-v5.2` (fork `garciarsdiego/capylabs-strata`, branched from `v5.1-3gpu-lab` @ `349ea78d2`), auditing **235 upstream commits** in [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`7f7dda380..7db50583b`) and selectively porting only the fixes, memory optimizations, and kernels that preserve our **GGUF + DFlash 2 + `MFlashKV` + `Adaptive-Looped` v3 + `sm_120a`/`sm_86`/`sm_61`** engineering stack with **zero regressions**.

---

<a id="en-overview"></a>
## 1. Scope, Fork Lineage & Anti-Zebra Discipline

[🇧🇷 Ler esta seção em Português](#pt-visao) · [↑ Top Menu](#top)

| Attribute | Verified Value |
| :--- | :--- |
| **Base Fork & Branch** | `garciarsdiego/capylabs-strata` · `feat/upstream-cherry-v5.2` from `v5.1-3gpu-lab` (`349ea78d2`) |
| **Upstream Range Audited** | `Niko1221/Strata` `7f7dda380..7db50583b` (**235 commits audited**) |
| **Validation Fleet (3 Architectures)** | Desktop **2× RTX 5060 Ti 16 GB (`sm_120a`)** · Laptop **RTX 3060 6 GB (`sm_86`, `nb-3060`)** · Laptop **GTX 1060 6 GB (`sm_61`, `nb-1060`)** |
| **Target Models** | `qwen4-tunadao-Q4_K_M-imatrix` (Desktop 128K `k8v4` PP2 `K=20`) · `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (Laptops 64K `k8v4` / 128K `MFlashKV`) |
| **Porting Rule** | Every ported feature must clear `cpu-check-native`, `check_cuda_spills.py` (0 spills across all 3 CUDA 13.3 presets), `qsa_parity` (`sm_120a` + `sm_61`), and live 3-GPU A/B validation before promotion to default ON. |

---

<a id="en-ported"></a>
## 2. Ported Features & Default Switch Policy

[🇧🇷 Ler esta seção em Português](#pt-portados) · [↑ Top Menu](#top)

### 2.1 P0 Reliability & Correctness Fixes (Always Active by Default)

- **`a16119dac` (`EMPTY-0229` fix in `terminal/serve/frontend.py`):** `_quoted_think_end` now tracks code-fence state properly, fixing empty replies on `GSQ-RCO-IQ3_XXS` when ```` ``` ```` is glued directly to `</think>`. Verified live across all 3 GPUs: Desktop **`244.6 tok/s`**, RTX 3060 **`62.5 tok/s`**, GTX 1060 **`39.5 tok/s`**.
- **`c1fb2a037`, `3da252681`, `f9fe657af`, `04d01fd56` (Web Monitor fixes in `terminal/serve/web/app.js`):** 1-token decode guards and About card `NaN` fix.
- **`15217da2d`, `9742b1922` (Windows launcher resilience):** `WinError 32` shutdown state-file retry (`terminal/strata_control/runtime.py`) + `/health` dead-engine check before reuse (`terminal/strata_cli/launch/runner.py`).
- **`0ea01660b` + Anti-Zebra Fix (`generate.cpp`):** DFlash 2 OOM narrow-window retry (`df2_serve_win_cap` / `batch_df2_win_cap`), **re-calling `ver.set_draft_probs(dprob.data(), T - 1)` inside the solo retry loop** so `STRATA_VERIFY_TRUNC_TAU` stays intact if a retry narrows `T`.

### 2.2 Promoted to Default ON (After Live 3-GPU A/B Validation)

| Switch / Env Var | Default State | Architecture / Scope | Measured Impact & Opt-Out |
| :--- | :---: | :--- | :--- |
| **`STRATA_Q4_ELASTIC_IX`** | **ON** *(whenever CUDA VMM is available)* | `--kv-grow` (`kv_mode == 0`) **AND** `MFlashKV` (`kv_mode == 3`, `>= 64K`) via indexer-only `ElasticPool` (`kvg.ix_only`) | 100% lossless/bitwise; stacked with our `FP16 idx_pooled` (`STRATA_IDX_FP16=1`) + `+64` tail-block guard. Reclaimed **+52 expert slots (+60 MiB VRAM)** at 128K `MFlashKV` on **BOTH** RTX 3060 (`2,909 → 2,961`) and GTX 1060 (`2,699 → 2,751`), and **+17 slots** at 64K `k8v4` on RTX 3060 (`2,901 → 2,918`). Opt-out: `STRATA_Q4_ELASTIC_IX=0`. |
| **`STRATA_QSA_K8V4_TC`** | **ON** *(on `sm_80+`; cleanly skipped on Pascal `sm_61`)* | `m16n8k32` IMMA `k8v4` prompt attention (`prompt_attn_i8v3_k8v4_kernel`, `HAS_RH1` narrowed for `G=12`) | **0 spills** on `sm_86` and `sm_120a`. **+7.2%** (`3,980.0 → 4,265.5 tok/s`) at 11.2K and **+11.8%** (`5,014.3 → 5,606.9 tok/s`) at 38.6K on 2× RTX 5060 Ti with identical greedy output; **+7.5%** (`1,184.0 → 1,273.2 tok/s`) at 20K on RTX 3060. Opt-out: `STRATA_QSA_K8V4_TC=0` or `STRATA_EXACT=1`. |

### 2.3 Ported & Kept Opt-In (Default OFF)

| Switch / CLI Flag | Default State | Architecture / Guardrails | Why Kept Opt-In (Measured Evidence) |
| :--- | :---: | :--- | :--- |
| **`STRATA_QSA_LSA_SCAN=1`** *(PR 3.2, `STRATA_QSA_LSA_MIN_TOK=65536`)* | **OFF** | Zero-materialization 3-pass indexer with full `FP16 idx_pooled` template (`qsa_block_select_lsa_fp16`), mandatory `SORT_OUT=true` (protects `MFlashKV` binary search in `kv_stream.cu`), **0 spills** (`__launch_bounds__(128, 3)` + SMEM `s_qh` fallback), and `sm_61` FP32 fallback (`12/12` parity `mismatch=0, unsorted=0` on both `sm_120a` and `sm_61`). | Empirically verified that forcing `STRATA_QSA_LSA_MIN_TOK=16384` is **slower below 64K**: `5,368.6` vs. `5,606.9 tok/s` on 5060 Ti at 38.6K, and `158.6` vs. `209.0 tok/s` on GTX 1060 at 18.3K — validating the `65536` threshold and opt-in status. |
| **`STRATA_QSA_VERIFY_SHARE=1`** *(PR 3.1)* | **OFF** | Lossy verify anchor sharing (`M=2..9`) with `acc0`/`acc1` scalarization (`0` spills at `G=12`) and strict `kv_mode == 0 && !batch_rec_ && !tree_rec_` guard. | Matched 38.6K decode on Desktop (`146.2` vs. `146.1 tok/s`, `78.7%` draft acc), but **regressed short-context (<32K) decode** on RTX 3060 (`89.2 → 83.0 tok/s` on `code512`), so kept opt-in OFF. |
| **`--prefill-yield-tokens N`** / **`STRATA_PREFILL_YIELD_TOKENS`** (`89fb25d6b`) | **OFF** | Engine-only token-budgeted sub-chunk prefill yield beside decoding slots (`prefill_yield.hpp`, plus `STRATA_PREFILL_YIELD_TOKENS_EXACT=1`). | **`0%` single-stream overhead**; cuts p99 inter-token latency (ITL) under `--serve --batch >= 2`. |

---

<a id="en-excluded"></a>
## 3. Explicit Anti-Zebra Exclusions (~220+ Upstream Commits)

[🇧🇷 Ler esta seção em Português](#pt-excluidos) · [↑ Top Menu](#top)

To protect our 3-GPU parity, zero-spill CUDA budget, GGUF + DFlash 2 pipeline, and `sm_86`/`sm_61` VRAM limits, **~220+ upstream commits** were explicitly skipped:

- **`SpecMoEOff++`, `MoRE`, `Mirage PDL`, `S8_K`, `MonoMoE`, `dp4a S8_K`:** `.strata` / `q4lite`-only formats incompatible with our GGUF (`IQ3_XXS` / `Q4_K_M` / `UD-Q4_K_XL`) engine.
- **`Q4S` in main engine (+5,100 LOC):** High code-surface churn for an unused quant format.
- **`q4lite` DFlash 2 sampled/rejection:** Our GGUF engine already runs GPU-only DFlash 2 at `temp > 0` with `0 B` logits D2H via `sampler.cu`.
- **`UniEP` / `STRATA_SPLIT_DFLASH2`:** Conflicts with our WDDM PP2 (`K=20`, all 5 taps local on GPU 1) `SplitOverlapWorker` architecture.
- **`1.125 * 2^e` bucketed decode graphs:** Excluded to protect our v5.1 `nq <= 4` `sm_86` fix and avoid a **15–20× CUDA graph VRAM blowup** on 6 GB cards.
- **Ward clustering (`067400028`):** Lossy + introduces a **512 B stack spill**.
- **Strata Cache Bridge (`3b4c803c4`):** Dead code (`0` callers).
- **MTP Dec-7 pins, SYCL / Metal / HIP / Electron GUI:** Out of scope for Windows 11 CUDA `sm_120a`/`sm_86`/`sm_61`.

---

<a id="en-desktop"></a>
## 4. Live Desktop A/B Benchmarks — 2× RTX 5060 Ti 16 GB (`sm_120a`)

[🇧🇷 Ler esta seção em Português](#pt-desktop) · [↑ Top Menu](#top)

![Strata v5.2 Selective Anti-Zebra Port A/B Gains](assets/capylabs/benchmarks/bench-03-v52-ab-gains.png)

Measured live on **`qwen4-tunadao`** (`128K k8v4`, PP2 `K=20`, DFlash 2, `temperature=0`):

| Configuration / Arm | `short` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `prefill11k` (`11,209t`, `PP / dec`, `acc%`) | `prefill38k` (`38,587t`, `PP / dec`, `acc%`) | VRAM (GPU 0 / GPU 1) | Notes / Text Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`base-k8v4`** *(v5.1 baseline)* | `213.2 / 124.8` *(53.6%)* | `328.4 / 258.7` *(85.4%)* | `3,980.0 / 167.5` *(69.2%)* | `5,014.3 / 140.9` *(55.7%)* | `13,761 / 13,438 MiB` | Reference baseline |
| **`k8v4-tc`** *(v5.2 `STRATA_QSA_K8V4_TC=1`)* | — | — | **`4,265.5` (+7.2%)** / `149.7` | **`5,606.9` (+11.8%)** / **`146.1`** *(66.2%)* | `13,889 / 13,436 MiB` | **Identical greedy text** |
| **`exact-p1`** *(`ELASTIC_IX + LSA@16K + K8V4_TC`)* | — | `255.5` dec *(86.8%)* | **`4,304.4` (+8.2%)** / `162.7` | `5,368.6 / 133.4` *(72.3%)* | — | **Identical greedy text** *(LSA@16K slower @ 38.6K)* |
| **`fast-vshare`** *(`+ VERIFY_SHARE=1`)* | — | — | `4,070.7 / 144.4` | `5,385.6 / 146.2` *(78.7%)* | `13,467 / 13,438 MiB` | Opt-in lossy verify sharing |
| **`kv=int8` baseline** *(`think-code` check)* | — | — | `4,163.5 / 151.7` | `5,184.8 / 141.2` | — | `think-code`: **`244.6 dec`** (`EMPTY-0229` PASS) |

---

<a id="en-laptops"></a>
## 5. Live 6 GB Laptop A/B Benchmarks — RTX 3060 (`sm_86`) & GTX 1060 (`sm_61`)

[🇧🇷 Ler esta seção em Português](#pt-notebooks) · [↑ Top Menu](#top)

![55B at 128K Context Across 3 NVIDIA Generations](assets/capylabs/benchmarks/bench-02-3gpu-matrix.png)

### 5.1 `nb-3060` — RTX 3060 Laptop 6 GB (`sm_86`, `GSQ-RCO-IQ3_XXS`, DFlash 2)

| Configuration / Arm | VRAM Slots (`Cache MiB`) | `short` (`PP / dec`) | `bench630` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `long20k` (`20,361t`, `PP / dec`, `acc%`) | Other / VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`64K k8v4` base** | `2,901` | `76.9 / 54.9` | `625.2 / 70.2` | `98.1 / 89.2` *(82.9%)* | `1,184.0 / 44.9` | `think-code`: **`62.5 dec`** (`EMPTY-0229` OK) |
| **`64K k8v4 + ELASTIC_IX + LSA + K8V4_TC`** | **`2,918 (+17)`** | — | — | — | **`1,273.2 (+7.5%)`** / `38.8` | 100% lossless |
| **`64K k8v4 + VERIFY_SHARE (<32K)`** | `2,901` | `71.0 / 52.6` | `610.8 / 68.4` | `84.8 / 83.0` *(80.1%)* | — | Decode regression `<32K` (`89.2 → 83.0`) |
| **`128K MFlashKV` base** | `2,909` (`3,301 MiB`) | — | `572.9 / 48.2` *(57.1%)* | — | `833.7 / 53.1` *(55.8%)* | Reference baseline |
| **`128K MFlashKV + ELASTIC_IX + LSA`** | **`2,961 (+52)`** (`3,361 MiB`) | — | **`638.9 (+11.5%) / 54.4 (+12.9%)`** *(68.8%)* | — | `816.9` / **`57.9 (+9.0%)`** *(69.0%)* | **Identical greedy opening**, `5,973 MiB` VRAM |

### 5.2 `nb-1060` — GTX 1060 6 GB (`sm_61` Pascal, `GSQ-RCO-IQ3_XXS`, `--ple-io direct`, CUDA 12.9)

| Configuration / Arm | VRAM Slots (`Cache MiB`) | `bench630` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `long18k` (`18,329t`, `PP / dec`, `acc%`) | Memory & Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`64K MFlashKV` base** | `2,734` (`3,099 MiB`) | `214.7 / 28.5` | `55.9 / 39.1` *(81%)* | — | `think-code`: `49.7 / 39.5` *(89.1%, `EMPTY-0229` OK)* · RAM `19.8/31.8 GiB` |
| **`128K MFlashKV` base** | `2,699–2,701` (`3,059–3,061 MiB`) | `207.7 / 26.4` | — | **`209.0`** / `24.1` *(66%)* | RAM `20.0/31.8 GiB` |
| **`128K MFlashKV + ELASTIC_IX + LSA@16K`** | **`2,751 (+52)`** (`3,119 MiB`) | `200.5` / **`27.2 (+3.0%)`** *(68.6%)* | — | `158.6 / 22.6` *(72.1%)* | VRAM `5,789 MiB` *(LSA@16K confirms 64K min threshold)* |

---

<a id="en-gates"></a>
## 6. Automated Verification Gates, Parity & Binary Sizes

[🇧🇷 Ler esta seção em Português](#pt-gates) · [↑ Top Menu](#top)

- **CPU Unit Suite (`cpu-check-native`):** **241/241 PASS** (including new `prefill_yield_test`).
- **Python & Web UI Suite:** Python `unittest` **45/45 PASS** + `node --check terminal/serve/web/app.js` **OK**.
- **CUDA Register Spills (`tools/check_cuda_spills.py`, `tools/cuda_spill_baseline.json` untouched):** **0 violations** across all 3 CUDA 13.3 presets (`windows-sm120-only`, `windows-sm86-only`, `windows-dual-86-120`).
- **QSA LSA & Kernel Parity (`qsa_parity`):** **0 failures** on **BOTH** RTX 5060 Ti (`sm_120a`) and GTX 1060 (`sm_61`) — **12/12** LSA FP32/FP16 exact sorted-ID checks (`mismatch=0, unsorted=0`).
- **PLE & Looped v3 Parity:** `ple_q5_dequant_test` **OK (bitwise equal)** · `loop_v3_parity_test` **228/228 OK**.
- **Built v5.2 Binary Sizes:**
  - `strata-sm120.exe` (`windows-sm120-only`): **`52.36 MiB`**
  - `strata-rtx3060.exe` (`windows-sm86-only`): **`46.03 MiB`**
  - `strata-gtx1060.exe` (`windows-sm61-only`): **`47.33 MiB`**
  - `strata.exe` (`windows-dual-86-120`): **`133.44 MiB`**

---
---

<a id="portugues"></a>
# 🇧🇷 Português (PT-BR)

> Auditoria de engenharia e validação ao vivo em 3 GPUs da **Strata v5.2** na branch `feat/upstream-cherry-v5.2` (fork `garciarsdiego/capylabs-strata`, ramificada a partir da `v5.1-3gpu-lab` @ `349ea78d2`), auditando **235 commits do upstream** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`7f7dda380..7db50583b`) e portando seletivamente apenas correções, otimizações de memória e kernels que preservam nossa stack **GGUF + DFlash 2 + `MFlashKV` + `Adaptive-Looped` v3 + `sm_120a`/`sm_86`/`sm_61`** com **zero regressões**.

> **Ir rapidamente / Quick Jump:** [🇺🇸 Voltar para English](#english) · [1. Visão & Anti-Zebra](#pt-visao) · [2. Portados & Padrões](#pt-portados) · [3. Exclusões](#pt-excluidos) · [4. Desktop 2×5060 Ti](#pt-desktop) · [5. Notebooks 6 GB](#pt-notebooks) · [6. Gates & Binários](#pt-gates) · [↑ Menu Principal](#top)

---

<a id="pt-visao"></a>
## 1. Escopo, Linhagem do Fork e Disciplina Anti-Zebra

[🇺🇸 Read this section in English](#en-overview) · [↑ Menu Principal](#top)

| Atributo | Valor Verificado |
| :--- | :--- |
| **Fork & Branch Base** | `garciarsdiego/capylabs-strata` · `feat/upstream-cherry-v5.2` a partir de `v5.1-3gpu-lab` (`349ea78d2`) |
| **Faixa Auditada no Upstream** | `Niko1221/Strata` `7f7dda380..7db50583b` (**235 commits auditados**) |
| **Frota de Validação (3 Arquiteturas)** | Desktop **2× RTX 5060 Ti 16 GB (`sm_120a`)** · Notebook **RTX 3060 6 GB (`sm_86`, `nb-3060`)** · Notebook **GTX 1060 6 GB (`sm_61`, `nb-1060`)** |
| **Modelos Testados** | `qwen4-tunadao-Q4_K_M-imatrix` (Desktop 128K `k8v4` PP2 `K=20`) · `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (Notebooks 64K `k8v4` / 128K `MFlashKV`) |
| **Regra de Port** | Cada mudança portada precisa passar por `cpu-check-native`, `check_cuda_spills.py` (0 spills nos 3 presets CUDA 13.3), `qsa_parity` (`sm_120a` + `sm_61`) e teste A/B ao vivo nas 3 GPUs antes de ser promovida para padrão ON. |

---

<a id="pt-portados"></a>
## 2. Mudanças Portadas e Política de Padrões

[🇺🇸 Read this section in English](#en-ported) · [↑ Menu Principal](#top)

### 2.1 Correções P0 de Confiabilidade e Corretude (Sempre Ativas por Padrão)

- **`a16119dac` (fix `EMPTY-0229` em `terminal/serve/frontend.py`):** `_quoted_think_end` passa a rastrear o estado de cercas de código (```` ``` ````), corrigindo respostas vazias no `GSQ-RCO-IQ3_XXS` quando ```` ``` ```` vem colado em `</think>`. Validado ao vivo nas 3 GPUs: Desktop **`244,6 tok/s`**, RTX 3060 **`62,5 tok/s`**, GTX 1060 **`39,5 tok/s`**.
- **`c1fb2a037`, `3da252681`, `f9fe657af`, `04d01fd56` (Web Monitor em `terminal/serve/web/app.js`):** guardas para decode de 1 token e correção de `NaN` no card *About*.
- **`15217da2d`, `9742b1922` (Resiliência do launcher no Windows):** retry de `WinError 32` no cleanup de arquivo de estado no shutdown (`terminal/strata_control/runtime.py`) + checagem `/health` contra engine morto antes de reuso (`terminal/strata_cli/launch/runner.py`).
- **`0ea01660b` + Fix Anti-Zebra (`generate.cpp`):** retry de OOM do DFlash 2 com janela reduzida (`df2_serve_win_cap` / `batch_df2_win_cap`), **rechando `ver.set_draft_probs(dprob.data(), T - 1)` dentro do loop solo de retry** para preservar `STRATA_VERIFY_TRUNC_TAU`.

### 2.2 Promovidos para Padrão ON (Após Validação A/B ao Vivo nas 3 GPUs)

| Switch / Variável | Estado Padrão | Arquitetura / Escopo | Impacto Medido e Opt-Out |
| :--- | :---: | :--- | :--- |
| **`STRATA_Q4_ELASTIC_IX`** | **ON** *(sempre que houver CUDA VMM)* | `--kv-grow` (`kv_mode == 0`) **E** `MFlashKV` (`kv_mode == 3`, `>= 64K`) via `ElasticPool` apenas para o indexador (`kvg.ix_only`) | 100% sem perda / bit-a-bit; empilhado com nosso `FP16 idx_pooled` (`STRATA_IDX_FP16=1`) + guarda `+64` blocos de cauda. Recuperou **+52 slots de experts (+60 MiB de VRAM)** em 128K `MFlashKV` **TANTO** na RTX 3060 (`2.909 → 2.961`) quanto na GTX 1060 (`2.699 → 2.751`), e **+17 slots** em 64K `k8v4` na RTX 3060 (`2.901 → 2.918`). Opt-out: `STRATA_Q4_ELASTIC_IX=0`. |
| **`STRATA_QSA_K8V4_TC`** | **ON** *(em `sm_80+`; ignorado com segurança na Pascal `sm_61`)* | Atenção de prompt `k8v4` com Tensor Core IMMA `m16n8k32` (`prompt_attn_i8v3_k8v4_kernel`, `HAS_RH1` estreitado para `G=12`) | **0 spills** em `sm_86` e `sm_120a`. **+7,2%** (`3.980,0 → 4.265,5 tok/s`) em 11,2K e **+11,8%** (`5.014,3 → 5.606,9 tok/s`) em 38,6K nas 2× RTX 5060 Ti com saída greedy idêntica; **+7,5%** (`1.184,0 → 1.273,2 tok/s`) em 20K na RTX 3060. Opt-out: `STRATA_QSA_K8V4_TC=0` ou `STRATA_EXACT=1`. |

### 2.3 Portados e Mantidos como Opt-In (Padrão OFF)

| Switch / Flag CLI | Estado Padrão | Arquitetura / Guardas | Motivo do Opt-In (Evidência Medida) |
| :--- | :---: | :--- | :--- |
| **`STRATA_QSA_LSA_SCAN=1`** *(PR 3.2, `STRATA_QSA_LSA_MIN_TOK=65536`)* | **OFF** | Indexador de 3 passagens sem materialização com template completo `FP16 idx_pooled` (`qsa_block_select_lsa_fp16`), `SORT_OUT=true` obrigatório (protege a busca binária do `MFlashKV` em `kv_stream.cu`), **0 spills** (`__launch_bounds__(128, 3)` + fallback SMEM `s_qh`) e fallback FP32 na `sm_61` (`12/12` paridade `mismatch=0, unsorted=0` em `sm_120a` e `sm_61`). | Verificado empiricamente que forçar `STRATA_QSA_LSA_MIN_TOK=16384` é **mais lento abaixo de 64K**: `5.368,6` vs. `5.606,9 tok/s` na 5060 Ti em 38,6K, e `158,6` vs. `209,0 tok/s` na GTX 1060 em 18,3K — validando o piso de `65536` e o opt-in. |
| **`STRATA_QSA_VERIFY_SHARE=1`** *(PR 3.1)* | **OFF** | Compartilhamento lossy de âncoras no verify (`M=2..9`) com escalarização `acc0`/`acc1` (`0` spills em `G=12`) e guarda estrita `kv_mode == 0 && !batch_rec_ && !tree_rec_`. | Empatou o decode em 38,6K no Desktop (`146,2` vs. `146,1 tok/s`, `78,7%` acc), mas **regrediu o decode em contexto curto (<32K)** na RTX 3060 (`89,2 → 83,0 tok/s` no `code512`), ficando opt-in OFF. |
| **`--prefill-yield-tokens N`** / **`STRATA_PREFILL_YIELD_TOKENS`** (`89fb25d6b`) | **OFF** | Yield de prefill em sub-blocos por orçamento de tokens ao lado de slots de decode (`prefill_yield.hpp`, com `STRATA_PREFILL_YIELD_TOKENS_EXACT=1`). | **`0%` de overhead em single-stream**; reduz latência p99 (ITL) sob `--serve --batch >= 2`. |

---

<a id="pt-excluidos"></a>
## 3. Exclusões Anti-Zebra Explícitas (~220+ Commits Upstream)

[🇺🇸 Read this section in English](#en-excluded) · [↑ Menu Principal](#top)

Para proteger nossa paridade nas 3 GPUs, orçamento zero-spill CUDA, pipeline GGUF + DFlash 2 e os limites de VRAM de `sm_86`/`sm_61`, **~220+ commits do upstream** foram explicitamente descartados:

- **`SpecMoEOff++`, `MoRE`, `Mirage PDL`, `S8_K`, `MonoMoE`, `dp4a S8_K`:** formatos exclusivos de `.strata` / `q4lite` incompatíveis com nossa engine GGUF (`IQ3_XXS` / `Q4_K_M` / `UD-Q4_K_XL`).
- **`Q4S` na engine principal (+5.100 LOC):** grande superfície de código para um formato de quantização não utilizado.
- **DFlash 2 sampled/rejection do `q4lite`:** nossa engine GGUF já executa DFlash 2 100% em GPU com `temp > 0` e `0 B` de logits D2H via `sampler.cu`.
- **`UniEP` / `STRATA_SPLIT_DFLASH2`:** conflita com nossa arquitetura PP2 WDDM (`K=20`, todos os 5 taps locais na GPU 1) com `SplitOverlapWorker`.
- **Grafos de decode em buckets `1.125 * 2^e`:** excluídos para proteger nossa correção v5.1 `nq <= 4` na `sm_86` e evitar explosão de **15–20× na VRAM dos grafos CUDA** em placas de 6 GB.
- **Clustering Ward (`067400028`):** lossy + introduz **512 B de stack spill**.
- **Strata Cache Bridge (`3b4c803c4`):** código morto (`0` chamadores).
- **Pins MTP de 7-Dec, SYCL / Metal / HIP / GUI Electron:** fora do escopo Windows 11 CUDA `sm_120a`/`sm_86`/`sm_61`.

---

<a id="pt-desktop"></a>
## 4. Benchmarks A/B no Desktop — 2× RTX 5060 Ti 16 GB (`sm_120a`)

[🇺🇸 Read this section in English](#en-desktop) · [↑ Menu Principal](#top)

Medidos ao vivo no **`qwen4-tunadao`** (`128K k8v4`, PP2 `K=20`, DFlash 2, `temperature=0`):

| Configuração / Braço | `short` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `prefill11k` (`11.209t`, `PP / dec`, `acc%`) | `prefill38k` (`38.587t`, `PP / dec`, `acc%`) | VRAM (GPU 0 / GPU 1) | Notas / Paridade de Texto |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`base-k8v4`** *(baseline v5.1)* | `213,2 / 124,8` *(53,6%)* | `328,4 / 258,7` *(85,4%)* | `3.980,0 / 167,5` *(69,2%)* | `5.014,3 / 140,9` *(55,7%)* | `13.761 / 13.438 MiB` | Baseline de referência |
| **`k8v4-tc`** *(v5.2 `STRATA_QSA_K8V4_TC=1`)* | — | — | **`4.265,5` (+7,2%)** / `149,7` | **`5.606,9` (+11,8%)** / **`146,1`** *(66,2%)* | `13.889 / 13.436 MiB` | **Texto greedy idêntico** |
| **`exact-p1`** *(`ELASTIC_IX + LSA@16K + K8V4_TC`)* | — | `255,5` dec *(86,8%)* | **`4.304,4` (+8,2%)** / `162,7` | `5.368,6 / 133,4` *(72,3%)* | — | **Texto greedy idêntico** *(LSA@16K menor em 38,6K)* |
| **`fast-vshare`** *(`+ VERIFY_SHARE=1`)* | — | — | `4.070,7 / 144,4` | `5.385,6 / 146,2` *(78,7%)* | `13.467 / 13.438 MiB` | Compartilhamento opt-in lossy |
| **Baseline `kv=int8`** *(checagem `think-code`)* | — | — | `4.163,5 / 151,7` | `5.184,8 / 141,2` | — | `think-code`: **`244,6 dec`** (`EMPTY-0229` PASS) |

---

<a id="pt-notebooks"></a>
## 5. Benchmarks A/B em Notebooks 6 GB — RTX 3060 (`sm_86`) e GTX 1060 (`sm_61`)

[🇺🇸 Read this section in English](#en-laptops) · [↑ Menu Principal](#top)

### 5.1 `nb-3060` — RTX 3060 Laptop 6 GB (`sm_86`, `GSQ-RCO-IQ3_XXS`, DFlash 2)

| Configuração / Braço | Slots VRAM (`Cache MiB`) | `short` (`PP / dec`) | `bench630` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `long20k` (`20.361t`, `PP / dec`, `acc%`) | Outros / VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`64K k8v4` base** | `2.901` | `76,9 / 54,9` | `625,2 / 70,2` | `98,1 / 89,2` *(82,9%)* | `1.184,0 / 44,9` | `think-code`: **`62,5 dec`** (`EMPTY-0229` OK) |
| **`64K k8v4 + ELASTIC_IX + LSA + K8V4_TC`** | **`2.918 (+17)`** | — | — | — | **`1.273,2 (+7,5%)`** / `38,8` | 100% lossless |
| **`64K k8v4 + VERIFY_SHARE (<32K)`** | `2.901` | `71,0 / 52,6` | `610,8 / 68,4` | `84,8 / 83,0` *(80,1%)* | — | Regressão `<32K` (`89,2 → 83,0`) |
| **`128K MFlashKV` base** | `2.909` (`3.301 MiB`) | — | `572,9 / 48,2` *(57,1%)* | — | `833,7 / 53,1` *(55,8%)* | Baseline de referência |
| **`128K MFlashKV + ELASTIC_IX + LSA`** | **`2.961 (+52)`** (`3.361 MiB`) | — | **`638,9 (+11,5%) / 54,4 (+12,9%)`** *(68,8%)* | — | `816,9` / **`57,9 (+9,0%)`** *(69,0%)* | **Abertura greedy idêntica**, `5.973 MiB` VRAM |

### 5.2 `nb-1060` — GTX 1060 6 GB (`sm_61` Pascal, `GSQ-RCO-IQ3_XXS`, `--ple-io direct`, CUDA 12.9)

| Configuração / Braço | Slots VRAM (`Cache MiB`) | `bench630` (`PP / dec`, `acc%`) | `code512` (`PP / dec`, `acc%`) | `long18k` (`18.329t`, `PP / dec`, `acc%`) | Memória & Notas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`64K MFlashKV` base** | `2.734` (`3.099 MiB`) | `214,7 / 28,5` | `55,9 / 39,1` *(81%)* | — | `think-code`: `49,7 / 39,5` *(89,1%, `EMPTY-0229` OK)* · RAM `19,8/31,8 GiB` |
| **`128K MFlashKV` base** | `2.699–2.701` (`3.059–3.061 MiB`) | `207,7 / 26,4` | — | **`209,0`** / `24,1` *(66%)* | RAM `20,0/31,8 GiB` |
| **`128K MFlashKV + ELASTIC_IX + LSA@16K`** | **`2.751 (+52)`** (`3.119 MiB`) | `200,5` / **`27,2 (+3,0%)`** *(68,6%)* | — | `158,6 / 22,6` *(72,1%)* | VRAM `5.789 MiB` *(LSA@16K confirma piso de 64K)* |

---

<a id="pt-gates"></a>
## 6. Gates Automatizados, Paridade e Tamanhos dos Binários

[🇺🇸 Read this section in English](#en-gates) · [↑ Menu Principal](#top)

- **Suíte Unitária CPU (`cpu-check-native`):** **241/241 PASS** (incluindo o novo `prefill_yield_test`).
- **Suíte Python & Web UI:** Python `unittest` **45/45 PASS** + `node --check terminal/serve/web/app.js` **OK**.
- **CUDA Register Spills (`tools/check_cuda_spills.py`, `tools/cuda_spill_baseline.json` intacto):** **0 violações** nos 3 presets CUDA 13.3 (`windows-sm120-only`, `windows-sm86-only`, `windows-dual-86-120`).
- **Paridade QSA LSA & Kernels (`qsa_parity`):** **0 falhas** **TANTO** na RTX 5060 Ti (`sm_120a`) quanto na GTX 1060 (`sm_61`) — **12/12** checagens exatas LSA FP32/FP16 com IDs ordenados (`mismatch=0, unsorted=0`).
- **Paridade PLE & Looped v3:** `ple_q5_dequant_test` **OK (igual bit-a-bit)** · `loop_v3_parity_test` **228/228 OK**.
- **Tamanhos dos Binários v5.2 Compilados:**
  - `strata-sm120.exe` (`windows-sm120-only`): **`52,36 MiB`**
  - `strata-rtx3060.exe` (`windows-sm86-only`): **`46,03 MiB`**
  - `strata-gtx1060.exe` (`windows-sm61-only`): **`47,33 MiB`**
  - `strata.exe` (`windows-dual-86-120`): **`133,44 MiB`**
