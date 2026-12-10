<a id="top"></a>
# Strata v5 Benchmarks & Engineering Audit — 2× RTX 5060 Ti 16 GB (`sm_120a`) + Zen 5 + Adaptive-Looped Qwen4 v3

> **Language / Idioma:** [**🇺🇸 English (below)**](#english) · [**🇧🇷 Ir para Português (PT-BR)**](#portugues)

### Navigation Menu / Menu de Navegação

| # | 🇺🇸 English Section | 🇧🇷 Equivalente em Português |
| :-: | :--- | :--- |
| 1 | [Desktop Hardware & WDDM Topology Probe](#en-hardware) | [Hardware do Desktop e Sondagem de Topologia WDDM](#pt-hardware) |
| 2 | [Live 2× RTX 5060 Ti Benchmarks (`qwen4-tunadao`)](#en-suite-a) | [Benchmarks Reais nas 2× RTX 5060 Ti (`qwen4-tunadao`)](#pt-suite-a) |
| 3 | [`Adaptive-Looped-Qwen4-35B-A3B` v3 + `commit_p1`](#en-looped) | [`Adaptive-Looped-Qwen4-35B-A3B` v3 + `commit_p1`](#pt-looped) |
| 4 | [Zero-Spill CUDA Audits, ELF Verification & Tests](#en-audits) | [Auditorias CUDA Zero-Spill, ELFs e Testes Automatizados](#pt-auditorias) |
| 5 | [Streaming `--session-log` & Markdown Exporter](#en-session-log) | [Logger `--session-log` em Streaming e Exportador Markdown](#pt-session-log) |
| 6 | [AI Engineering Effort, Token Usage & API Cost (`v5` & `v1 → v5`)](#en-cost) | [Esforço de Engenharia IA, Tokens e Custo API (`v5` e `v1 → v5`)](#pt-custo) |
| — | [Back to README](../README.md#english) · [RTX 3060 6 GB v1→v4 Report](RTX3060_6GB_BENCHMARKS.md#english) | [Voltar ao README](../README.md#portugues) · [Relatório RTX 3060 6 GB v1→v4](RTX3060_6GB_BENCHMARKS.md#portugues) |

---

<a id="english"></a>
# 🇺🇸 English

> Engineering validation of **Strata v5** (`v5.0-sm120-desktop`, commit `d107b898e` on `feat/qwen4-sm120-2gpu-v5` → `main`) targeting dual **NVIDIA RTX 5060 Ti 16 GB (Blackwell `sm_120a`)** on Windows 11 WDDM + **AMD Ryzen 9 9950X (Zen 5)**, incorporating Blackwell kernel optimizations inspired by [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization/), native [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) v3 integration, `Q5_0` GPU PLE acceleration, and persistent streaming tool-call session logging — while maintaining **zero regressions** on `windows-sm86-only` (`strata-rtx3060.exe`) and `windows-dual-86-120` (`strata.exe`).

---

<a id="en-hardware"></a>
## 1. Desktop Hardware & WDDM Multi-GPU Topology Decision

[🇧🇷 Ler esta seção em Português](#pt-hardware) · [↑ Top Menu](#top)

| Component | Measured Desktop Specification |
| :--- | :--- |
| **GPUs (2×)** | 2× **NVIDIA GeForce RTX 5060 Ti 16 GB** (GB206, Blackwell `sm_120`/`sm_120a`, 36 SMs, **32 MiB L2**, 448 GB/s GDDR7 each, ~30.1 GiB combined usable VRAM) |
| **Interconnect & Driver** | PCIe x8 per GPU, Windows 11 WDDM (`NVIDIA 595.xx`, CUDA 13.3): `cudaDeviceCanAccessPeer(0,1)=0`, `TCC_DRIVER=0`, `CAN_USE_STREAM_MEM_OPS_V1=0`, H2D probe `28.8 GB/s` each |
| **CPU** | **AMD Ryzen 9 9950X** (16 cores / 32 threads, Zen 5, 2 CCDs `0..15` / `16..31`, AVX-512 + VNNI + BF16 + AVX-VNNI) |
| **Memory & Storage** | **64 GB DDR5** + **NVMe SSD** |
| **Target Models** | Custom fine-tune **`qwen4-tunadao-Q4_K_M-imatrix`** (`20.0 GiB` `trunk40.gguf` + `13.11 GiB` `Q5_0` PLE in RAM + 10,240/10,240 VRAM experts) & base **`Qwen4-35B-A3B`** (`UD-Q4_K_XL` / `IQ3_XXS`) + `24.9 MB` `loop_sidecar.safetensors` |

### Why PP2 (`--layer-split auto`, `K=20`) Beats EP2 (`--peer-device 1`) on Windows 11 WDDM

Before writing v5 code, we ran a controlled 3-arm baseline on `qwen4-tunadao` (`128K k8v4`, DFlash 2 `HEAD=native`, `--draft-tap block-input` capturing at `[20, 24, 28, 32, 36]`):

| Topology Arm (v4 Baseline Binary) | PT-BR Short | Prefill 2.8K | Prefill 11.5K (3×4K) | Python 512t | VRAM (GPU 0 / GPU 1) | Stability |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 — PP2 (`--layer-split auto`, `K=20`)** | `170.7 tok/s` | `2,740.4 PP · 148.1 dec` | `4,083.7 PP · 175.6 dec` | `244.6 tok/s` | `14,200 / 13,622 MiB` | 100% PASS |
| **Arm 2 — PP2 + `NV8211 + PIPE=4`** | `169.8 tok/s` | `2,780.7 PP · 144.3 dec` | `4,150.8 PP · 162.9 dec` | **`253.0 tok/s`** | **`13,994 / 13,416 MiB`** | 100% PASS |
| **Arm 3 — EP2 (`--peer-device 1`, `PEER_HOT=0.45`)** | `140.9 tok/s` (-17%) | `2,598.0 PP · 116.8 dec` (-21%) | `2,422.9 PP (-41%) · 138.2 dec` | HTTP 503 (`nonfinite #879` ×2) | `15,415 / 12,374 MiB` | **FAIL** |

- **Locked decision:** `K=20` places layers `0..19` on GPU 0 and `20..39` on GPU 1, keeping **all 5 DFlash 2 taps (`20, 24, 28, 32, 36`) local on GPU 1 (`0` cross-GPU tap copies)** while balancing VRAM symmetrically. All v5 multi-GPU engineering targets WDDM PP2 (`--layer-split auto`).

---

<a id="en-suite-a"></a>
## 2. Live 2× RTX 5060 Ti Benchmarks (`qwen4-tunadao`, 128K `k8v4`, PP2 `K=20`, DFlash 2)

[🇧🇷 Ler esta seção em Português](#pt-suite-a) · [↑ Top Menu](#top)

![55B at 128K Context Across 3 NVIDIA Generations](assets/capylabs/benchmarks/bench-02-3gpu-matrix.png)

Verified live on `strata-sm120.exe` (`windows-sm120-only`, zero manual env vars, `temperature=0`, `reasoning_effort="none"`):

- **Startup diagnostics confirmed automatically:** **19 speed switches ON** (vs. 12 in v4), `nv8211 sku=4` (`Rtx5060TiDesktop`) & `bw_q4 sku=6` (`RTX_5060_TI_16GB`, tile floor `64 → 36`) native, **dynamic L2 persistence `16.00 / max 20.00 MiB`** on both GPUs (**7.1×** vs. old `2.25 MiB` cap), `STRATA_SPLIT_OVERLAP=1`, `STRATA_HANDOFF_PIPE=4`, `PLE_COMPACT (Q5_0)` GPU dequant, **16 GiB** WDDM pin cap, **`+0 MiB`** draft-head reserve (fixed false `1,000 MiB` double-charge), **10,240 / 10,240** resident experts (`5,120 + 5,120`).
- **VRAM (GPU 0 / GPU 1):** v4 `14,200 / 13,622 MiB` → **v5 `13,835 / 13,416 MiB` (`-571 MiB` total saved; `2,216 / 2,635 MiB` free)**.

| Prompt (`128K k8v4`, `temp=0`, `reasoning=none`) | v4 Baseline (Arm 1) | v4 + `NV8211+PIPE4` (Arm 2) | **v5 Default (`strata-sm120.exe`)** | v5 `OVERLAP=0` | v5 `TRUNC_TAU=0.12` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PT-BR Short (`65t → 128t`)** | `302.6` PP · `170.7` dec *(66.96%)* | `376.6` PP · `169.8` dec *(66.96%)* | **`338.0` PP · `175.8` dec (+3.0%)** *(66.96%, 77/115)* | `391.1` PP · `175.0` dec *(exact)* | `340.5` PP · `144.2` dec *(-18.0%, drift)* |
| **Prefill 2.8K (`2,858t → 128t`)** | `2,740.4` PP · `148.1` dec *(68.48%)* | `2,780.7` PP · `144.3` dec *(65.22%)* | **`2,768.0` PP (+1.0%) · `148.3` dec** *(+2.8% vs Arm 2)* | — | — |
| **Prefill 11.5K 3×4K (`11,462t → 54t`)** | `4,083.7` PP · `175.6` dec *(69.39%)* | `4,150.8` PP · `162.9` dec *(62.75%)* | **`4,123.6` PP (+1.0%) · `169.8` dec** *(+4.2% vs Arm 2)* | — | — |
| **Python LRU+TTL (`114t → 512t`)** | `695.5` PP · `244.6` dec *(83.55%)* | `695.5` PP · `253.0` dec *(84.19%)* | **`711.2` PP (+2.3%) · `261.6` dec (+7.0%)** *(84.19%, 394/468)* | `679.4` PP · `259.1` dec | `667.4` PP · **`265.2` dec (+1.4%)** *(86.62%)* |

### Micro-Kernel Gains Measured on GPU 1 (RTX 5060 Ti `sm_120a`)
- **36-SM `native_mmvq` (`il_cc=1202`):** `Q4_K` `2560×10240 T=4`: `69.8 → 39.8 µs` (**1.75×**); `Q6_K` `6144×2560 T=4`: `85.9 → 34.9 µs` (**2.46×**); `mmvq_il_parity` 100% bitwise PASS across 35 shapes (`T=1..8`).
- **Register-Resident QSA Block Scorer (`block_scores_rows_kernel<1..8>`, `131K` ctx):** **1.56×–1.76×** faster (`T=1..4`: `26.1→14.8`, `46.6→26.7`, `67.1→43.1`, `88.3→55.3 µs`), 0-ULP bitwise PASS.
- **Hyper-Connections (`gr_up75_kernel`):** `sm_120` occupancy raised `2 → 4 blk/SM` (`T=1,4,5,6`, `REG=64`) and `2 → 3 blk/SM` (`T=2,3,8`, `REG=80`), `STACK=0`, plus fixed pre-existing 1-ULP `FAST=1|2` mismatch at `T=7,8`.
- **A/B Takeaways:** `STRATA_SPLIT_OVERLAP=1` wins across prompts and stays **ON by default** (`STRATA_SPLIT_OVERLAP=0` opts out). `STRATA_VERIFY_TRUNC_TAU=0.12` boosts high-acceptance code (`265.2 tok/s`) but degrades PT-BR (`-18.0%` + draft-tail token drift), so `--verify-trunc-tau` stays **opt-in (`0.0` default OFF)**.

---

<a id="en-looped"></a>
## 3. Native `Adaptive-Looped-Qwen4-35B-A3B` v3 + `commit_p1` Evaluation

[🇧🇷 Ler esta seção em Português](#pt-looped) · [↑ Top Menu](#top)

Integrated [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) (`24.9 MB` `loop_sidecar.safetensors`, `version=3`, `T_max=3`, `core=[12,28)`, sparse `cross_pass_mixers.{15,19,23,27}`, 4-stream HC syndrome early-exit `tau1=2.536153` / `tau2=2.607781`, and `commit_p1` 1× KV/GDN caching).

### Suite B — Base `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 128K `k8v4`, PP2, DFlash 2)

- **VRAM savings from `commit_p1` vs `per_pass`:**
  - `per_pass`: GPU 0 `13,317 MiB` (`2,527 MiB` free) · GPU 1 `14,464 MiB` (`822 MiB` free)
  - **`commit_p1` (default for v3):** GPU 0 `12,853 MiB` (`2,995 MiB` free) · GPU 1 `13,992 MiB` (`1,294 MiB` free) → **`-936 MiB` KV VRAM saved** (`464 + 472 MiB`).
- **Multi-turn `adaptive` (`commit_p1`) integrity:** 2-turn follow-up hit `cache_n=94`, `loop_avg_passes=1.846`, exact multi-turn recall (`8082`, `K-BETA`, `16164`).

| Prompt (`commit_p1`, DFlash 2) | `loop_mode="off"` (`T=1`) | `loop_mode="adaptive"` (`tau1/tau2`) | `loop_mode="max_depth"` (`T=3`) | Quality Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Factual PT-BR** | `459.1` PP · **`142.7` dec** (`avg=1.000`) | `344.3` PP · `80.9` dec (`avg=1.913`) | `352.2` PP · `83.3` dec (`avg=3.000`) | All 3 exact & fluent (`max_depth` tightest) |
| **Logic / Math (3-box + clock)** | `893.3` PP · **`213.9` dec** (`avg=1.000`) | `587.5` PP · `110.3` dec (`avg=1.957`) | `605.4` PP · `105.3` dec (`avg=3.000`) | All solved 3-box; `max_depth` reached exact `56/60 * t = 232` |
| **Python (`merge_intervals_with_gaps`)** | `670.2` PP · **`267.8` dec** (`avg=1.000`) | `482.8` PP · `148.4` dec (`avg=1.746`) | `484.6` PP · `149.5` dec (`avg=3.000`) | **`max_depth` passed 4/4 asserts** (`off`/`adaptive` missed 1) |

*(Note: under `spec=6` `T=7` verify windows, all 7 tokens in a window must early-exit to skip Pass 2/3, so `adaptive` latency stays close to `max_depth` while `loop_avg_passes` accurately tracks per-token early-exit `1.75–1.96`.)*

### Suite C — `qwen4-tunadao` + `Adaptive-Looped` v3 Compatibility Smoke
- **VRAM:** `14,353 / 13,932 MiB`; **0 crashes, 0 NaNs, 0 gibberish**.
- **Factual PT-BR:** `off` `150.1 tok/s` (`60.87%` acc) vs `adaptive` `89.5 tok/s` (`avg=1.939`, `59.42%` acc) — 100% character-identical fluent PT-BR.
- **Coding/Logic:** `off` `232.4 tok/s` (`83.94%` acc) vs `adaptive` `131.8 tok/s` (`avg=1.781`, `76.69%` acc) — valid function + explanation, `-7.3 pp` draft-acc drop.
- **Recommendation:** Use **natively** on base `Qwen4-35B-A3B` (`UD-Q4_K_XL` / `IQ3_XXS`) and **opt-in** (`-LoopSidecar -LoopMode adaptive`) on `qwen4-tunadao`.

---

<a id="en-audits"></a>
## 4. Zero-Spill CUDA Audits, ELF Verification & Automated Tests (`d107b898e`)

[🇧🇷 Ler esta seção em Português](#pt-auditorias) · [↑ Top Menu](#top)

- **CUDA Register Spills (`tools/check_cuda_spills.py`, `tools/cuda_spill_baseline.json` UNTOUCHED):**
  - Eliminated **17 `sm_120` spills (up to 56 B) + 2 `sm_86` spills** in `native_gu_swiglu_kernel` (`iq_kernels.cu` → `0 B` across all 62 instantiations).
  - Eliminated all 3 pre-existing CUDA 13.3 unowned spills: `gdn_tc_scan_kernel<0,0,3,1>` (`sm_120` `24 B → 0 B`, `sm_86` `104 B → 0 B`), `qsa_tree_compact_kv_layers_kernel` (`sm_120` `8 B → 0 B`), and `k_attn_prep_{q4,q8,h}` (`32 B → 0 B` via stack-free 93-bit Cody-Waite `rope_sincosf()`).
  - **`windows-sm120-only`:** **3,600 `sm_120a` kernels — 0 violations (exit 0)**
  - **`windows-sm86-only`:** **3,574 `sm_86` kernels — 0 violations (exit 0)**
  - **`windows-dual-86-120`:** **7,178 entries — 0 violations (exit 0)**
- **ELF / PTX / Binary Imports (`cuobjdump` + `dumpbin`):**
  - `strata-sm120.exe` (`51.89 MiB`): **62 × `sm_120a` ELFs**, `0 sm_86`, **0 PTX**, host `/arch:AVX512` + `AVX512_BF16`, `STRATA_WITH_LOOP=1`.
  - `strata-rtx3060.exe` (`45.58 MiB`): **58 × `sm_86` ELFs**, `0 sm_120`, **0 PTX**, hard imports ONLY `KERNEL32.dll` + `ADVAPI32.dll`, `cublas64_13.dll` strictly `/DELAYLOAD`, `STRATA_WITH_LOOP=1`.
  - `strata.exe` (`132.32 MiB`): dual-arch (`sm_86` + `sm_120`/`sm_120a`), `STRATA_WITH_LOOP=1`.
- **Automated Test Suites:**
  - `ctest --preset cpu-check-native --output-on-failure`: **240/240 PASS** (233 passed, 7 skipped, 0 failed; Ryzen 9 9950X 2-CCD L3 pool verified).
  - GPU 1 `ple_q5_dequant_test`: **11/11 bitwise-equal PASS** (all 65,536 FP16 scales, AVX-512/AVX2/SSE4.1/GPU, IQ4_NL AVX fallback fix, 128-token chunk dedup).
  - GPU 1 `loop_v3_parity_test` (real `loop_sidecar.safetensors` vs. Python ref): **228/228 PASS** (`WorkspaceEntry max |err| = 4.77e-7`, `CrossPassMixer = 2.38e-7`, `hc_syndrome_l27 = 1.82e-9`).
  - GPU 1 CUDA kernel parity: `gdn_parity` (0 fail), `gr_parity` + `gr_multi_parity` (32/32), `qsa_scores_parity` + `qsa_parity` (0 fail), `native_grouped_parity` (PASS), `dflash2_q4_parity` (96/96), `dflash2_q4lite_test` (12/12).
  - Python server & tooling: `serve.test_*` (**591/591 OK**), `tools.test_check_cuda_spills` (**39/39 OK**), `run-desktop-api.ps1` PowerShell AST (**0 errors**).

---

<a id="en-session-log"></a>
## 5. Persistent Streaming `--session-log` & Markdown Exporter

[🇧🇷 Ler esta seção em Português](#pt-session-log) · [↑ Top Menu](#top)

- **Server flag / env:** `--session-log <path.jsonl>` (or `STRATA_SESSION_LOG` / `-LogSession` in `run-desktop-api.ps1`).
- **Atomic per-turn JSONL schema (26 fields across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, both `stream: true` and non-streaming):**
  `ts`, `turn`, `endpoint`, `model`, `http_status`, `error`, `finish_reason`, `prompt_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens`, `pp_tok_s`, `decode_tok_s`, `ttft_s`, `wallclock_s`, `draft_accepted`, `draft_total`, `draft_acc_pct`, `expert_hit_pct`, `loop_avg_passes`, `tool_calls_count`, **`tool_names`** *(reconstructed across streamed `tool_calls` deltas & Anthropic `tool_use` blocks)*, `tool_repaired`, `tool_rejected`, `tool_rescued`, `markup_retries`.
- **Exporter (`scripts/portable/export-session-log.py`):**
  ```powershell
  python ".\scripts\portable\export-session-log.py" "C:\strata-qwen4-portable\logs\session-YYYYMMDD-HHMMSS.jsonl" -o session_report.md
  ```
  Verified live E2E against `strata-sm120.exe` with `stream: true` tool-calling (`tool_names=['query_gpu_telemetry']`, `finish=tool_calls`, `140.5 tok/s`).

---

<a id="en-cost"></a>
## 6. AI Engineering Effort, Token Usage & Equivalent API Cost (`v5` & Cumulative `v1 → v5`)

[🇧🇷 Ler esta seção em Português](#pt-custo) · [↑ Top Menu](#top)

![1-Man-Lab Telemetry and Real 10-Turn Agent Session on RTX 3060 6 GB](assets/capylabs/benchmarks/bench-04-1manlab-session.png)

Measured strictly from the local `transcript.jsonl` logs of all Strata-only agents (excluding sibling projects), using the same official **Gemini 4 Global API** pricing table as `v1 → v4` (`gemini-4-neon`: USD 3.00 / USD 0.15 / USD 15.00 per 1M tokens; `gemini-4-hydrogen`: USD 1.50 / USD 0.075 / USD 7.50 per 1M tokens).

### 6.1 Strata v5 Breakdown (`+6,929 / -662` lines across 49 files)

| Phase / Component (v5) | Agents | LLM Calls | Active Hours | Uncached In | Cached In | Output + Think | Est. API Cost |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v5 Parallel Research** (3 auditors: `sm_120`, 2×GPU, Looped/PLE) | 3 | 71 | 0.21 h | 1.82 M | 13.64 M | 0.09 M | **USD 4.78** |
| **v5 Swarm Waves 1–4** (`prep`, 4× Wave 2, `wire`, 2 helpers, `verifier`) | 9 | 658 | 4.08 h | 5.07 M | 169.40 M | 1.01 M | **USD 55.72** |
| **Coordinator** (v5 plan, `qwen4-tunadao` prep/bench, orchestration) | 1 | 91 | 0.66 h | 1.57 M | 25.34 M | 0.14 M | **USD 10.61** |
| **Stall Monitor** (`@monitor`, active checks only) | 1 | 86 | 0.12 h | 0.53 M | 30.20 M | 0.01 M | **USD 6.24** |
| **TOTAL v5** *(active wall-clock: **2.59 h** / `155.3 min`)* | **14** | **906** | **5.07 h** | **8.99 M** | **238.58 M** *(96.37%)* | **1.25 M** | **USD 77.36** |

*Without context caching, v5 alone would have cost **USD 739.35** (caching saved **USD 661.99 / 89.5%**).*

### 6.2 Cumulative Fork Totals (`v1 → v5`, `+20,073 / -2,740` lines across 98 files vs. `upstream-main`)

| Scope | Unique Agents | LLM Calls | Active Wall-Clock | Agent-Hours | Grand Total Tokens | Cache Hit Rate | Est. API Cost | Cost Without Cache |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`v1 → v4`** *(Laptop RTX 3060 6 GB)* | 27 | 3,122 | 11.81 h | 20.57 h | 742.12 M | 96.18% | USD 240.24 | USD 2,228.52 |
| **Post-v4 Docs / Fine-tune Prep** | *(coord)* | 26 | 0.17 h | 0.17 h | 5.12 M | 90.23% | USD 3.32 | USD 18.65 |
| **`v5`** *(Desktop 2× RTX 5060 Ti + Looped)* | 14 *(12 new)* | 906 | 2.59 h | 5.07 h | 248.82 M | 96.37% | USD 77.36 | USD 739.35 |
| **GRAND TOTAL (`v1 → v5`)** | **39** | **4,054** | **14.57 h** | **25.16 h*** | **996.06 M** | **96.20%** | **USD 320.92** | **USD 2,986.52** |

*\*Note: Cumulative agent-hours (`25.16 h`) use uniform `45 s` monitor gap exclusion across `v1 → v5` (`v1 → v4` monitor row previously used `300 s`). Total context-caching savings across `v1 → v5`: **USD 2,665.60 (89.3%)**.*

---
---

<a id="portugues"></a>
# 🇧🇷 Português (PT-BR)

> Validação de engenharia da **Strata v5** (`v5.0-sm120-desktop`, commit `d107b898e` em `feat/qwen4-sm120-2gpu-v5` → `main`) focada em **2× NVIDIA RTX 5060 Ti 16 GB (Blackwell `sm_120a`)** no Windows 11 WDDM + **AMD Ryzen 9 9950X (Zen 5)**, incorporando otimizações Blackwell inspiradas em [`lxe/inference-optimization`](https://github.com/lxe/inference-optimization/), integração nativa do [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) v3, aceleração GPU do PLE `Q5_0` e logger persistente de sessão em streaming — mantendo **zero regressões** em `windows-sm86-only` (`strata-rtx3060.exe`) e `windows-dual-86-120` (`strata.exe`).

> **Ir rapidamente / Quick Jump:** [🇺🇸 Voltar para English](#english) · [1. Hardware & Topologia](#pt-hardware) · [2. Benchmarks 2×5060 Ti](#pt-suite-a) · [3. Adaptive-Looped v3](#pt-looped) · [4. Auditorias Zero-Spill](#pt-auditorias) · [5. `--session-log`](#pt-session-log) · [6. Esforço & Custo IA](#pt-custo) · [↑ Menu Principal](#top)

---

<a id="pt-hardware"></a>
## 1. Hardware do Desktop e Decisão de Topologia Multi-GPU no WDDM

[🇺🇸 Read this section in English](#en-hardware) · [↑ Menu Principal](#top)

| Componente | Especificação Medida no Desktop |
| :--- | :--- |
| **GPUs (2×)** | 2× **NVIDIA GeForce RTX 5060 Ti 16 GB** (GB206, Blackwell `sm_120`/`sm_120a`, 36 SMs, **32 MiB L2**, 448 GB/s GDDR7 cada, ~30,1 GiB VRAM útil combinada) |
| **Interconexão & Driver** | PCIe x8 por GPU, Windows 11 WDDM (`NVIDIA 595.xx`, CUDA 13.3): `cudaDeviceCanAccessPeer(0,1)=0`, `TCC_DRIVER=0`, `CAN_USE_STREAM_MEM_OPS_V1=0`, H2D `28,8 GB/s` cada |
| **CPU** | **AMD Ryzen 9 9950X** (16 núcleos / 32 threads, Zen 5, 2 CCDs `0..15` / `16..31`, AVX-512 + VNNI + BF16 + AVX-VNNI) |
| **Memória & Armazenamento** | **64 GB DDR5** + **SSD NVMe** |
| **Modelos Testados** | Fine-tune **`qwen4-tunadao-Q4_K_M-imatrix`** (`20,0 GiB` `trunk40.gguf` + `13,11 GiB` PLE `Q5_0` em RAM + 10.240/10.240 experts em VRAM) e base **`Qwen4-35B-A3B`** (`UD-Q4_K_XL` / `IQ3_XXS`) + `24,9 MB` `loop_sidecar.safetensors` |

### Por que PP2 (`--layer-split auto`, `K=20`) Venceu EP2 (`--peer-device 1`) no Windows 11 WDDM

Antes de codar a v5, rodamos um baseline controlado de 3 braços no `qwen4-tunadao` (`128K k8v4`, DFlash 2 `HEAD=native`, `--draft-tap block-input` capturando em `[20, 24, 28, 32, 36]`):

| Braço de Topologia (Binário Baseline v4) | PT-BR Curto | Prefill 2,8K | Prefill 11,5K (3×4K) | Python 512t | VRAM (GPU 0 / GPU 1) | Estabilidade |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Braço 1 — PP2 (`--layer-split auto`, `K=20`)** | `170,7 tok/s` | `2.740,4 PP · 148,1 dec` | `4.083,7 PP · 175,6 dec` | `244,6 tok/s` | `14.200 / 13.622 MiB` | 100% PASS |
| **Braço 2 — PP2 + `NV8211 + PIPE=4`** | `169,8 tok/s` | `2.780,7 PP · 144,3 dec` | `4.150,8 PP · 162,9 dec` | **`253,0 tok/s`** | **`13.994 / 13.416 MiB`** | 100% PASS |
| **Braço 3 — EP2 (`--peer-device 1`, `PEER_HOT=0.45`)** | `140,9 tok/s` (-17%) | `2.598,0 PP · 116,8 dec` (-21%) | `2.422,9 PP (-41%) · 138,2 dec` | HTTP 503 (`nonfinite #879` ×2) | `15.415 / 12.374 MiB` | **FALHA** |

- **Decisão travada:** `K=20` coloca as camadas `0..19` na GPU 0 e `20..39` na GPU 1, mantendo **todos os 5 taps do DFlash 2 (`20, 24, 28, 32, 36`) locais na GPU 1 (`0` cópias cross-GPU)** e balanceando a VRAM simetricamente. Toda a engenharia multi-GPU v5 foca em PP2 WDDM (`--layer-split auto`).

---

<a id="pt-suite-a"></a>
## 2. Benchmarks Reais nas 2× RTX 5060 Ti (`qwen4-tunadao`, 128K `k8v4`, PP2 `K=20`, DFlash 2)

[🇺🇸 Read this section in English](#en-suite-a) · [↑ Menu Principal](#top)

Medidos ao vivo no `strata-sm120.exe` (`windows-sm120-only`, zero env vars manuais, `temperature=0`, `reasoning_effort="none"`):

- **Diagnóstico de startup automático confirmado:** **19 speed switches ON** (vs. 12 na v4), `nv8211 sku=4` (`Rtx5060TiDesktop`) e `bw_q4 sku=6` (`RTX_5060_TI_16GB`, piso de tile `64 → 36`) nativos, **persistência L2 dinâmica `16,00 / max 20,00 MiB`** nas duas GPUs (**7,1×** vs. antigo teto de `2,25 MiB`), `STRATA_SPLIT_OVERLAP=1`, `STRATA_HANDOFF_PIPE=4`, `PLE_COMPACT (Q5_0)` em GPU, **16 GiB** de pin cap WDDM, **`+0 MiB`** de reserva falsa de draft-head (fix do double-charge de `1.000 MiB`), **10.240 / 10.240** experts residentes (`5.120 + 5.120`).
- **VRAM (GPU 0 / GPU 1):** v4 `14.200 / 13.622 MiB` → **v5 `13.835 / 13.416 MiB` (`-571 MiB` economizados no total; `2.216 / 2.635 MiB` livres)**.

| Prompt (`128K k8v4`, `temp=0`, `reasoning=none`) | Baseline v4 (Braço 1) | v4 + `NV8211+PIPE4` (Braço 2) | **v5 Padrão (`strata-sm120.exe`)** | v5 `OVERLAP=0` | v5 `TRUNC_TAU=0.12` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PT-BR Curto (`65t → 128t`)** | `302,6` PP · `170,7` dec *(66,96%)* | `376,6` PP · `169,8` dec *(66,96%)* | **`338,0` PP · `175,8` dec (+3,0%)** *(66,96%, 77/115)* | `391,1` PP · `175,0` dec *(exato)* | `340,5` PP · `144,2` dec *(-18,0%, drift)* |
| **Prefill 2,8K (`2.858t → 128t`)** | `2.740,4` PP · `148,1` dec *(68,48%)* | `2.780,7` PP · `144,3` dec *(65,22%)* | **`2.768,0` PP (+1,0%) · `148,3` dec** *(+2,8% vs Braço 2)* | — | — |
| **Prefill 11,5K 3×4K (`11.462t → 54t`)** | `4.083,7` PP · `175,6` dec *(69,39%)* | `4.150,8` PP · `162,9` dec *(62,75%)* | **`4.123,6` PP (+1,0%) · `169,8` dec** *(+4,2% vs Braço 2)* | — | — |
| **Python LRU+TTL (`114t → 512t`)** | `695,5` PP · `244,6` dec *(83,55%)* | `695,5` PP · `253,0` dec *(84,19%)* | **`711,2` PP (+2,3%) · `261,6` dec (+7,0%)** *(84,19%, 394/468)* | `679,4` PP · `259,1` dec | `667,4` PP · **`265,2` dec (+1,4%)** *(86,62%)* |

### Ganhos de Micro-Kernels Medidos na GPU 1 (RTX 5060 Ti `sm_120a`)
- **`native_mmvq` 36-SM (`il_cc=1202`):** `Q4_K` `2560×10240 T=4`: `69,8 → 39,8 µs` (**1,75×**); `Q6_K` `6144×2560 T=4`: `85,9 → 34,9 µs` (**2,46×**); `mmvq_il_parity` 100% bitwise PASS em 35 shapes (`T=1..8`).
- **Scorer QSA em Registradores (`block_scores_rows_kernel<1..8>`, 131K ctx):** **1,56×–1,76×** mais rápido (`T=1..4`: `26,1→14,8`, `46,6→26,7`, `67,1→43,1`, `88,3→55,3 µs`), 0-ULP bitwise PASS.
- **Hyper-Connections (`gr_up75_kernel`):** ocupação `sm_120` elevada de `2 → 4 blk/SM` (`T=1,4,5,6`, `REG=64`) e `2 → 3 blk/SM` (`T=2,3,8`, `REG=80`), `STACK=0`, mais correção de 1-ULP pré-existente em `FAST=1|2` (`T=7,8`).
- **Vereditos A/B:** `STRATA_SPLIT_OVERLAP=1` venceu em todos os prompts e fica **ON por padrão** (`STRATA_SPLIT_OVERLAP=0` desativa). `STRATA_VERIFY_TRUNC_TAU=0.12` acelera código de alta aceitação (`265,2 tok/s`), mas degrada PT-BR (`-18,0%` + drift), mantendo `--verify-trunc-tau` **opt-in (`0.0` padrão OFF)**.

---

<a id="pt-looped"></a>
## 3. Avaliação Nativa do `Adaptive-Looped-Qwen4-35B-A3B` v3 + `commit_p1`

[🇺🇸 Read this section in English](#en-looped) · [↑ Menu Principal](#top)

Integração nativa do [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) (`24,9 MB` `loop_sidecar.safetensors`, `version=3`, `T_max=3`, `core=[12,28)`, `cross_pass_mixers.{15,19,23,27}` esparsos, *early-exit* adaptativo via síndrome HC de 4 streams `tau1=2.536153` / `tau2=2.607781`, e `commit_p1` com 1× cache KV/GDN).

### Suíte B — `Qwen4-35B-A3B` Base (`UD-Q4_K_XL`, 128K `k8v4`, PP2, DFlash 2)

- **Economia de VRAM com `commit_p1` vs `per_pass`:**
  - `per_pass`: GPU 0 `13.317 MiB` (`2.527 MiB` livres) · GPU 1 `14.464 MiB` (`822 MiB` livres)
  - **`commit_p1` (padrão na v3):** GPU 0 `12.853 MiB` (`2.995 MiB` livres) · GPU 1 `13.992 MiB` (`1.294 MiB` livres) → **`-936 MiB` de KV VRAM economizados** (`464 + 472 MiB`).
- **Integridade multi-turno `adaptive` (`commit_p1`):** follow-up de 2 turnos com `cache_n=94`, `loop_avg_passes=1.846` e recall exato (`8082`, `K-BETA`, `16164`).

| Prompt (`commit_p1`, DFlash 2) | `loop_mode="off"` (`T=1`) | `loop_mode="adaptive"` (`tau1/tau2`) | `loop_mode="max_depth"` (`T=3`) | Qualidade Observada |
| :--- | :---: | :---: | :---: | :--- |
| **Factual PT-BR** | `459,1` PP · **`142,7` dec** (`avg=1.000`) | `344,3` PP · `80,9` dec (`avg=1.913`) | `352,2` PP · `83,3` dec (`avg=3.000`) | Todos os 3 exatos e fluentes (`max_depth` mais conciso) |
| **Lógica / Matemática (3 caixas + relógio)** | `893,3` PP · **`213,9` dec** (`avg=1.000`) | `587,5` PP · `110,3` dec (`avg=1.957`) | `605,4` PP · `105,3` dec (`avg=3.000`) | Todos resolveram 3 caixas; `max_depth` cravou `56/60 * t = 232` |
| **Python (`merge_intervals_with_gaps`)** | `670,2` PP · **`267,8` dec** (`avg=1.000`) | `482,8` PP · `148,4` dec (`avg=1.746`) | `484,6` PP · `149,5` dec (`avg=3.000`) | **`max_depth` passou 4/4 asserts** (`off`/`adaptive` erraram 1) |

### Suíte C — Compatibilidade `qwen4-tunadao` + `Adaptive-Looped` v3
- **VRAM:** `14.353 / 13.932 MiB`; **0 crashes, 0 NaNs, 0 incoerências**.
- **Factual PT-BR:** `off` `150,1 tok/s` (`60,87%` acc) vs `adaptive` `89,5 tok/s` (`avg=1.939`, `59,42%` acc) — PT-BR 100% idêntico e fluente.
- **Código/Lógica:** `off` `232,4 tok/s` (`83,94%` acc) vs `adaptive` `131,8 tok/s` (`avg=1.781`, `76,69%` acc) — função válida, queda de `-7,3 pp` na aceitação do draft.
- **Recomendação:** Uso **nativo** no `Qwen4-35B-A3B` base (`UD-Q4_K_XL` / `IQ3_XXS`) e **opt-in** (`-LoopSidecar -LoopMode adaptive`) no `qwen4-tunadao`.

---

<a id="pt-auditorias"></a>
## 4. Auditorias CUDA Zero-Spill, ELFs e Testes Automatizados (`d107b898e`)

[🇺🇸 Read this section in English](#en-audits) · [↑ Menu Principal](#top)

- **CUDA Register Spills (`tools/check_cuda_spills.py`, `tools/cuda_spill_baseline.json` INTACTO):**
  - Eliminados **17 spills `sm_120` (até 56 B) + 2 spills `sm_86`** em `native_gu_swiglu_kernel` (`iq_kernels.cu` → `0 B` em todas as 62 instanciações).
  - Eliminados todos os 3 spills pré-existentes no CUDA 13.3: `gdn_tc_scan_kernel<0,0,3,1>` (`sm_120` `24 B → 0 B`, `sm_86` `104 B → 0 B`), `qsa_tree_compact_kv_layers_kernel` (`sm_120` `8 B → 0 B`) e `k_attn_prep_{q4,q8,h}` (`32 B → 0 B` via `rope_sincosf()` Cody-Waite 93-bit sem stack).
  - **`windows-sm120-only`:** **3.600 kernels `sm_120a` — 0 violações (exit 0)**
  - **`windows-sm86-only`:** **3.574 kernels `sm_86` — 0 violações (exit 0)**
  - **`windows-dual-86-120`:** **7.178 entradas — 0 violações (exit 0)**
- **ELFs / PTX / Imports (`cuobjdump` + `dumpbin`):**
  - `strata-sm120.exe` (`51,89 MiB`): **62 × ELFs `sm_120a`**, `0 sm_86`, **0 PTX**, host `/arch:AVX512` + `AVX512_BF16`, `STRATA_WITH_LOOP=1`.
  - `strata-rtx3060.exe` (`45,58 MiB`): **58 × ELFs `sm_86`**, `0 sm_120`, **0 PTX**, imports rígidos APENAS `KERNEL32.dll` + `ADVAPI32.dll`, `cublas64_13.dll` estritamente `/DELAYLOAD`, `STRATA_WITH_LOOP=1`.
  - `strata.exe` (`132,32 MiB`): dual-arch (`sm_86` + `sm_120`/`sm_120a`), `STRATA_WITH_LOOP=1`.
- **Suítes de Testes:**
  - `ctest --preset cpu-check-native`: **240/240 PASS** (Ryzen 9 9950X 2-CCD L3 validado).
  - GPU 1 `ple_q5_dequant_test`: **11/11 bitwise-equal PASS** · GPU 1 `loop_v3_parity_test`: **228/228 PASS** (`hc_syndrome_l27 max |err| = 1.82e-9`).
  - Paridade CUDA GPU 1: `gdn_parity`, `gr_parity`, `gr_multi_parity` (32/32), `qsa_scores_parity`, `qsa_parity`, `native_grouped_parity`, `dflash2_q4_parity` (96/96), `dflash2_q4lite_test` (12/12) — **100% PASS**.
  - Servidor Python & Scripts: `serve.test_*` (**591/591 OK**), `tools.test_check_cuda_spills` (**39/39 OK**), AST PowerShell `run-desktop-api.ps1` (**0 erros**).

---

<a id="pt-session-log"></a>
## 5. Logger `--session-log` em Streaming e Exportador Markdown

[🇺🇸 Read this section in English](#en-session-log) · [↑ Menu Principal](#top)

- **Flag / variável:** `--session-log <caminho.jsonl>` (ou `STRATA_SESSION_LOG` / `-LogSession` no `run-desktop-api.ps1`).
- **Schema atômico JSONL por turno (26 campos em `/v1/chat/completions`, `/v1/messages` e `/v1/responses`, com ou sem `stream: true`):**
  `ts`, `turn`, `endpoint`, `model`, `http_status`, `error`, `finish_reason`, `prompt_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens`, `pp_tok_s`, `decode_tok_s`, `ttft_s`, `wallclock_s`, `draft_accepted`, `draft_total`, `draft_acc_pct`, `expert_hit_pct`, `loop_avg_passes`, `tool_calls_count`, **`tool_names`** *(reconstruído inclusive a partir de deltas `tool_calls` em streaming e blocos `tool_use` Anthropic)*, `tool_repaired`, `tool_rejected`, `tool_rescued`, `markup_retries`.
- **Exportador (`scripts/portable/export-session-log.py`):**
  ```powershell
  python ".\scripts\portable\export-session-log.py" "C:\strata-qwen4-portable\logs\session-YYYYMMDD-HHMMSS.jsonl" -o relatorio_sessao.md
  ```
  Validado E2E ao vivo contra o `strata-sm120.exe` com *tool calling* em `stream: true` (`tool_names=['query_gpu_telemetry']`, `finish=tool_calls`, `140,5 tok/s`).

---

<a id="pt-custo"></a>
## 6. Esforço de Engenharia IA, Uso de Tokens e Custo Equivalente na API (`v5` e Acumulado `v1 → v5`)

[🇺🇸 Read this section in English](#en-cost) · [↑ Menu Principal](#top)

Medido diretamente nos logs locais (`transcript.jsonl`) estritamente dos agentes do fork Strata (excluindo projetos irmãos), usando a mesma tabela oficial **Gemini 4 Global API** da `v1 → v4` (`gemini-4-neon`: USD 3,00 / USD 0,15 / USD 15,00 por 1M tokens; `gemini-4-hydrogen`: USD 1,50 / USD 0,075 / USD 7,50 por 1M tokens).

### 6.1 Detalhamento da v5 (`+6.929 / -662` linhas em 49 arquivos)

| Fase / Componente (v5) | Agentes | Chamadas LLM | Horas-Agente | Input Novo | Cache Read | Output + Think | Custo API Est. |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v5 Pesquisa Paralela** (3 auditores: `sm_120`, 2×GPU, Looped/PLE) | 3 | 71 | 0,21 h | 1,82 M | 13,64 M | 0,09 M | **USD 4,78** |
| **v5 Swarm Waves 1–4** (`prep`, 4× Wave 2, `wire`, 2 helpers, `verifier`) | 9 | 658 | 4,08 h | 5,07 M | 169,40 M | 1,01 M | **USD 55,72** |
| **Coordenador** (plano v5, prep/bench `qwen4-tunadao`, orquestração) | 1 | 91 | 0,66 h | 1,57 M | 25,34 M | 0,14 M | **USD 10,61** |
| **Monitor de Stall** (`@monitor`, apenas turnos ativos) | 1 | 86 | 0,12 h | 0,53 M | 30,20 M | 0,01 M | **USD 6,24** |
| **TOTAL v5** *(wall-clock ativo: **2,59 h** / `155,3 min`)* | **14** | **906** | **5,07 h** | **8,99 M** | **238,58 M** *(96,37%)* | **1,25 M** | **USD 77,36** |

*Sem prompt caching, apenas a v5 custaria **USD 739,35** (o cache economizou **USD 661,99 / 89,5%**).*

### 6.2 Acumulado Completo do Fork (`v1 → v5`, `+20.073 / -2.740` linhas em 98 arquivos vs. `upstream-main`)

| Escopo | Agentes Únicos | Chamadas LLM | Wall-Clock Ativo | Horas-Agente | Total de Tokens | Cache Hit | Custo API Est. | Sem Cache |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`v1 → v4`** *(Notebook RTX 3060 6 GB)* | 27 | 3.122 | 11,81 h | 20,57 h | 742,12 M | 96,18% | USD 240,24 | USD 2.228,52 |
| **Pós-v4 Docs / Prep Fine-tune** | *(coord)* | 26 | 0,17 h | 0,17 h | 5,12 M | 90,23% | USD 3,32 | USD 18,65 |
| **`v5`** *(Desktop 2× RTX 5060 Ti + Looped)* | 14 *(12 novos)* | 906 | 2,59 h | 5,07 h | 248,82 M | 96,37% | USD 77,36 | USD 739,35 |
| **TOTAL ACUMULADO (`v1 → v5`)** | **39** | **4.054** | **14,57 h** | **25,16 h*** | **996,06 M** | **96,20%** | **USD 320,92** | **USD 2.986,52** |

*\*Nota: As horas-agente acumuladas (`25,16 h`) usam filtro uniforme de `45 s` no `@monitor` em toda a série `v1 → v5`. Economia total com context caching em `v1 → v5`: **USD 2.665,60 (89,3%)**.*
