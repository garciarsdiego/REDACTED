<a id="top"></a>
# Technical Report & Benchmarks — Strata RTX 3060 6 GB Fork (v1 → v4)

> **Language / Idioma:** [**🇺🇸 English (below)**](#english) · [**🇧🇷 Ir para Português (PT-BR)**](#portugues) · [**← Back to README**](../README.md)

### Navigation Menu / Menu de Navegação

| # | 🇺🇸 English Section | 🇧🇷 Equivalente em Português |
| :-: | :--- | :--- |
| 1 | [Test Hardware](#en-hardware) | [Hardware de Teste](#pt-hardware) |
| 2 | [Real-World Evolution on RTX 3060 6 GB (Baseline → v4)](#en-evolution) · [Per-Prompt Breakdown](#en-per-prompt) | [Evolução Real na RTX 3060 6 GB (Baseline → v4)](#pt-evolucao) · [Detalhamento por Prompt](#pt-por-prompt) |
| 3 | [Forensic VRAM X-Ray (1,230 → 2,887 Slots)](#en-vram) | [Raio-X Forense da VRAM (1.230 → 2.887 Slots)](#pt-vram) |
| 4 | [Comparison: Strata v4 vs. `qwen4-bare` vs. Public Engines](#en-comparison) ([4.1](#en-direct-hw) · [4.2](#en-exchange) · [4.3](#en-public-engines)) | [Comparativo: Strata v4 vs. `qwen4-bare` vs. Engines Públicas](#pt-comparativo) ([4.1](#pt-mesmo-hw) · [4.2](#pt-intercambio) · [4.3](#pt-engines-publicas)) |
| 5 | [Automated v4 Audits (`88ece975f`)](#en-audits) | [Auditorias Automatizadas da v4 (`88ece975f`)](#pt-auditorias) |
| 6 | [Portability Note for Pascal GPUs (`GTX 1060 6 GB`, `sm_61`)](#en-pascal) | [Nota sobre Portabilidade para GPUs Pascal (`GTX 1060 6 GB`, `sm_61`)](#pt-pascal) |
| 7 | [AI Engineering Effort, Token Usage & API Cost (`v1 → v4`)](#en-cost) | [Esforço de Engenharia IA, Tokens e Custo API (`v1 → v4`)](#pt-custo) |
| — | [Interactive HTML Dashboard](benchmark_dashboard.html) | [Painel HTML Interativo](benchmark_dashboard.html) |

---

<a id="english"></a>
# 🇺🇸 English

This document records the complete engineering evolution of the **`garciarsdiego/capylabs-strata`** fork with methodological transparency, strictly separating **real physical hardware measurements** from **documented public ranges** for other engines, including a head-to-head comparison against the sibling *from-zero* engine **`qwen4-bare`**.

> For interactive visualization (charts, sortable heatmap table, and 1-on-1 comparator), open [`docs/benchmark_dashboard.html`](benchmark_dashboard.html).

---

<a id="en-hardware"></a>
## 1. Test Hardware

[🇧🇷 Ler esta seção em Português](#pt-hardware) · [↑ Top Menu](#top)

| Machine | GPU | CPU / ISA | RAM | Storage | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Laptop (Real Target)** | **NVIDIA RTX 3060 Laptop 6 GB** (`sm_86`, GA106, 30 SMs, 3 MB L2, 336 GB/s GDDR6, PCIe 4.0 x8, 105 W) | **Intel Core i7-11800H** (Tiger Lake, 8c/16t, AVX-512F/BW/VL/DQ/VNNI/VBMI, `WAITPKG=0`) | **64 GB DDR4-3200** Dual Channel (~42–45 GB/s) | **1 TB SATA SSD** (~550 MB/s) | Real-world benchmark & daily driver |
| **Desktop (Build & Sim)** | **2× RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s; isolated GPU 1 tests with `--vram-reserve-mib 10400` simulating ~5.75 GiB) | **AMD Ryzen 9 9950X** (16c/32t, Zen 5) | **64 GB DDR5-4800** | NVMe SSD | Compilation, parity, A/B & 16 GB ref. |

**Fixed Laptop production rule:** zero weight/PLE streaming from the SATA SSD during inference (`--ple-io ram`, `disk_on: false`); the entire expert pool and the 10.73 GiB Engram/PLE stay resident in 64 GB RAM.

---

<a id="en-evolution"></a>
## 2. Real-World Evolution on RTX 3060 Laptop 6 GB (Baseline → v4)

[🇧🇷 Ler esta seção em Português](#pt-evolucao) · [↑ Top Menu](#top)

![RTX 3060 6 GB Evolution and Windows WDDM VRAM Recovery](assets/capylabs/benchmarks/bench-01-rtx3060-wddm.png)

Every number below was measured **on the physical Laptop (RTX 3060 6 GB + i7-11800H + DDR4-3200)** with `temperature=0` (or `0.2` in v2 code) and `reasoning_effort="none"` (`--no-think`):

| Version | Quant / Drafter | Context | VRAM Slots | ~1K Prefill (`tok/s`) | General / PT-BR Decode (`tok/s`) | Code Decode (`tok/s`) | `nvidia-smi` VRAM / RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Upstream Baseline (`#9`)** | `UD-Q4_K_XL` (`mmap`) | 32K (OOM) | `0` | `7.6` | `5.8` | `5.8` | `VirtualLock` bottleneck + AVX-512 off |
| **v1 (`7aef45184`)** | `UD-Q4_K_XL` + MTP | 8K fixed | `~559` | *600.4 (3K)* | `52.6 – 60.2` | `~60` | Static 8K |
| **v2 (`fc6f7556b`)** | `UD-Q4_K_XL` + DFlash 2 | 64K (`k8v4`) | `490` | *807 (3K) / 941 (18.5K)* | `45.5` *(18.5K)* | `61.5` *(1024t)* | `4,943–5,093 MiB` / `42.9 GiB` |
| **v3 (`3bab4f60c`)** | `IQ3_XXS` + DFlash 2 | 64K / 128K | `1,230 / 1,138` | `484.3` *(2.14 s)* | `44.5 – 53.4` *(128K: `38.9`)* | `69.2` *(512t, 81% acc)* | `4,971 MiB` / `32.3 GiB` |
| **v4 (`88ece975f`) — 64K DF2** | `IQ3_XXS` + DFlash 2 | **64K (`k8v4`)** | **`2,887`** *(3,294 MiB)* | **`701.9`** *(1.48 s)* | **`65.2 – 77.1`** | **`91.4`** *(512t, 82.6% acc)* | `5,959–5,963 MiB` / `31.7 GiB` |
| **v4 (`88ece975f`) — 128K** | `IQ3_XXS` + DFlash 2 | **128K (`MFlashKV`)** | **`2,895`** *(0 evictions)* | **`653.6`** *(1.59 s)* | **`59.3 – 65.7`** | — | `5,967–5,971 MiB` / `32.4 GiB` |
| **v4 (`88ece975f`) — 0 MB MTP** | `IQ3_XXS` + MTP Shortlist | **64K (`k8v4`)** | **`2,964`** *(3,382 MiB)* | **`639.0`** *(1.62 s)* | **`52.8 – 67.8`** | — | `5,915–5,917 MiB` / `32.0 GiB` |
| **v4 (`88ece975f`) — `Q4_K_XL`** | `UD-Q4_K_XL` + DFlash 2 | **64K (`k8v4`)** | **`1,409`** *(2,805 MiB)* | **`567.5`** *(1.83 s)* | **`50.5 – 67.0`** | — | `5,967 MiB` / `~40 GiB` |

<a id="en-per-prompt"></a>
### Per-Prompt Breakdown on Real RTX 3060 6 GB (v4 `strata-rtx3060.exe`)

[🇧🇷 Ler esta subseção em Português](#pt-por-prompt) · [↑ Top Menu](#top)

| Test Case | Ctx | KV | Slots | PP (`tok/s`) | PP Time | Decode (`tok/s`) | Tokens | Draft Acc | VRAM (`MiB`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `4) IQ3 64K GPU` | 65,536 | `k8v4` | 2,887 | 102.7 | 360.1 ms (37t) | **67.4** | 59 | `25/47 (53.2%)` | 5,959 |
| `5) IQ3 64K RAM/SSD` | 65,536 | `k8v4` | 2,887 | 130.4 | 291.4 ms (38t) | **65.2** | 60 | `22/55 (40.0%)` | 5,959 |
| `9) IQ3 64K 1038t` (`bench-prefill-630`) | 65,536 | `k8v4` | 2,887 | **701.9** | 1,478.8 ms (1,038t) | **77.1** | 96 | `55/82 (67.1%)` | 5,963 |
| `Code 512t DF2` (Python LRU+TTL+tests) | 65,536 | `k8v4` | 2,887 | 102.2 | 548.1 ms (56t) | **91.4** | 512 | `379/459 (82.6%)` | 5,963 |
| `6) IQ3 128K RAM/SSD` | 131,072 | `q4_0_ram` | 2,895 | 102.8 | 369.5 ms (38t) | **59.3** | 56 | `20/47 (42.6%)` | 5,967 |
| `9) IQ3 128K 1038t` | 131,072 | `q4_0_ram` | 2,895 | **653.6** | 1,588.1 ms (1,038t) | **65.7** | 96 | `49/75 (65.3%)` | 5,971 |
| `5) IQ3 64K MTP` | 65,536 | `k8v4` | 2,964 | 96.3 | 394.5 ms (38t) | **52.8** | 59 | `23/64 (35.9%)` | 5,917 |
| `9) IQ3 MTP 1038t` | 65,536 | `k8v4` | 2,964 | **639.0** | 1,624.3 ms (1,038t) | **67.8** | 96 | `52/73 (71.2%)` | 5,917 |
| `7) Q4 64K RAM/SSD` | 65,536 | `k8v4` | 1,409 | 78.2 | 486.2 ms (38t) | **50.5** | 59 | `24/50 (48.0%)` | 5,967 |
| `9) Q4 64K 1038t` | 65,536 | `k8v4` | 1,409 | **567.5** | 1,829.0 ms (1,038t) | **67.0** | 96 | `52/76 (68.4%)` | 5,967 |

---

<a id="en-vram"></a>
## 3. Forensic VRAM X-Ray: How We Jumped from `1,230` to `2,887` Slots in v4

[🇧🇷 Ler esta seção em Português](#pt-vram) · [↑ Top Menu](#top)

| Bottleneck Found in v3 | Fix Implemented in v4 | VRAM Recovered |
| :--- | :--- | ---: |
| `NativeDense::load` issued **410 separate `cudaMalloc` calls**; 160 `STRATA_HC_Q8` tensors (`2.125 MiB` each) rounded up to `4.00 MiB` under WDDM (`+300 MiB` wasted) + `+246 MiB` across 250 `GDN/QSA/shexp` allocations | 2 contiguous arenas (`NativeDense` + `HC_Q8`, 256-byte aligned) + shared 2-slot `g_hc_scratch` (`native_dense.cpp`) | **`+554 MiB`** |
| `cudaMemGetInfo` under Windows WDDM hid `~643 MiB` + double reservation `late_mib = 192+192` under `STRATA_PREFILL_WARM=0` | Dynamic NVML WDDM query (`nvml.dll` by PCI bus ID, default `256 MiB` physical headroom) + recalibrated `late_mib = 96 MiB` with WMMA | **`+450–650 MiB`** |
| `cublasCreate()` in `sp.init()` pinned `cublas64_13.dll` modules permanently inside the CUDA context | Native Ampere `mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + 3-stage `cp.async.cg` (`gemm.cu`) + `/DELAYLOAD` in `windows-sm86-only` | **`+248 MiB`** *(+312 peak)* |
| `Prefill::reserve_taps()` allocated `80 MiB` FP32 and `Prefill::reset()` never freed it | Lazy/ephemeral allocation released inside `Prefill::reset()` (`prefill.cpp`) | **`+80 MiB`** |
| QSA `idx_pooled` in FP32 (`80/160 MiB`) + static RoPE `cos/sin` tables (`16/32 MiB`) | FP16 `idx_pooled` + on-the-fly `sincosf` RoPE (`layer.cpp`, `qsa_select.cu`) | **`+56 / +112 MiB`** |
| `Verifier` arena (`68.5 MiB`) using FP32 `qkv_L_`/`h_L_` and `staging=16` | FP16 + `staging=8` on `6g` + union of disjoint scratch buffers (`verify.cpp`) | **`+28–31 MiB`** |
| `-UseMtp` mode duplicated `170.3 MiB` in `dhead_` (`106,299` `Q6_K` rows) | Shared `65536 + 33` control-token shortlist directly over borrowed `output.weight` (`mtp.cpp`) | **`+171 MiB`** *(in MTP)* |
| 128K `--kv-grow` evicted up to ~880 expert slots when reaching 124K | RAM-tiered `MFlashKV` (`1.27 MiB` KV VRAM + Union-Tiled PCIe Gather) auto-enabled on `6g` 128K | **0 slots evicted at 128K** |

---

<a id="en-comparison"></a>
## 4. Comparison: Strata v4 vs. `qwen4-bare` (From-Zero) vs. Public Engines

[🇧🇷 Ler esta seção em Português](#pt-comparativo) · [↑ Top Menu](#top)

<a id="en-direct-hw"></a>
### 4.1 Direct Same-Hardware Measurements (Real RTX 3060 6 GB Laptop & Desktop GPU 1 6 GB Cap)

[🇧🇷 Ler esta subseção em Português](#pt-mesmo-hw) · [↑ Top Menu](#top)

| Engine | Environment | Slots (`IQ3_XXS`) | ~1K Prefill (`tok/s`) | General Decode (`tok/s`) | 512t Code Decode (`tok/s`) | 128K Decode (`tok/s`) | Binary / Dependencies |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Strata v4 (`strata-rtx3060.exe`)** | **Real RTX 3060 6 GB** | **2,887 – 2,964** | **701.9** | **65.2 – 77.1** | **91.4** | **59.3 – 65.7** | `47.3 MB` (`sm_86`, 0 runtime cuBLAS) + HTTP API |
| **`qwen4-bare` Phase 4.1 (`qwen4-bare-rtx3060.exe`)** | **Real RTX 3060 6 GB** | 2,519 – 2,798 | 304.9 | 27.1 – 37.3 | 31.75 | 34.75 – 37.26 | **`19.5 MB`** C++20/CUDA **100% from-zero** (0 deps) |
| **Strata v4 (`strata.exe`)** | Desktop GPU 1 (sim 5.75 GB) | 2,796 – 2,873 | **1,624.4** | **158.5 – 171.8** | **232.1** *(8c: `200.0`)* | **117.9** *(124K: `1,440` PP)* | `137.2 MB` dual-arch |
| **`qwen4-bare` Phase 4.1 (`qwen4-bare.exe`)** | Desktop GPU 1 (sim 5.5 GB) | 2,519 – 2,798 | 669.1 | 79.6 – 84.3 | 92.98 | 79.59 | `39.8 MB` dual-arch |
| **Strata v4 (16 GB Full)** | Desktop GPU 1 (16 GB) | **10,240 / 10,240** | **2,391.6** | **184.3** | **287.8** | — | 100% VRAM residency |

<a id="en-exchange"></a>
### 4.2 Bidirectional Technical Exchange (Strata Fork ↔ `qwen4-bare` From-Zero)

[🇧🇷 Ler esta subseção em Português](#pt-intercambio) · [↑ Top Menu](#top)

Both projects evolved side-by-side and cross-pollinated:
- **What Strata v4 ported from `qwen4-bare`:** contiguous `NativeDense`/`HC_Q8` arenas, NVML WDDM guard, `MFlashKV` (`1.27 MiB` @ 128K + Union-Tiled gather), FP16 `idx_pooled` + on-the-fly RoPE, 0 MB `65536+33` MTP shortlist, 1-dispatch `SpinPool` + `50 ms` hot-spin, multi-row SMEM `Q6_K` GEMV, calibrated `IQ3_XXS` SPRO profile, and cuBLAS elimination via native WMMA.
- **What `qwen4-bare` 4.1 ported from Strata:** native DFlash 2 in `163.7 MiB` (host-mapped codebooks + `uint4` SMEM), CUDA VMM Head-Alias (`37.5 ms`) + Layer-Major `chunk=1024`, multi-token CPU `iq512x` + `-128` `IQ1_M` fix, `2.25 MiB` L2 persistence, and 1-wave DeltaNet.
- **Why Strata v4 still leads by `2.3×–2.9×` on the real Laptop:** Whole-Model `TokenGraph` + `Verifier` Window Graph with GPU doorbell, simultaneous CPU (`iq512x` 1-dispatch) + PCIe overlap during verify, `kIlRows58_86` (`1.96×` at `B=5..8`), and Layer-Major `chunk=2048–4096` with `mma.sync`/`ldmatrix`/`cp.async`.
- **Where `qwen4-bare` 4.1 stands out:** **100% from-scratch engine in `19.5 MB`** (zero Python, zero cuBLAS, 784/784 functions with 0 spills), Zero-Copy DMA via `cudaHostRegister`, and mixed SPRO profile (`PT-BR + Code`).

<a id="en-public-engines"></a>
### 4.3 Comparison vs. Public Engines (Documented Data for Equivalent Setups)

[🇧🇷 Ler esta subseção em Português](#pt-engines-publicas) · [↑ Top Menu](#top)

| Engine | Documented Hardware | Model / Quant | Context | Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Strata v4 (measured here)** | **RTX 3060 6 GB + i7-11800H + DDR4** | **Qwen4-35B-A3B (`IQ3_XXS`)** | **64K – 128K** | **654 – 702** *(1K)* | **59 – 77** *(general)* · **91.4** *(code)* |
| **Upstream Strata (`Niko1221/Strata`)** | 6 GB VRAM / RTX 3070 8 GB *(docs/community)* | Qwen4-35B-A3B Compact / Q2 | 8K – 32K | — | `< 20` *(6 GB)* · `20 – 42` *(8 GB)* |
| **`llama.cpp`** (`--cpu-moe`) | RTX 3060 6 GB + DDR4-3200 *(community)* | Qwen3/3.5/4 30B–35B-A3B (`Q4_K_M`) | 4K – 8K | `~100 – 250` | `8 – 15` |
| **`ik_llama.cpp`** (`-fa -rtr -fmoe`) | 6 GB DDR4 / 8 GB DDR5 *(community)* | Qwen3/3.5 30B–35B-A3B | 8K – 32K | up to `~700` *(8 GB DDR5)* | `3 – 17` *(6 GB DDR4)* · `21 – 25` *(8 GB DDR5)* |
| **`llama.cpp` (24 GB Ref.)** | RTX 3090 / 4090 24 GB *(community)* | Qwen4-35B-A3B (`UD-Q4_K_XL` `-ot`) | 32K | `500 – 1,000+` | `40 – 70` |
| **Apple Silicon Metal (Ref.)** | Mac Studio / Pro M2–M5 Unified RAM | Qwen4-35B-A3B (`Q4_K_M`/`IQ4`) | 32K – 64K | — | `50 – 95` |
| **vLLM / SGLang** | 6 GB VRAM Windows WDDM | Qwen4-35B-A3B + 20B Engram | — | — | OOM / Infeasible |

---

<a id="en-audits"></a>
## 5. Automated v4 Audits (`88ece975f`)

[🇧🇷 Ler esta seção em Português](#pt-auditorias) · [↑ Top Menu](#top)

| Verification | Result |
| :--- | :--- |
| **`cpu-check-native` + `cpu-check`** | **446 / 446 PASS** (`240/240` + `206/206`, 0 failures) |
| **`pytest` + `convert_spro_to_strp.py --self-test`** | **14 / 14 PASS** + **PASS** |
| **CUDA Parity & Core Unit (GPU 1)** | **75 / 75 PASS** — Core/VRAM/Cache/Conversation `16/16` (`4,623/4,623` snapshot default + MFlashKV), WMMA/GEMM `8/8` (`WMMA=1` and `=0`), KV/Verify/MFlashKV `5/5`, DFlash2/MMVQ/GDN/GR/IQ/Expert `46/46` (`dflash2_q4_parity` 96/96, `q4ista` 35/35) |
| **`tools/check_cuda_spills.py`** | `windows-sm86-only`: **0 violations (EXIT 0)** across all libs (`qsa_select 0/88`, `gemm 0/16`, `dflash2 0/98`, `fused_gr 0/377`); `dual`: **0 `sm_86`** and **0** across all 9 touched files on both `sm_86` and `sm_120` |
| **`cuobjdump --list-elf` / `--list-ptx`** | `strata-rtx3060.exe` (`47.30 MB`): **58 `sm_86` ELFs only (`0 sm_120`, `0 PTX`)** |
| **`dumpbin /dependents` (`/DELAYLOAD`)** | Eager imports limited to `KERNEL32.dll` + `ADVAPI32.dll`; `cublas64_13.dll` strictly delay-loaded (`cublas64_13_loaded=0` at runtime!) |
| **Capstone `.text` Tiger Lake ISA** | `strata-rtx3060.exe` (`1,957,562` insns): **0 forbidden instructions** (`0` Zen 5-only / AVX512-BF16 / FP16 / AMX / VEX-AVXVNNI) |
| **Clean-`PATH` (`System32`-only) & `binary_deps.py`** | **PASS (EXIT 0)** on both `strata-rtx3060.exe` and `strata.exe` |
| **HTTP API Smoke Tests (64K DF2 / 128K MFlashKV / 64K MTP)** | **3 / 3 HTTP 200** (`/health`, `/v1/models`, `/v1/status`, `/metrics`, `/v1/chat/completions`) with clean shutdown (`0 MiB` VRAM) |

---

<a id="en-pascal"></a>
## 6. Portability Note for Pascal GPUs (`GTX 1060 6 GB`, `sm_61`)

[🇧🇷 Ler esta seção em Português](#pt-pascal) · [↑ Top Menu](#top)

The v4 codebase already includes the `STRATA_EXPERIMENTAL_SM60=ON` foundation in `engine/cmake/backends/cuda.cmake`. To compile for **GTX 1060 6 GB (`sm_61`) + i7-8750H (AVX2) + 32 GB RAM + NVMe**:
1. Install **CUDA Toolkit 12.8/12.9** (CUDA 13.x dropped `sm_61`);
2. Guard 1 `__match_any_sync` call at `qsa_select.cu:2639` with `#if __CUDA_ARCH__ >= 700` and enable `native_q6_k_smem_mmvq_kernel` for `sm_61`;
3. Run `IQ3_XXS` with `--ple-io direct` (leveraging NVMe to save 10.73 GiB inside 32 GB RAM), `--conversation-cache-mib 2048`, and `--pool-workers 5`.

---

<a id="en-cost"></a>
## 7. AI Engineering Effort, Token Usage & Equivalent API Cost (`v1 → v4`)

[🇧🇷 Ler esta seção em Português](#pt-custo) · [↑ Top Menu](#top)

To preserve a transparent engineering record of building, optimizing, auditing, and documenting `v1 → v4` (`+12,663 / -2,199` lines across 67 files), every timestamp and token count below was measured directly from the local `transcript.jsonl` logs of all **27 agents** belonging strictly to this fork tree (excluding sibling projects such as `qwen4-bare`).

### 7.1 Executive Summary

| Metric | Measured / Estimated Value | Notes |
| :--- | :--- | :--- |
| **Total Agents** | **27 agents** | 1 Coordinator, 1 Stall Monitor, 3 Research Subagents, 22 Swarm Workers |
| **Total LLM Calls** | **3,122 calls** | Includes 18 context-compaction checkpoints (~512K context) |
| **Calendar Span** | **24.49 hours** | `2026-12-07 19:04 → 2026-12-08 19:33` (BRT, incl. pauses/sleep) |
| **Active Wall-Clock Time** | **11.81 hours** (`708.5 min`) | Merged across coordinator + parallel workers, excluding idle gaps > 5 min |
| **Total Parallel Compute** | **20.57 agent-hours** | `19.62 h` engineering + `0.96 h` active monitor turns (`1.66×` average parallelism) |
| **Uncached Input Tokens** | **28.19 M tokens** | 3.82% of total prompt tokens |
| **Cached Input Tokens (Read)** | **710.18 M tokens** | **96.18% prefix cache hit rate** |
| **Output + Thinking Tokens** | **3.76 M tokens** | Code, responses, tool calls, and internal reasoning |
| **Grand Total Tokens** | **742.12 M tokens** | Total input (`738.37 M`) + output/thinking (`3.76 M`) |
| **Equivalent Official API Cost** | **USD 240.24** *(with 95% cache read)* | Uncached In: USD 80.47 · Cache Read: USD 104.65 · Output+Think: USD 55.12 |
| **Hypothetical Cost Without Caching** | **USD 2,228.52** | Prompt caching saved **USD 1,988.28 (89.2%)** |

### 7.2 Breakdown by Project Phase

| Phase | Agents | LLM Calls | Wall-Clock | Agent-Hours | Uncached In | Cached In | Output + Think | Est. API Cost |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1** (`sm_86` + SATA + AVX-512) | 5 | 342 | 1.40 h | 2.40 h | 2.84 M | 65.15 M | 0.26 M | **USD 22.26** |
| **v2** (DFlash 2 + 64K Elastic + TTFT) | 5 | 669 | 3.27 h | 5.09 h | 5.61 M | 162.11 M | 0.83 M | **USD 53.65** |
| **v3** (`sm_86-only` + `IQ3_XXS` + L2) | 5 | 535 | 1.77 h | 3.37 h | 3.38 M | 119.73 M | 0.77 M | **USD 39.71** |
| **v4 — Parallel Research** | 3 | 115 | 0.19 h | 0.33 h | 2.72 M | 25.08 M | 0.16 M | **USD 7.18** |
| **v4 — Swarm Max-Residency** | 7 | 704 | 2.79 h | 5.03 h | 6.25 M | 188.65 M | 1.15 M | **USD 64.34** |
| **Coordinator** (v1→v4 + bench + docs) | 1 | 338 | 3.39 h | 3.39 h | 5.30 M | 81.09 M | 0.53 M | **USD 35.97** |
| **Stall Monitor** (`@monitor`) | 1 | 419 | 0.96 h* | 0.96 h* | 2.08 M | 68.38 M | 0.04 M | **USD 17.12** |
| **TOTAL** | **27** | **3,122** | **11.81 h*** | **20.57 h** | **28.19 M** | **710.18 M** | **3.76 M** | **USD 240.24** |

*\*Note: `@monitor` active duration excludes schedule timer sleep intervals; total active wall-clock (`11.81 h`) merges overlapping coordinator and parallel worker intervals.*

### 7.3 Breakdown by Model & Official API Pricing Used

Pricing rates use official published **Gemini 4 Global API** rates (flat across the full 1M context window, no >200K surcharge):
- **`gemini-4-neon`** (`xhigh` / `medium`): **USD 3.00**/1M uncached input · **USD 0.15**/1M cache read · **USD 15.00**/1M output+thinking
- **`gemini-4-hydrogen`** (`tiered-high`): **USD 1.50**/1M uncached input · **USD 0.075**/1M cache read · **USD 7.50**/1M output+thinking

| Model | LLM Calls | Uncached In | Cached In | Output + Think | Est. API Cost |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-neon-xhigh` | 2,260 | 20.14 M | 551.19 M | 3.18 M | **USD 190.81** |
| `gemini-4-neon-medium` | 732 | 5.17 M | 126.29 M | 0.29 M | **USD 38.82** |
| `gemini-4-hydrogen-tiered-high` | 112 | 2.62 M | 23.55 M | 0.13 M | **USD 6.64** |
| Context compaction checkpoints (`neon` + `hydrogen`) | 18 | 0.27 M | 9.15 M | 0.16 M | **USD 3.97** |
| **Total** | **3,122** | **28.19 M** | **710.18 M** | **3.76 M** | **USD 240.24** |

**Methodological notes:**
- **Measured vs. Estimated:** Call counts, token buckets (uncached input, cache read, output+thinking), and active timestamps are exact measurements from local transcripts; USD figures are projections using Global API rates (regional endpoints add +10%, ~USD 264; implicit prefix caching assumed with no separate explicit cache storage fee).
- **Largest individual workers:** `kv-mflash-idx` (v4, 246 calls, USD 23.50), `elastic-kv` (v2, 242 calls, USD 18.53), `ttft-spec` (v2, 195 calls, USD 18.21), `@monitor` (All, 419 checks, USD 17.12 — ~7.1% of total cost), and `cpu-iq-tigerlake` (v3, 144 calls, USD 14.16).

---
---

<a id="portugues"></a>
# 🇧🇷 Português (PT-BR)

Este documento registra com transparência metodológica toda a evolução de engenharia do fork **`garciarsdiego/capylabs-strata`**, separando estritamente **medições reais em hardware físico** de **faixas documentadas** para outras engines, incluindo o comparativo direto com o motor *from-zero* **`qwen4-bare`**.

> **Ir rapidamente / Quick Jump:** [🇺🇸 Voltar para English](#english) · [1. Hardware](#pt-hardware) · [2. Evolução v1→v4](#pt-evolucao) · [3. Raio-X VRAM](#pt-vram) · [4. Comparativos](#pt-comparativo) · [5. Auditorias](#pt-auditorias) · [6. Pascal `sm_61`](#pt-pascal) · [7. Esforço & Custo IA](#pt-custo) · [↑ Menu Principal](#top)

> Para visualização interativa (gráficos, tabela heatmap ordenável e comparador 1-contra-1), abra [`docs/benchmark_dashboard.html`](benchmark_dashboard.html).

---

<a id="pt-hardware"></a>
## 1. Hardware de Teste

[🇺🇸 Read this section in English](#en-hardware) · [↑ Menu Principal](#top)

| Máquina | GPU | CPU / ISA | RAM | Armazenamento | Papel |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Notebook (Alvo Real)** | **NVIDIA RTX 3060 Laptop 6 GB** (`sm_86`, GA106, 30 SMs, 3 MB L2, 336 GB/s GDDR6, PCIe 4.0 x8, 105 W) | **Intel Core i7-11800H** (Tiger Lake, 8c/16t, AVX-512F/BW/VL/DQ/VNNI/VBMI, `WAITPKG=0`) | **64 GB DDR4-3200** Dual Channel (~42–45 GB/s) | **1 TB SSD SATA** (~550 MB/s) | Benchmark real & uso diário |
| **Desktop (Build & Simulação)** | **2× RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s; testes isolados na GPU 1 com `--vram-reserve-mib 10400` simulando ~5,75 GiB) | **AMD Ryzen 9 9950X** (16c/32t, Zen 5) | **64 GB DDR5-4800** | NVMe SSD | Compilação, paridade, A/B e ref. 16 GB |

**Regra fixa de produção no Notebook:** zero streaming de pesos/PLE a partir do SSD SATA durante a inferência (`--ple-io ram`, `disk_on: false`); todo o pool de experts e os 10,73 GiB de Engram/PLE ficam residentes nos 64 GB de RAM.

---

<a id="pt-evolucao"></a>
## 2. Evolução Real na RTX 3060 Laptop 6 GB (Baseline → v4)

[🇺🇸 Read this section in English](#en-evolution) · [↑ Menu Principal](#top)

Todos os números abaixo foram medidos **no Notebook físico (RTX 3060 6 GB + i7-11800H + DDR4-3200)** com `temperature=0` (ou `0.2` em v2 código) e `reasoning_effort="none"` (`--no-think`):

| Versão | Quant / Drafter | Contexto | Slots VRAM | Prefill ~1K (`tok/s`) | Decode PT-BR / Geral (`tok/s`) | Decode Código (`tok/s`) | VRAM `nvidia-smi` / RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline upstream (`#9`)** | `UD-Q4_K_XL` (`mmap`) | 32K (OOM) | `0` | `7,6` | `5,8` | `5,8` | Gargalo `VirtualLock` + AVX-512 off |
| **v1 (`7aef45184`)** | `UD-Q4_K_XL` + MTP | 8K fixo | `~559` | *600,4 (3K)* | `52,6 – 60,2` | `~60` | 8K estático |
| **v2 (`fc6f7556b`)** | `UD-Q4_K_XL` + DFlash 2 | 64K (`k8v4`) | `490` | *807 (3K) / 941 (18,5K)* | `45,5` *(18,5K)* | `61,5` *(1024t)* | `4.943–5.093 MiB` / `42,9 GiB` |
| **v3 (`3bab4f60c`)** | `IQ3_XXS` + DFlash 2 | 64K / 128K | `1.230 / 1.138` | `484,3` *(2,14 s)* | `44,5 – 53,4` *(128K: `38,9`)* | `69,2` *(512t, 81% acc)* | `4.971 MiB` / `32,3 GiB` |
| **v4 (`88ece975f`) — 64K DF2** | `IQ3_XXS` + DFlash 2 | **64K (`k8v4`)** | **`2.887`** *(3.294 MiB)* | **`701,9`** *(1,48 s)* | **`65,2 – 77,1`** | **`91,4`** *(512t, 82,6% acc)* | `5.959–5.963 MiB` / `31,7 GiB` |
| **v4 (`88ece975f`) — 128K** | `IQ3_XXS` + DFlash 2 | **128K (`MFlashKV`)** | **`2.895`** *(0 evictions)* | **`653,6`** *(1,59 s)* | **`59,3 – 65,7`** | — | `5.967–5.971 MiB` / `32,4 GiB` |
| **v4 (`88ece975f`) — MTP 0 MB** | `IQ3_XXS` + MTP Shortlist | **64K (`k8v4`)** | **`2.964`** *(3.382 MiB)* | **`639,0`** *(1,62 s)* | **`52,8 – 67,8`** | — | `5.915–5.917 MiB` / `32,0 GiB` |
| **v4 (`88ece975f`) — `Q4_K_XL`** | `UD-Q4_K_XL` + DFlash 2 | **64K (`k8v4`)** | **`1.409`** *(2.805 MiB)* | **`567,5`** *(1,83 s)* | **`50,5 – 67,0`** | — | `5.967 MiB` / `~40 GiB` |

<a id="pt-por-prompt"></a>
### Detalhamento por Prompt na RTX 3060 6 GB Real (v4 `strata-rtx3060.exe`)

[🇺🇸 Read this subsection in English](#en-per-prompt) · [↑ Menu Principal](#top)

| Caso | Ctx | KV | Slots | PP (`tok/s`) | Tempo PP | Decode (`tok/s`) | Tokens | Draft Acc | VRAM (`MiB`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `4) IQ3 64K GPU` | 65.536 | `k8v4` | 2.887 | 102,7 | 360,1 ms (37t) | **67,4** | 59 | `25/47 (53,2%)` | 5.959 |
| `5) IQ3 64K RAM/SSD` | 65.536 | `k8v4` | 2.887 | 130,4 | 291,4 ms (38t) | **65,2** | 60 | `22/55 (40,0%)` | 5.959 |
| `9) IQ3 64K 1038t` (`bench-prefill-630`) | 65.536 | `k8v4` | 2.887 | **701,9** | 1.478,8 ms (1.038t) | **77,1** | 96 | `55/82 (67,1%)` | 5.963 |
| `Code 512t DF2` (Python LRU+TTL+tests) | 65.536 | `k8v4` | 2.887 | 102,2 | 548,1 ms (56t) | **91,4** | 512 | `379/459 (82,6%)` | 5.963 |
| `6) IQ3 128K RAM/SSD` | 131.072 | `q4_0_ram` | 2.895 | 102,8 | 369,5 ms (38t) | **59,3** | 56 | `20/47 (42,6%)` | 5.967 |
| `9) IQ3 128K 1038t` | 131.072 | `q4_0_ram` | 2.895 | **653,6** | 1.588,1 ms (1.038t) | **65,7** | 96 | `49/75 (65,3%)` | 5.971 |
| `5) IQ3 64K MTP` | 65.536 | `k8v4` | 2.964 | 96,3 | 394,5 ms (38t) | **52,8** | 59 | `23/64 (35,9%)` | 5.917 |
| `9) IQ3 MTP 1038t` | 65.536 | `k8v4` | 2.964 | **639,0** | 1.624,3 ms (1.038t) | **67,8** | 96 | `52/73 (71,2%)` | 5.917 |
| `7) Q4 64K RAM/SSD` | 65.536 | `k8v4` | 1.409 | 78,2 | 486,2 ms (38t) | **50,5** | 59 | `24/50 (48,0%)` | 5.967 |
| `9) Q4 64K 1038t` | 65.536 | `k8v4` | 1.409 | **567,5** | 1.829,0 ms (1.038t) | **67,0** | 96 | `52/76 (68,4%)` | 5.967 |

---

<a id="pt-vram"></a>
## 3. Raio-X Forense da VRAM: Como Saltamos de `1.230` para `2.887` Slots na v4

[🇺🇸 Read this section in English](#en-vram) · [↑ Menu Principal](#top)

| Gargalo Encontrado na v3 | Correção Aplicada na v4 | VRAM Recuperada |
| :--- | :--- | ---: |
| `NativeDense::load` fazia **410 `cudaMalloc` separados**; 160 tensores `STRATA_HC_Q8` (`2,125 MiB`) arredondavam cada um para `4,00 MiB` no WDDM (`+300 MiB` perdidos) + `+246 MiB` nos 250 `GDN/QSA/shexp` | 2 arenas contíguas (`NativeDense` + `HC_Q8`, alinhadas a 256 B) + `g_hc_scratch` 2-slot compartilhado (`native_dense.cpp`) | **`+554 MiB`** |
| `cudaMemGetInfo` no Windows WDDM ocultava `~643 MiB` + dupla reserva `late_mib = 192+192` sob `STRATA_PREFILL_WARM=0` | NVML WDDM dinâmico (`nvml.dll` por PCI bus ID, padrão `256 MiB` físicos) + `late_mib` recalibrado para `96 MiB` com WMMA | **`+450–650 MiB`** |
| `cublasCreate()` no `sp.init()` fixava módulos do `cublas64_13.dll` no contexto CUDA permanentemente | Kernel nativo Ampere `mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + 3-stage `cp.async.cg` (`gemm.cu`) + `/DELAYLOAD` em `windows-sm86-only` | **`+248 MiB`** *(+312 pico)* |
| `Prefill::reserve_taps()` alocava `80 MiB` FP32 e `Prefill::reset()` não liberava | Alocação lazy/ephemeral liberada no `Prefill::reset()` (`prefill.cpp`) | **`+80 MiB`** |
| QSA `idx_pooled` em FP32 (`80/160 MiB`) + tabelas estáticas `cos/sin` RoPE (`16/32 MiB`) | `idx_pooled` em FP16 + RoPE `sincosf` on-the-fly (`layer.cpp`, `qsa_select.cu`) | **`+56 / +112 MiB`** |
| `Verifier` arena (`68,5 MiB`) com `qkv_L_`/`h_L_` FP32 e `staging=16` | FP16 + `staging=8` em `6g` + união de scratch disjunto (`verify.cpp`) | **`+28–31 MiB`** |
| Modo `-UseMtp` duplicava `170,3 MiB` em `dhead_` (`106.299` linhas `Q6_K`) | Shortlist compartilhado `65536 + 33` tokens de controle diretamente sobre `output.weight` emprestado (`mtp.cpp`) | **`+171 MiB`** *(no MTP)* |
| Modo 128K `--kv-grow` despejava até ~880 slots ao atingir 124K | `MFlashKV` RAM-tiered (`1,27 MiB` KV VRAM + Union-Tiled PCIe Gather) automático em `6g` 128K | **0 slots despejados em 128K** |

---

<a id="pt-comparativo"></a>
## 4. Comparativo: Strata v4 vs. `qwen4-bare` (From-Zero) vs. Engines Públicas

[🇺🇸 Read this section in English](#en-comparison) · [↑ Menu Principal](#top)

<a id="pt-mesmo-hw"></a>
### 4.1 Medição Direta no Mesmo Hardware (Notebook RTX 3060 6 GB & Desktop GPU 1 Cap 6 GB)

[🇺🇸 Read this subsection in English](#en-direct-hw) · [↑ Menu Principal](#top)

| Engine | Ambiente | Slots (`IQ3_XXS`) | Prefill ~1K (`tok/s`) | Decode Geral (`tok/s`) | Decode Código 512t (`tok/s`) | 128K Decode (`tok/s`) | Binário / Dependências |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Strata v4 (`strata-rtx3060.exe`)** | **RTX 3060 6 GB Real** | **2.887 – 2.964** | **701,9** | **65,2 – 77,1** | **91,4** | **59,3 – 65,7** | `47,3 MB` (`sm_86`, 0 cuBLAS runtime) + API HTTP |
| **`qwen4-bare` Fase 4.1 (`qwen4-bare-rtx3060.exe`)** | **RTX 3060 6 GB Real** | 2.519 – 2.798 | 304,9 | 27,1 – 37,3 | 31,75 | 34,75 – 37,26 | **`19,5 MB`** C++20/CUDA **100% from-zero** (0 deps) |
| **Strata v4 (`strata.exe`)** | Desktop GPU 1 (sim 5,75 GB) | 2.796 – 2.873 | **1.624,4** | **158,5 – 171,8** | **232,1** *(8c: `200,0`)* | **117,9** *(124K: `1.440` PP)* | `137,2 MB` dual-arch |
| **`qwen4-bare` Fase 4.1 (`qwen4-bare.exe`)** | Desktop GPU 1 (sim 5,5 GB) | 2.519 – 2.798 | 669,1 | 79,6 – 84,3 | 92,98 | 79,59 | `39,8 MB` dual-arch |
| **Strata v4 (16 GB Full)** | Desktop GPU 1 (16 GB) | **10.240 / 10.240** | **2.391,6** | **184,3** | **287,8** | — | 100% VRAM residency |

<a id="pt-intercambio"></a>
### 4.2 Intercâmbio Técnico Bidirecional (Strata Fork ↔ `qwen4-bare` From-Zero)

[🇺🇸 Read this subsection in English](#en-exchange) · [↑ Menu Principal](#top)

Os dois projetos evoluíram em paralelo e se retroalimentaram:
- **O que o Strata v4 portou do `qwen4-bare`:** arenas contíguas `NativeDense`/`HC_Q8`, NVML WDDM guard, `MFlashKV` (`1,27 MiB` @ 128K + Union-Tiled gather), `idx_pooled` FP16 + RoPE on-the-fly, MTP shortlist `65536+33` (`0 MB`), `SpinPool` 1-dispatch + `50 ms` hot-spin, `Q6_K` SMEM multi-row GEMV, perfil SPRO `IQ3_XXS` calibrado e eliminação do cuBLAS via WMMA nativo.
- **O que o `qwen4-bare` 4.1 portou do Strata:** DFlash 2 nativo em `163,7 MiB` (codebooks host-mapped + `uint4` SMEM), CUDA VMM Head-Alias (`37,5 ms`) + Layer-Major `chunk=1024`, `iq512x` multi-token CPU + fix `-128` no `IQ1_M`, L2 persistence `2,25 MiB` e DeltaNet 1-wave.
- **Por que o Strata v4 ainda abre `2,3×–2,9×` no Notebook real:** Whole-Model `TokenGraph` + `Verifier` Window Graph com doorbell na GPU, overlap simultâneo CPU (`iq512x` 1-dispatch) + PCIe no verify, `kIlRows58_86` (`1,96×` em `B=5..8`) e Layer-Major `chunk=2048–4096` com `mma.sync`/`ldmatrix`/`cp.async`.
- **Onde o `qwen4-bare` 4.1 se destaca:** motor **100% do zero em `19,5 MB`** (zero Python, zero cuBLAS, 784/784 funções 0 spills), Zero-Copy DMA via `cudaHostRegister` e perfil SPRO misto (`PT-BR + Código`).

<a id="pt-engines-publicas"></a>
### 4.3 Comparativo com Engines Públicas (Dados Documentados para Setups Equivalentes)

[🇺🇸 Read this subsection in English](#en-public-engines) · [↑ Menu Principal](#top)

| Engine | Hardware Documentado | Modelo / Quant | Contexto | Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Strata v4 (medido aqui)** | **RTX 3060 6 GB + i7-11800H + DDR4** | **Qwen4-35B-A3B (`IQ3_XXS`)** | **64K – 128K** | **654 – 702** *(1K)* | **59 – 77** *(geral)* · **91,4** *(código)* |
| **Strata upstream (`Niko1221/Strata`)** | 6 GB VRAM / RTX 3070 8 GB *(docs/comunidade)* | Qwen4-35B-A3B Compact / Q2 | 8K – 32K | — | `< 20` *(6 GB)* · `20 – 42` *(8 GB)* |
| **`llama.cpp`** (`--cpu-moe`) | RTX 3060 6 GB + DDR4-3200 *(comunidade)* | Qwen3/3.5/4 30B–35B-A3B (`Q4_K_M`) | 4K – 8K | `~100 – 250` | `8 – 15` |
| **`ik_llama.cpp`** (`-fa -rtr -fmoe`) | 6 GB DDR4 / 8 GB DDR5 *(comunidade)* | Qwen3/3.5 30B–35B-A3B | 8K – 32K | até `~700` *(8 GB DDR5)* | `3 – 17` *(6 GB DDR4)* · `21 – 25` *(8 GB DDR5)* |
| **`llama.cpp` (Ref. 24 GB)** | RTX 3090 / 4090 24 GB *(comunidade)* | Qwen4-35B-A3B (`UD-Q4_K_XL` `-ot`) | 32K | `500 – 1.000+` | `40 – 70` |
| **Apple Silicon Metal (Ref.)** | Mac Studio / Pro M2–M5 Unified RAM | Qwen4-35B-A3B (`Q4_K_M`/`IQ4`) | 32K – 64K | — | `50 – 95` |
| **vLLM / SGLang** | 6 GB VRAM Windows WDDM | Qwen4-35B-A3B + 20B Engram | — | — | OOM / Inviável |

---

<a id="pt-auditorias"></a>
## 5. Auditorias Automatizadas da v4 (`88ece975f`)

[🇺🇸 Read this section in English](#en-audits) · [↑ Menu Principal](#top)

| Verificação | Resultado |
| :--- | :--- |
| **`cpu-check-native` + `cpu-check`** | **446 / 446 PASS** (`240/240` + `206/206`, 0 falhas) |
| **`pytest` + `convert_spro_to_strp.py --self-test`** | **14 / 14 PASS** + **PASS** |
| **CUDA Parity & Core Unit (GPU 1)** | **75 / 75 PASS** — Core/VRAM/Cache/Conversation `16/16` (`4.623/4.623` snapshot default + MFlashKV), WMMA/GEMM `8/8` (`WMMA=1` e `=0`), KV/Verify/MFlashKV `5/5`, DFlash2/MMVQ/GDN/GR/IQ/Expert `46/46` (`dflash2_q4_parity` 96/96, `q4ista` 35/35) |
| **`tools/check_cuda_spills.py`** | `windows-sm86-only`: **0 violações (EXIT 0)** em todas as libs (`qsa_select 0/88`, `gemm 0/16`, `dflash2 0/98`, `fused_gr 0/377`); `dual`: **0 `sm_86`** e **0** em todos os 9 arquivos tocados em `sm_86` e `sm_120` |
| **`cuobjdump --list-elf` / `--list-ptx`** | `strata-rtx3060.exe` (`47,30 MB`): **58 `sm_86` ELFs apenas (`0 sm_120`, `0 PTX`)** |
| **`dumpbin /dependents` (`/DELAYLOAD`)** | Eager imports apenas `KERNEL32.dll` + `ADVAPI32.dll`; `cublas64_13.dll` estritamente em delay-load (`cublas64_13_loaded=0` em runtime!) |
| **Capstone `.text` Tiger Lake ISA** | `strata-rtx3060.exe` (`1.957.562` insns): **0 instruções proibidas** (`0` Zen 5-only / AVX512-BF16 / FP16 / AMX / VEX-AVXVNNI) |
| **Clean-`PATH` (`System32`-only) & `binary_deps.py`** | **PASS (EXIT 0)** em ambos `strata-rtx3060.exe` e `strata.exe` |
| **HTTP API Smoke Tests (64K DF2 / 128K MFlashKV / 64K MTP)** | **3 / 3 HTTP 200** (`/health`, `/v1/models`, `/v1/status`, `/metrics`, `/v1/chat/completions`) com shutdown limpo (`0 MiB` VRAM) |

---

<a id="pt-pascal"></a>
## 6. Nota sobre Portabilidade para GPUs Pascal (`GTX 1060 6 GB`, `sm_61`)

[🇺🇸 Read this section in English](#en-pascal) · [↑ Menu Principal](#top)

O código v4 já contém a base `STRATA_EXPERIMENTAL_SM60=ON` em `engine/cmake/backends/cuda.cmake`. Para compilar para **GTX 1060 6 GB (`sm_61`) + i7-8750H (AVX2) + 32 GB RAM + NVMe**:
1. Instalar **CUDA Toolkit 12.8/12.9** (CUDA 13.x removeu `sm_61`);
2. Proteger 1 chamada `__match_any_sync` em `qsa_select.cu:2639` com `#if __CUDA_ARCH__ >= 700` e habilitar `native_q6_k_smem_mmvq_kernel` em `sm_61`;
3. Rodar `IQ3_XXS` com `--ple-io direct` (aproveitando o NVMe e economizando 10,73 GiB de RAM nos 32 GB), `--conversation-cache-mib 2048` e `--pool-workers 5`.

---

<a id="pt-custo"></a>
## 7. Esforço de Engenharia IA, Uso de Tokens e Custo Equivalente na API (`v1 → v4`)

[🇺🇸 Read this section in English](#en-cost) · [↑ Menu Principal](#top)

Para manter um histórico transparente do esforço de engenharia envolvido na construção, otimização, auditoria e documentação das fases `v1 → v4` (`+12.663 / -2.199` linhas em 67 arquivos), todos os timestamps e volumes de tokens abaixo foram medidos diretamente nos logs locais (`transcript.jsonl`) dos **27 agentes** pertencentes estritamente a esta árvore de projeto (excluindo projetos irmãos como `qwen4-bare`).

### 7.1 Resumo Executivo

| Métrica | Valor Medido / Estimado | Observação |
| :--- | :--- | :--- |
| **Agentes Totais** | **27 agentes** | 1 Coordenador, 1 Monitor de Stall, 3 Subagentes de Pesquisa, 22 Workers de Swarm |
| **Total de Chamadas de LLM** | **3.122 chamadas** | Inclui 18 checkpoints de compactação de contexto (~512K ctx) |
| **Janela de Calendário** | **24,49 horas** | `07/12/2026 19:04 → 08/12/2026 19:33` (BRT, inclui pausas/sono) |
| **Tempo Ativo de Relógio (*Wall-Clock*)** | **11,81 horas** (`708,5 min`) | Mesclado entre coordenador + workers paralelos, descontando pausas > 5 min |
| **Esforço Paralelo Total** | **20,57 horas-agente** | `19,62 h` engenharia + `0,96 h` turnos ativos do monitor (`1,66×` paralelismo médio) |
| **Input Novo (*Uncached*)** | **28,19 M tokens** | 3,82% do total de tokens de entrada |
| **Input em Cache (*Prefix Cache Read*)** | **710,18 M tokens** | **96,18% de *cache hit rate*** |
| **Output + Thinking (Raciocínio)** | **3,76 M tokens** | Código, respostas, tool calls e raciocínio interno |
| **Total Geral de Tokens** | **742,12 M tokens** | Entrada total (`738,37 M`) + saída/raciocínio (`3,76 M`) |
| **Custo Equivalente na API Oficial** | **USD 240,24** *(com leitura de cache 95%)* | Input novo: USD 80,47 · Cache: USD 104,65 · Output+Think: USD 55,12 |
| **Custo Hipotético SEM Caching** | **USD 2.228,52** | O cache de contexto economizou **USD 1.988,28 (89,2%)** |

### 7.2 Quebra por Fase do Projeto

| Fase | Agentes | Chamadas | Tempo *Wall* | Horas-Agente | Input Novo | Input Cache | Output + Think | Custo API Est. |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v1** (`sm_86` + SATA + AVX-512) | 5 | 342 | 1,40 h | 2,40 h | 2,84 M | 65,15 M | 0,26 M | **USD 22,26** |
| **v2** (DFlash 2 + 64K Elastic + TTFT) | 5 | 669 | 3,27 h | 5,09 h | 5,61 M | 162,11 M | 0,83 M | **USD 53,65** |
| **v3** (`sm_86-only` + `IQ3_XXS` + L2) | 5 | 535 | 1,77 h | 3,37 h | 3,38 M | 119,73 M | 0,77 M | **USD 39,71** |
| **v4 — Pesquisa Paralela** | 3 | 115 | 0,19 h | 0,33 h | 2,72 M | 25,08 M | 0,16 M | **USD 7,18** |
| **v4 — Swarm Max-Residency** | 7 | 704 | 2,79 h | 5,03 h | 6,25 M | 188,65 M | 1,15 M | **USD 64,34** |
| **Coordenador** (v1→v4 + bench + docs) | 1 | 338 | 3,39 h | 3,39 h | 5,30 M | 81,09 M | 0,53 M | **USD 35,97** |
| **Monitor de Stall** (`@monitor`) | 1 | 419 | 0,96 h* | 0,96 h* | 2,08 M | 68,38 M | 0,04 M | **USD 17,12** |
| **TOTAL** | **27** | **3.122** | **11,81 h*** | **20,57 h** | **28,19 M** | **710,18 M** | **3,76 M** | **USD 240,24** |

*\*Nota: o tempo ativo do `@monitor` exclui os intervalos de espera do timer; o tempo *wall-clock* total (`11,81 h`) mescla sobreposições entre coordenador e workers paralelos.*

### 7.3 Quebra por Modelo & Tabela de Preços Oficial Utilizada

As estimativas aplicam as tarifas públicas globais da API **Gemini 4** (preço fixo até 1M de contexto, sem sobretaxa > 200K):
- **`gemini-4-neon`** (`xhigh` / `medium`): **USD 3,00**/1M input novo · **USD 0,15**/1M leitura de cache · **USD 15,00**/1M output+thinking
- **`gemini-4-hydrogen`** (`tiered-high`): **USD 1,50**/1M input novo · **USD 0,075**/1M leitura de cache · **USD 7,50**/1M output+thinking

| Modelo | Chamadas | Input Novo | Input Cache | Output + Think | Custo API Est. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemini-4-neon-xhigh` | 2.260 | 20,14 M | 551,19 M | 3,18 M | **USD 190,81** |
| `gemini-4-neon-medium` | 732 | 5,17 M | 126,29 M | 0,29 M | **USD 38,82** |
| `gemini-4-hydrogen-tiered-high` | 112 | 2,62 M | 23,55 M | 0,13 M | **USD 6,64** |
| Checkpoints de compactação (`neon` + `hydrogen`) | 18 | 0,27 M | 9,15 M | 0,16 M | **USD 3,97** |
| **Total** | **3.122** | **28,19 M** | **710,18 M** | **3,76 M** | **USD 240,24** |

**Notas metodológicas:**
- **Medido vs. Estimado:** contagens de chamadas, tokens (*uncached*, *cache read*, *output+thinking*) e tempos ativos são medições exatas dos logs locais; os valores em dólares são projeções na tabela global oficial da API (endpoints regionais somam +10%, ~USD 264; assume *implicit context caching*, sem taxa separada de armazenamento explícito).
- **Maiores consumidores individuais:** `kv-mflash-idx` (v4, 246 chamadas, USD 23,50), `elastic-kv` (v2, 242 chamadas, USD 18,53), `ttft-spec` (v2, 195 chamadas, USD 18,21), `@monitor` (Todas, 419 checagens, USD 17,12 — ~7,1% do custo total) e `cpu-iq-tigerlake` (v3, 144 chamadas, USD 14,16).
