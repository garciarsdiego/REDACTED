<a id="top"></a>
# Strata — RTX 3060 6 GB Fork (`Qwen4-35B-A3B` + 20B Engram, v1 → v4)

[![Version](https://img.shields.io/badge/release-v4.0--rtx3060-0ab887)](https://github.com/garciarsdiego/Strata/releases)
[![Target GPU](https://img.shields.io/badge/GPU-RTX%203060%206GB%20sm__86-76b900)](docs/RTX3060_6GB_BENCHMARKS.md#english)
[![Dual Arch](https://img.shields.io/badge/Desktop-RTX%205060%20Ti%20sm__120-3b82f6)](docs/RTX3060_6GB_BENCHMARKS.md#english)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

> **Language / Idioma:** [**🇺🇸 English (below)**](#english) · [**🇧🇷 Ir para Português (PT-BR)**](#portugues)

### Navigation Menu / Menu de Navegação

| # | 🇺🇸 English Section | 🇧🇷 Equivalente em Português |
| :-: | :--- | :--- |
| 1 | [Real-World Results on RTX 3060 6 GB](#en-results) | [Resultados Reais na RTX 3060 6 GB](#pt-resultados) |
| 2 | [Key Engineering Evolution (v1 → v4)](#en-evolution) | [Principais Evoluções do Fork (v1 → v4)](#pt-evolucao) |
| 3 | [How to Build (Windows + CUDA 13.3)](#en-build) | [Como Compilar (Windows + CUDA 13.3)](#pt-compilar) |
| 4 | [Running the OpenAI / Anthropic API](#en-api) | [Como Subir a API OpenAI / Anthropic](#pt-api) |
| 5 | [Repository Branches & Tags](#en-branches) | [Branches e Tags do Repositório](#pt-branches) |
| 6 | [AI Engineering Effort, Tokens & API Cost](#en-cost) | [Esforço de Engenharia IA, Tokens e Custo API](#pt-custo) |
| 7 | [Credits & License](#en-credits) | [Créditos e Licença](#pt-creditos) |
| — | [Full Benchmark Report (EN/PT)](docs/RTX3060_6GB_BENCHMARKS.md#english) · [Interactive Dashboard](docs/benchmark_dashboard.html) | [Relatório Completo (PT-BR)](docs/RTX3060_6GB_BENCHMARKS.md#portugues) · [README Original (Upstream)](docs/UPSTREAM_README.md) |

---

<a id="english"></a>
# 🇺🇸 English

> Personal engineering fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** focused on running **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS` / `UD-Q4_K_XL`) + 20B Engram + DFlash 2** at peak throughput and up to **128K context** on a **Laptop with RTX 3060 Laptop 6 GB (`sm_86`) + Intel i7-11800H (Tiger Lake AVX-512) + 64 GB DDR4 + SATA SSD**, with a lean `47.3 MB` binary (0 runtime cuBLAS) and OpenAI / Anthropic / Responses compatible HTTP API.

---

<a id="en-results"></a>
## 1. Real-World Results on RTX 3060 Laptop 6 GB (`i7-11800H` + `64 GB DDR4`)

[🇧🇷 Ler esta seção em Português](#pt-resultados) · [↑ Top Menu](#top)

| Scenario (`strata-rtx3060.exe`, `--no-think`) | Upstream Baseline (`#9`) | **v3 (`3bab4f60c`)** | **v4 (`88ece975f`)** | `qwen4-bare` 4.1 *(from-zero)* | `llama.cpp` 6 GB *(doc.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM Expert Slots (`IQ3_XXS` 64K / 128K)** | `0` | `1,230 / 1,138` | **`2,887 / 2,895`** *(MTP: `2,964`)* | `~2,519 – 2,798` | `~0 – 500` *(≤8K)* |
| **Python Code Decode (512 tok, DF2)** | `5.8 tok/s` | `69.2 tok/s` | **`91.4 tok/s`** *(82.6% acc)* | `31.75 tok/s` | `~8 – 15 tok/s` |
| **~1K Prefill (`bench-prefill-630`)** | `7.6 tok/s` | `484.3 tok/s` *(2.14 s)* | **`701.9 tok/s`** *(1.48 s)* | `304.9 tok/s` *(3.37 s)* | `~100 – 250 tok/s` |
| **General / PT-BR Decode (64K)** | `5.8 tok/s` | `44.5 – 53.4 tok/s` | **`65.2 – 77.1 tok/s`** | `27.1 – 37.3 tok/s` | `~8 – 15 tok/s` |
| **128K Context (`MFlashKV`, 1.27 MiB KV)** | OOM | `38.9 tok/s` *(elastic)* | **`653.6` PP · `59.3 – 65.7` dec** *(0 evictions)* | `34.75 – 37.26 tok/s` | Infeasible on 6 GB |
| **`UD-Q4_K_XL` 64K + DFlash 2** | `5.8 tok/s` | `40.4 tok/s` *(456 slots)* | **`50.5 – 67.0 tok/s`** *(`1,409` slots, 3.09×)* | `36.18 tok/s` *(128K)* | `~8 – 15 tok/s` |
| **`sm_86-only` Binary / `sm_86` Spills** | `135 MB` | `46.3 MB` / `0` | **`47.3 MB` / `0` spills / `0` runtime cuBLAS** | `19.5 MB` / `0` | `~55 MB` |

- **Full technical report, methodology, audits, and comparisons vs. `qwen4-bare` & public engines:** [docs/RTX3060_6GB_BENCHMARKS.md](docs/RTX3060_6GB_BENCHMARKS.md#english)
- **Interactive HTML dashboard (heatmap, ranking, 1-on-1 comparator, and v1→v4 evolution):** [docs/benchmark_dashboard.html](docs/benchmark_dashboard.html)
- **Original upstream README (`Niko1221/Strata`):** [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

---

<a id="en-evolution"></a>
## 2. Key Engineering Evolution (v1 → v4)

[🇧🇷 Ler esta seção em Português](#pt-evolucao) · [↑ Top Menu](#top)

### v1 — `sm_86` Foundation + Windows SATA + Tiger Lake AVX-512 (`feat/qwen4-sm86-opt`)
- Fixed Windows `--ple-io ram` loading bottleneck (replacing cold-mmap `VirtualLock` with `VirtualAlloc` + sequential 16 MiB `ReadFile`: `20 MB/s → 1,365 MB/s`, **58×** faster).
- Unlocked Tiger Lake-safe AVX-512 VNNI kernels (`kq512` / `q8k_avx512`) inside CUDA builds.
- Moved MTP experts to host-mapped `Q4_0` (`930 → 78 MiB` VRAM) and eliminated `sm_86` hot-path register spills.

### v2 — 6 GB DFlash 2 + 64K Elastic KV + RAM Head-Alias (`feat/qwen4-sm86-v2`)
- **DFlash 2 (`qwen4-35b-a3b-dflash2-q4.df2p`) with host-mapped `Q4_0` codebooks (`cudaHostAllocMapped`)** + `uint4` SMEM staging (`-68.2 MiB` VRAM and **faster** than VRAM-resident: `2.05 ms/round`, `0` spills).
- **Elastic 64K KV (`--kv-grow` 4K → 64K)** with `0 MiB` net extra VRAM and **RAM-shadowed `--prefill-head-alias`** on fixed-VA VMM (`34 ms` PCIe DMA, `fresh_tokens >= 512` threshold, `0` CUDA Graph drops).
- O(1) `SuffixDrafter` with local `{-1,+1,-2,+2}` re-lock and `lookup_max_t=12`, plus `sm_86` TTFT calibration.

### v3 — `sm_86-only` Binary + `GSQ-RCO-IQ3_XXS` + GA106 L2 Persist (`feat/qwen4-sm86-v3`)
- **`windows-sm86-only`** CMake preset (`strata-rtx3060.exe`, `-65.5%` binary size, **58 pure `sm_86` ELFs**, `0` PTX, `0` Blackwell code).
- **100% AVX-512F/BW/VL/DQ/VNNI `_x4` + ZMM** coverage across all `GSQ-RCO-IQ3_XXS` quant types (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M` — 0 ULP, 0 Zen 5-only ops) and `+21.8%` CPU pool bandwidth.
- Production **L2 Persistence Pinning** tuned for GA106's 3 MB L2 (`2.25 MiB` cap, `miss=Streaming`), `gdn_step_norm` at 64 regs (1 wave across 30 SMs), and **3-class DP Bucketing** (`2.67%` waste) + bucket-aware `kvg_ensure`.

### v4 — *RTX 3060 Max-Residency Edition* (`feat/qwen4-sm86-v4` → `main`)
Inspired by forensic VRAM profiling and technical exchange with the sibling from-zero project `qwen4-bare`:
- **Contiguous `NativeDense` + `STRATA_HC_Q8` arenas + `g_hc_scratch`** (`native_dense.cpp`): eliminates 410 separate `cudaMalloc` calls and WDDM's 2 MiB allocation granularity waste (**`+554 MiB` real VRAM recovered!**).
- **Native Ampere `mma.sync` + `ldmatrix` + 3-stage `cp.async` WMMA without `cuBLAS`** (`gemm.cu`) + `/DELAYLOAD:cublas64_13.dll` in `windows-sm86-only`: **`-248 MiB` steady VRAM (`-312 MiB` peak)**, **`6.36×` cold prefill** (zero JIT), and **`0` runtime loading of `cublas64_13.dll`**!
- **RAM-Tiered `MFlashKV` (`--kv-ram-offload`, auto-enabled for 128K `6g`):** only **`1.27 MiB` KV VRAM** + *Deduplicated Union-Tiled PCIe Gather* with **`0` evictions** up to 128K (`1,440 tok/s` PP on 124K needle!).
- **Additional VRAM recoveries:** lazy/ephemeral `sp.reserve_taps()` (`+80 MiB`), FP16 QSA `idx_pooled` + on-the-fly RoPE (`+56/+112 MiB`, `qsa_select.cu` **`0/88` spills**), lean `Verifier` arena (`+28 MiB`), **NVML WDDM Guard** (`256 MiB` physical default on `6g`), and recalibrated `late_mib` (`96 MiB`).
- **Speed & MTP:** **1-dispatch fused CPU Pool with `static_slices_` + 50 ms hot-spin** (`+21.1%` 8c BW, `-100%` single-thread quant), **`Q6_K lm_head` `sm_86`** (`1.88×–1.96×` faster at `B=5..8`), **`T=1` `fused_gr_read` `q8_mixed`**, **0 MB shared `65536+33` MTP Shortlist (`+171 MiB` saved, `0-ULP`)**, and converter [`tools/convert_spro_to_strp.py`](tools/convert_spro_to_strp.py).

---

<a id="en-build"></a>
## 3. How to Build (Windows 11 + VS 2022 Build Tools + CUDA 13.3)

[🇧🇷 Ler esta seção em Português](#pt-compilar) · [↑ Top Menu](#top)

Open **x64 Native Tools Command Prompt for VS 2022** (or load `vcvars64.bat`) and pick a preset:

```powershell
# 1) Lean binary exclusively for RTX 3060 Laptop (pure sm_86-real, 47 MB, delay-loaded cuBLAS):
cmake --preset windows-sm86-only -S engine
cmake --build --preset windows-sm86-only --target strata

# 2) Dual-arch binary (RTX 3060 sm_86 + RTX 5060 Ti sm_120):
cmake --preset windows-dual-86-120 -S engine
cmake --build --preset windows-dual-86-120 --target strata

# 3) CPU test suites (446/446 PASS):
cmake --preset cpu-check-native -S engine
cmake --build --preset cpu-check-native
ctest --preset cpu-check-native --output-on-failure
```

---

<a id="en-api"></a>
## 4. Running the OpenAI / Anthropic API Server (Scripts in [`scripts/portable/`](scripts/portable/))

[🇧🇷 Ler esta seção em Português](#pt-api) · [↑ Top Menu](#top)

Portable launchers are versioned under [`scripts/portable/`](scripts/portable/) ([`run-laptop-6gb-api.ps1`](scripts/portable/run-laptop-6gb-api.ps1), [`run-desktop-api.ps1`](scripts/portable/run-desktop-api.ps1), [`benchmark-rtx3060-api.ps1`](scripts/portable/benchmark-rtx3060-api.ps1), and [`README-PORTABLE.md`](scripts/portable/README-PORTABLE.md)):

```powershell
# RTX 3060 6 GB Laptop — Default v4 mode (64K elastic, auto-selects strata-rtx3060.exe + IQ3_XXS + DFlash 2):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\path\to\qwen4-35b-a3b"

# 128K Mode (auto-enables MFlashKV 1.27 MiB VRAM, 0 evictions up to 128K):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\path\to\qwen4-35b-a3b" -LongContext128K

# Optional flags: -Model q4_k_xl | -UseMtp | -KvRamOffload | -VramHeadroomMiB 384 | -HostAddr 0.0.0.0
```

- **OpenAI API:** `http://127.0.0.1:8095/v1/chat/completions` (`model: qwen4-35b-a3b-gsq-rco-iq3_xxs`)
- **Anthropic API:** `http://127.0.0.1:8095/v1/messages` · **Responses API:** `/v1/responses` · **Web UI:** `http://127.0.0.1:8095/`

---

<a id="en-branches"></a>
## 5. Repository Branches & Tags

[🇧🇷 Ler esta seção em Português](#pt-branches) · [↑ Top Menu](#top)

| Branch / Tag | Contents |
| :--- | :--- |
| **`main`** / **`v4.0-rtx3060`** | Latest stable release (**v4 — Max-Residency Edition**) + docs & portable scripts |
| **`upstream-main`** | Untouched mirror of the original [`Niko1221/Strata`](https://github.com/Niko1221/Strata) base commit (`7f7dda380`) for future merges |
| `feat/qwen4-sm86-opt` | v1 engineering history (`7aef45184`) |
| `feat/qwen4-sm86-v2` | v2 engineering history (`fc6f7556b`) |
| `feat/qwen4-sm86-v3` | v3 engineering history (`3bab4f60c`) |
| `feat/qwen4-sm86-v4` | v4 engineering history (`88ece975f` + docs/scripts) |

---

<a id="en-cost"></a>
## 6. AI Engineering Effort, Token Usage & Equivalent API Cost (`v1 → v4`)

[🇧🇷 Ler esta seção em Português](#pt-custo) · [↑ Top Menu](#top)

Measured directly from the local execution logs (`transcript.jsonl`) across all **27 agents** of this fork (1 Coordinator + 1 Stall Monitor + 3 Research Subagents + 22 Swarm Workers across `v1 → v4`):

| Metric | Measured / Estimated Value | Notes |
| :--- | :--- | :--- |
| **Calendar Span / Active Wall-Clock** | **24.5 h** span · **11.8 h** active (`708.5 min`) | `07/12 19:04 → 08/12 19:33` (excl. idle gaps > 5 min) |
| **Total Parallel Compute** | **20.6 agent-hours** (`19.6 h` eng. + `0.96 h` monitor) | `1.66×` average parallelism across 27 agents |
| **Total LLM Calls & Tokens** | **3,122 calls** · **742.12 M total tokens** | `28.19 M` uncached in · `710.18 M` cached in (**96.18%** hit rate) · `3.76 M` out+think |
| **Equivalent Official Gemini 4 API Cost** | **USD 240.24** *(with 95% cache read)* | Input: USD 80.47 · Cache: USD 104.65 · Output+Think: USD 55.12 |
| **Without Prompt Caching** | **USD 2,228.52** | Context caching saved **USD 1,988.28 (89.2%)** |

> Full breakdown by phase (`v1`–`v4`), model (`gemini-4-neon` / `gemini-4-hydrogen`), and top workers: [docs/RTX3060_6GB_BENCHMARKS.md#en-cost](docs/RTX3060_6GB_BENCHMARKS.md#en-cost).

---

<a id="en-credits"></a>
## 7. Credits & License

[🇧🇷 Ler esta seção em Português](#pt-creditos) · [↑ Top Menu](#top)

Built on top of the outstanding open-source project **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License — see [LICENSE](LICENSE) and [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)). Tested models: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL`, and drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.

---
---

<a id="portugues"></a>
# 🇧🇷 Português (PT-BR)

> Fork pessoal de engenharia de **[Niko1221/Strata](https://github.com/Niko1221/Strata)** focado em rodar **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS` / `UD-Q4_K_XL`) + 20B Engram + DFlash 2** em velocidade máxima e até **128K de contexto** em um **Notebook com RTX 3060 Laptop 6 GB (`sm_86`) + Intel i7-11800H (Tiger Lake AVX-512) + 64 GB DDR4 + SSD SATA**, com binário enxuto (`47,3 MB`, 0 cuBLAS em runtime) e API OpenAI / Anthropic / Responses compatível.

> **Ir rapidamente / Quick Jump:** [🇺🇸 Voltar para English](#english) · [1. Resultados](#pt-resultados) · [2. Evolução v1→v4](#pt-evolucao) · [3. Compilar](#pt-compilar) · [4. API](#pt-api) · [5. Branches](#pt-branches) · [6. Esforço & Custo IA](#pt-custo) · [7. Créditos](#pt-creditos) · [↑ Menu Principal](#top)

---

<a id="pt-resultados"></a>
## 1. Resultados Reais Medidos na RTX 3060 Laptop 6 GB (`i7-11800H` + `64 GB DDR4`)

[🇺🇸 Read this section in English](#en-results) · [↑ Menu Principal](#top)

| Cenário (`strata-rtx3060.exe`, `--no-think`) | Baseline Upstream (`#9`) | **v3 (`3bab4f60c`)** | **v4 (`88ece975f`)** | `qwen4-bare` 4.1 *(from-zero)* | `llama.cpp` 6 GB *(doc.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Slots VRAM (`IQ3_XXS` 64K / 128K)** | `0` | `1.230 / 1.138` | **`2.887 / 2.895`** *(MTP: `2.964`)* | `~2.519 – 2.798` | `~0 – 500` *(≤8K)* |
| **Decode Código Python (512 tok, DF2)** | `5,8 tok/s` | `69,2 tok/s` | **`91,4 tok/s`** *(82,6% acc)* | `31,75 tok/s` | `~8 – 15 tok/s` |
| **Prefill ~1K tok (`bench-prefill-630`)** | `7,6 tok/s` | `484,3 tok/s` *(2,14 s)* | **`701,9 tok/s`** *(1,48 s)* | `304,9 tok/s` *(3,37 s)* | `~100 – 250 tok/s` |
| **Decode Geral / PT-BR (64K)** | `5,8 tok/s` | `44,5 – 53,4 tok/s` | **`65,2 – 77,1 tok/s`** | `27,1 – 37,3 tok/s` | `~8 – 15 tok/s` |
| **Contexto 128K (`MFlashKV`, 1,27 MiB KV)** | OOM | `38,9 tok/s` *(elastic)* | **`653,6` PP · `59,3 – 65,7` dec** *(0 evictions)* | `34,75 – 37,26 tok/s` | Inviável em 6 GB |
| **`UD-Q4_K_XL` 64K + DFlash 2** | `5,8 tok/s` | `40,4 tok/s` *(456 slots)* | **`50,5 – 67,0 tok/s`** *(`1.409` slots, 3,09×)* | `36,18 tok/s` *(128K)* | `~8 – 15 tok/s` |
| **Binário `sm_86-only` / Spills `sm_86`** | `135 MB` | `46,3 MB` / `0` | **`47,3 MB` / `0` spills / `0` cuBLAS runtime** | `19,5 MB` / `0` | `~55 MB` |

- **Relatório completo, metodologia, auditorias e comparativos vs. `qwen4-bare` & engines públicas:** [docs/RTX3060_6GB_BENCHMARKS.md](docs/RTX3060_6GB_BENCHMARKS.md#portugues)
- **Painel HTML interativo (heatmap, ranking, comparador 1-contra-1 e evolução):** [docs/benchmark_dashboard.html](docs/benchmark_dashboard.html)
- **README original do upstream (`Niko1221/Strata`):** [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

---

<a id="pt-evolucao"></a>
## 2. Principais Evoluções do Fork (v1 → v4)

[🇺🇸 Read this section in English](#en-evolution) · [↑ Menu Principal](#top)

### v1 — Fundação `sm_86` + Windows SATA + Tiger Lake AVX-512 (`feat/qwen4-sm86-opt`)
- Fix do `--ple-io ram` no Windows (substituindo `VirtualLock` em mmap frio por `VirtualAlloc` + `ReadFile` sequencial 16 MiB: `20 MB/s → 1.365 MB/s`, **58×** mais rápido).
- Desbloqueio dos kernels AVX-512 VNNI Tiger Lake-safe (`kq512` / `q8k_avx512`) em builds CUDA.
- Experts do MTP em host-mapped `Q4_0` (`930 → 78 MiB` VRAM) e eliminação dos spills hot-path `sm_86`.

### v2 — DFlash 2 em 6 GB + 64K Elastic KV + Head-Alias em RAM (`feat/qwen4-sm86-v2`)
- **DFlash 2 (`qwen4-35b-a3b-dflash2-q4.df2p`) com codebooks `Q4_0` em RAM mapeada (`cudaHostAllocMapped`)** + staging `uint4` em SMEM (`-68,2 MiB` VRAM e **mais rápido** que em VRAM: `2,05 ms/rodada`, `0` spills).
- **Elastic 64K KV (`--kv-grow` 4K → 64K)** com `0 MiB` de VRAM líquida nova e **RAM-shadowed `--prefill-head-alias`** em VMM de VA fixo (`34 ms` DMA PCIe, gatilho `fresh_tokens >= 512`, `0` drops de CUDA Graphs).
- `SuffixDrafter` O(1) com re-lock local `{-1,+1,-2,+2}` e `lookup_max_t=12`, além de calibração TTFT `sm_86`.

### v3 — Binário `sm_86-only` + `GSQ-RCO-IQ3_XXS` + GA106 L2 Persist (`feat/qwen4-sm86-v3`)
- Preset **`windows-sm86-only`** (`strata-rtx3060.exe`, `-65,5%` de tamanho, **58 ELFs `sm_86` puros**, `0` PTX, `0` Blackwell).
- Cobertura **100% AVX-512F/BW/VL/DQ/VNNI `_x4` + ZMM** para todos os tipos de `GSQ-RCO-IQ3_XXS` (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M` — 0 ULP, 0 Zen 5-only) e `+21,8%` de banda no pool CPU.
- **L2 Persistence Pinning** em produção para os 3 MB L2 da GA106 (`2,25 MiB` cap, `miss=Streaming`), `gdn_step_norm` em 64 regs (1 wave nos 30 SMs) e **Bucketing DP em 3 classes** (`2,67%` waste) + realocação bucket-aware no `kvg_ensure`.

### v4 — *RTX 3060 Max-Residency Edition* (`feat/qwen4-sm86-v4` → `main`)
Inspirada na análise forense de VRAM e no intercâmbio técnico com o projeto irmão `qwen4-bare` (*from-zero*):
- **Arenas contíguas `NativeDense` + `STRATA_HC_Q8` + `g_hc_scratch`** (`native_dense.cpp`): elimina 410 `cudaMalloc` individuais e o desperdício de granularidade de 2 MiB no WDDM (**`+554 MiB` reais salvos!**).
- **Native Ampere `mma.sync` + `ldmatrix` + 3-stage `cp.async` WMMA sem `cuBLAS`** (`gemm.cu`) + `/DELAYLOAD:cublas64_13.dll` em `windows-sm86-only`: **`-248 MiB` VRAM steady (`-312 MiB` pico)**, **`6,36×` prefill frio** (zero JIT) e **`0` carregamento de `cublas64_13.dll` em runtime**!
- **`MFlashKV` RAM-Tiered (`--kv-ram-offload`, automático em 128K `6g`):** apenas **`1,27 MiB` de KV VRAM** + *Deduplicated Union-Tiled PCIe Gather* com **`0` evictions** até 128K (`1.440 tok/s` PP em agulha 124K!).
- **Economias complementares de VRAM:** `sp.reserve_taps()` lazy/ephemeral (`+80 MiB`), QSA `idx_pooled` em FP16 + RoPE on-the-fly (`+56/+112 MiB`, `qsa_select.cu` **`0/88` spills**), `Verifier` arena enxuta (`+28 MiB`), **NVML WDDM Guard** (`256 MiB` físicos padrão em `6g`) e `late_mib` recalibrado (`96 MiB`).
- **Velocidade & MTP:** **CPU Pool 1-dispatch fusionado com `static_slices_` + 50 ms hot-spin** (`+21,1%` BW em 8c, `-100%` quant single-thread), **`Q6_K lm_head` `sm_86`** (`1,88×–1,96×` mais rápido em `B=5..8`), **`T=1` `fused_gr_read` `q8_mixed`**, **MTP Shortlist `65536+33` compartilhado (`+171 MiB` salvos, `0-ULP`)** e conversor [`tools/convert_spro_to_strp.py`](tools/convert_spro_to_strp.py).

---

<a id="pt-compilar"></a>
## 3. Como Compilar (Windows 11 + VS 2022 Build Tools + CUDA 13.3)

[🇺🇸 Read this section in English](#en-build) · [↑ Menu Principal](#top)

Abra o **x64 Native Tools Command Prompt for VS 2022** (ou carregue `vcvars64.bat`) e escolha o preset:

```powershell
# 1) Binário enxuto exclusivo para RTX 3060 Laptop (sm_86-real puro, 47 MB, cuBLAS delay-loaded):
cmake --preset windows-sm86-only -S engine
cmake --build --preset windows-sm86-only --target strata

# 2) Binário dual-arch (RTX 3060 sm_86 + RTX 5060 Ti sm_120):
cmake --preset windows-dual-86-120 -S engine
cmake --build --preset windows-dual-86-120 --target strata

# 3) Suítes de testes CPU (446/446 PASS):
cmake --preset cpu-check-native -S engine
cmake --build --preset cpu-check-native
ctest --preset cpu-check-native --output-on-failure
```

---

<a id="pt-api"></a>
## 4. Como Subir a API OpenAI / Anthropic (Scripts em [`scripts/portable/`](scripts/portable/))

[🇺🇸 Read this section in English](#en-api) · [↑ Menu Principal](#top)

Os launchers portáteis estão versionados em [`scripts/portable/`](scripts/portable/) ([`run-laptop-6gb-api.ps1`](scripts/portable/run-laptop-6gb-api.ps1), [`run-desktop-api.ps1`](scripts/portable/run-desktop-api.ps1), [`benchmark-rtx3060-api.ps1`](scripts/portable/benchmark-rtx3060-api.ps1) e [`README-PORTABLE.md`](scripts/portable/README-PORTABLE.md)):

```powershell
# Notebook RTX 3060 6 GB — Modo padrão v4 (64K elástico, auto-seleciona strata-rtx3060.exe + IQ3_XXS + DFlash 2):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\caminho\para\qwen4-35b-a3b"

# Modo 128K (ativa MFlashKV 1,27 MiB VRAM automaticamente, 0 evictions até 128K):
powershell -ExecutionPolicy Bypass -File ".\scripts\portable\run-laptop-6gb-api.ps1" `
  -ModelDir "C:\caminho\para\qwen4-35b-a3b" -LongContext128K

# Opcionais: -Model q4_k_xl | -UseMtp | -KvRamOffload | -VramHeadroomMiB 384 | -HostAddr 0.0.0.0
```

- **OpenAI API:** `http://127.0.0.1:8095/v1/chat/completions` (`model: qwen4-35b-a3b-gsq-rco-iq3_xxs`)
- **Anthropic API:** `http://127.0.0.1:8095/v1/messages` · **Responses API:** `/v1/responses` · **Web UI:** `http://127.0.0.1:8095/`

---

<a id="pt-branches"></a>
## 5. Branches e Tags do Repositório

[🇺🇸 Read this section in English](#en-branches) · [↑ Menu Principal](#top)

| Branch / Tag | Conteúdo |
| :--- | :--- |
| **`main`** / **`v4.0-rtx3060`** | Versão estável mais recente (**v4 — Max-Residency Edition**) + docs e scripts |
| **`upstream-main`** | Espelho intacto do commit base do upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`7f7dda380`) para futuros merges |
| `feat/qwen4-sm86-opt` | Histórico v1 (`7aef45184`) |
| `feat/qwen4-sm86-v2` | Histórico v2 (`fc6f7556b`) |
| `feat/qwen4-sm86-v3` | Histórico v3 (`3bab4f60c`) |
| `feat/qwen4-sm86-v4` | Histórico v4 (`88ece975f` + docs/scripts) |

---

<a id="pt-custo"></a>
## 6. Esforço de Engenharia IA, Uso de Tokens e Custo Equivalente na API (`v1 → v4`)

[🇺🇸 Read this section in English](#en-cost) · [↑ Menu Principal](#top)

Medido diretamente nos logs locais de execução (`transcript.jsonl`) de todos os **27 agentes** deste fork (1 Coordenador + 1 Monitor de Stall + 3 Subagentes de Pesquisa + 22 Workers de Swarm nas fases `v1 → v4`):

| Métrica | Valor Medido / Estimado | Observação |
| :--- | :--- | :--- |
| **Janela / Tempo Ativo (*Wall-Clock*)** | **24,5 h** totais · **11,8 h** ativos (`708,5 min`) | `07/12 19:04 → 08/12 19:33` (descontando pausas > 5 min) |
| **Esforço Paralelo Total** | **20,6 horas-agente** (`19,6 h` eng. + `0,96 h` monitor) | `1,66×` paralelismo médio em 27 agentes |
| **Chamadas de LLM & Tokens** | **3.122 chamadas** · **742,12 M tokens totais** | `28,19 M` input novo · `710,18 M` cache (**96,18%** *hit rate*) · `3,76 M` output+think |
| **Custo Equivalente API Gemini 4** | **USD 240,24** *(com leitura de cache 95%)* | Input: USD 80,47 · Cache: USD 104,65 · Output+Think: USD 55,12 |
| **Sem Prompt Caching** | **USD 2.228,52** | O cache de contexto economizou **USD 1.988,28 (89,2%)** |

> Detalhamento completo por fase (`v1`–`v4`), modelo (`gemini-4-neon` / `gemini-4-hydrogen`) e maiores workers: [docs/RTX3060_6GB_BENCHMARKS.md#pt-custo](docs/RTX3060_6GB_BENCHMARKS.md#pt-custo).

---

<a id="pt-creditos"></a>
## 7. Créditos e Licença

[🇺🇸 Read this section in English](#en-credits) · [↑ Menu Principal](#top)

Baseado no excelente projeto open-source **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (licença MIT — veja [LICENSE](LICENSE) e [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)). Modelos testados: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL` e drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.
