# Strata — Fork RTX 3060 6 GB (`Qwen4-35B-A3B` + 20B Engram, v1 → v4)

> Fork pessoal de engenharia de **[Niko1221/Strata](https://github.com/Niko1221/Strata)** focado em rodar **Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS` / `UD-Q4_K_XL`) + 20B Engram + DFlash 2** em velocidade máxima e até **128K de contexto** em um **Notebook com RTX 3060 Laptop 6 GB (`sm_86`) + Intel i7-11800H (Tiger Lake AVX-512) + 64 GB DDR4 + SSD SATA**, com binário enxuto (`47,3 MB`, 0 cuBLAS em runtime) e API OpenAI / Anthropic / Responses compatível.

[![Version](https://img.shields.io/badge/release-v4.0--rtx3060-0ab887)](https://github.com/garciarsdiego/Strata/releases)
[![Target GPU](https://img.shields.io/badge/GPU-RTX%203060%206GB%20sm__86-76b900)](docs/RTX3060_6GB_BENCHMARKS.md)
[![Dual Arch](https://img.shields.io/badge/Desktop-RTX%205060%20Ti%20sm__120-3b82f6)](docs/RTX3060_6GB_BENCHMARKS.md)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## Resultados Reais Medidos na RTX 3060 Laptop 6 GB (`i7-11800H` + `64 GB DDR4`)

| Cenário (`strata-rtx3060.exe`, `--no-think`) | Baseline Upstream (`#9`) | **v3 (`3bab4f60c`)** | **v4 (`88ece975f`)** | `qwen4-bare` 4.1 *(from-zero)* | `llama.cpp` 6 GB *(doc.)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Slots VRAM (`IQ3_XXS` 64K / 128K)** | `0` | `1.230 / 1.138` | **`2.887 / 2.895`** *(MTP: `2.964`)* | `~2.519 – 2.798` | `~0 – 500` *(≤8K)* |
| **Decode Código Python (512 tok, DF2)** | `5,8 tok/s` | `69,2 tok/s` | **`91,4 tok/s`** *(82,6% acc)* | `31,75 tok/s` | `~8 – 15 tok/s` |
| **Prefill ~1K tok (`bench-prefill-630`)** | `7,6 tok/s` | `484,3 tok/s` *(2,14 s)* | **`701,9 tok/s`** *(1,48 s)* | `304,9 tok/s` *(3,37 s)* | `~100 – 250 tok/s` |
| **Decode Geral / PT-BR (64K)** | `5,8 tok/s` | `44,5 – 53,4 tok/s` | **`65,2 – 77,1 tok/s`** | `27,1 – 37,3 tok/s` | `~8 – 15 tok/s` |
| **Contexto 128K (`MFlashKV`, 1,27 MiB KV)** | OOM | `38,9 tok/s` *(elastic)* | **`653,6` PP · `59,3 – 65,7` dec** *(0 evictions)* | `34,75 – 37,26 tok/s` | Inviável em 6 GB |
| **`UD-Q4_K_XL` 64K + DFlash 2** | `5,8 tok/s` | `40,4 tok/s` *(456 slots)* | **`50,5 – 67,0 tok/s`** *(`1.409` slots, 3,09×)* | `36,18 tok/s` *(128K)* | `~8 – 15 tok/s` |
| **Binário `sm_86-only` / Spills `sm_86`** | `135 MB` | `46,3 MB` / `0` | **`47,3 MB` / `0` spills / `0` cuBLAS runtime** | `19,5 MB` / `0` | `~55 MB` |

- **Relatório completo, metodologia, auditorias e comparativos vs. `qwen4-bare` & engines públicas:** [docs/RTX3060_6GB_BENCHMARKS.md](docs/RTX3060_6GB_BENCHMARKS.md)
- **Painel HTML interativo (heatmap, ranking, comparador 1-contra-1 e evolução):** [docs/benchmark_dashboard.html](docs/benchmark_dashboard.html)
- **README original do upstream (`Niko1221/Strata`):** [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)

---

## Principais Evoluções do Fork (v1 → v4)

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
Inspirada na análise forense de VRAM e no intercâmbio técnico com o projeto irmão `qwen4-bare` (from-zero):
- **Arenas contíguas `NativeDense` + `STRATA_HC_Q8` + `g_hc_scratch`** (`native_dense.cpp`): elimina 410 `cudaMalloc` individuais e o desperdício de granularidade de 2 MiB no WDDM (**`+554 MiB` reais salvos!**).
- **Native Ampere `mma.sync` + `ldmatrix` + 3-stage `cp.async` WMMA sem `cuBLAS`** (`gemm.cu`) + `/DELAYLOAD:cublas64_13.dll` em `windows-sm86-only`: **`-248 MiB` VRAM steady (`-312 MiB` pico)**, **`6,36×` prefill frio** (zero JIT) e **`0` carregamento de `cublas64_13.dll` em runtime**!
- **`MFlashKV` RAM-Tiered (`--kv-ram-offload`, automático em 128K `6g`):** apenas **`1,27 MiB` de KV VRAM** + *Deduplicated Union-Tiled PCIe Gather* com **`0` evictions** até 128K (`1.440 tok/s` PP em agulha 124K!).
- **Economias complementares de VRAM:** `sp.reserve_taps()` lazy/ephemeral (`+80 MiB`), QSA `idx_pooled` em FP16 + RoPE on-the-fly (`+56/+112 MiB`, `qsa_select.cu` **`0/88` spills**), `Verifier` arena enxuta (`+28 MiB`), **NVML WDDM Guard** (`256 MiB` físicos padrão em `6g`) e `late_mib` recalibrado (`96 MiB`).
- **Velocidade & MTP:** **CPU Pool 1-dispatch fusionado com `static_slices_` + 50 ms hot-spin** (`+21,1%` BW em 8c, `-100%` quant single-thread), **`Q6_K lm_head` `sm_86`** (`1,88×–1,96×` mais rápido em `B=5..8`), **`T=1` `fused_gr_read` `q8_mixed`**, **MTP Shortlist `65536+33` compartilhado (`+171 MiB` salvos, `0-ULP`)** e conversor [`tools/convert_spro_to_strp.py`](tools/convert_spro_to_strp.py).

---

## Como Compilar (Windows 11 + VS 2022 Build Tools + CUDA 13.3)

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

## Como Subir a API OpenAI / Anthropic (Scripts em [`scripts/portable/`](scripts/portable/))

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

## Branches do Repositório

| Branch / Tag | Conteúdo |
| :--- | :--- |
| **`main`** / **`v4.0-rtx3060`** | Versão estável mais recente (**v4 — Max-Residency Edition**) + docs e scripts |
| **`upstream-main`** | Espelho intacto do commit base do upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`7f7dda380`) para futuros merges |
| `feat/qwen4-sm86-opt` | Histórico v1 (`7aef45184`) |
| `feat/qwen4-sm86-v2` | Histórico v2 (`fc6f7556b`) |
| `feat/qwen4-sm86-v3` | Histórico v3 (`3bab4f60c`) |
| `feat/qwen4-sm86-v4` | Histórico v4 (`88ece975f` + docs/scripts) |

---

## Créditos e Licença

Baseado no excelente projeto open-source **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (licença MIT — veja [LICENSE](LICENSE) e [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)). Modelos testados: `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL` e drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.
