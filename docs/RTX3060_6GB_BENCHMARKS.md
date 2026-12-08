# Relatório Técnico & Benchmarks — Strata RTX 3060 6 GB Fork (v1 → v4)

Este documento registra com transparência metodológica toda a evolução de engenharia do fork **`garciarsdiego/Strata`**, separando estritamente **medições reais em hardware físico** de **faixas documentadas** para outras engines, incluindo o comparativo direto com o motor *from-zero* **`qwen4-bare`**.

> Para visualização interativa (gráficos, tabela heatmap ordenável e comparador 1-contra-1), abra [`docs/benchmark_dashboard.html`](benchmark_dashboard.html).

---

## 1. Hardware de Teste

| Máquina | GPU | CPU / ISA | RAM | Armazenamento | Papel |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Notebook (Alvo Real)** | **NVIDIA RTX 3060 Laptop 6 GB** (`sm_86`, GA106, 30 SMs, 3 MB L2, 336 GB/s GDDR6, PCIe 4.0 x8, 105 W) | **Intel Core i7-11800H** (Tiger Lake, 8c/16t, AVX-512F/BW/VL/DQ/VNNI/VBMI, `WAITPKG=0`) | **64 GB DDR4-3200** Dual Channel (~42–45 GB/s) | **1 TB SSD SATA** (~550 MB/s) | Benchmark real & uso diário |
| **Desktop (Build & Simulação)** | **2× RTX 5060 Ti 16 GB** (`sm_120`, 448 GB/s; testes isolados na GPU 1 com `--vram-reserve-mib 10400` simulando ~5,75 GiB) | **AMD Ryzen 9 9950X** (16c/32t, Zen 5) | **64 GB DDR5-4800** | NVMe SSD | Compilação, paridade, A/B e ref. 16 GB |

**Regra fixa de produção no Notebook:** zero streaming de pesos/PLE a partir do SSD SATA durante a inferência (`--ple-io ram`, `disk_on: false`); todo o pool de experts e os 10,73 GiB de Engram/PLE ficam residentes nos 64 GB de RAM.

---

## 2. Evolução Real na RTX 3060 Laptop 6 GB (Baseline → v4)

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

### Detalhamento por Prompt na RTX 3060 6 GB Real (v4 `strata-rtx3060.exe`)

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

## 3. Raio-X Forense da VRAM: Como Saltamos de `1.230` para `2.887` Slots na v4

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

## 4. Comparativo: Strata v4 vs. `qwen4-bare` (From-Zero) vs. Engines Públicas

### 4.1 Medição Direta no Mesmo Hardware (Notebook RTX 3060 6 GB & Desktop GPU 1 Cap 6 GB)

| Engine | Ambiente | Slots (`IQ3_XXS`) | Prefill ~1K (`tok/s`) | Decode Geral (`tok/s`) | Decode Código 512t (`tok/s`) | 128K Decode (`tok/s`) | Binário / Dependências |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Strata v4 (`strata-rtx3060.exe`)** | **RTX 3060 6 GB Real** | **2.887 – 2.964** | **701,9** | **65,2 – 77,1** | **91,4** | **59,3 – 65,7** | `47,3 MB` (`sm_86`, 0 cuBLAS runtime) + API HTTP |
| **`qwen4-bare` Fase 4.1 (`qwen4-bare-rtx3060.exe`)** | **RTX 3060 6 GB Real** | 2.519 – 2.798 | 304,9 | 27,1 – 37,3 | 31,75 | 34,75 – 37,26 | **`19,5 MB`** C++20/CUDA **100% from-zero** (0 deps) |
| **Strata v4 (`strata.exe`)** | Desktop GPU 1 (sim 5,75 GB) | 2.796 – 2.873 | **1.624,4** | **158,5 – 171,8** | **232,1** *(8c: `200,0`)* | **117,9** *(124K: `1.440` PP)* | `137,2 MB` dual-arch |
| **`qwen4-bare` Fase 4.1 (`qwen4-bare.exe`)** | Desktop GPU 1 (sim 5,5 GB) | 2.519 – 2.798 | 669,1 | 79,6 – 84,3 | 92,98 | 79,59 | `39,8 MB` dual-arch |
| **Strata v4 (16 GB Full)** | Desktop GPU 1 (16 GB) | **10.240 / 10.240** | **2.391,6** | **184,3** | **287,8** | — | 100% VRAM residency |

### 4.2 Intercâmbio Técnico Bidirecional (Strata Fork ↔ `qwen4-bare` From-Zero)

Os dois projetos evoluíram em paralelo e se retroalimentaram:
- **O que o Strata v4 portou do `qwen4-bare`:** arenas contíguas `NativeDense`/`HC_Q8`, NVML WDDM guard, `MFlashKV` (`1,27 MiB` @ 128K + Union-Tiled gather), `idx_pooled` FP16 + RoPE on-the-fly, MTP shortlist `65536+33` (`0 MB`), `SpinPool` 1-dispatch + `50 ms` hot-spin, `Q6_K` SMEM multi-row GEMV, perfil SPRO `IQ3_XXS` calibrado e eliminação do cuBLAS via WMMA nativo.
- **O que o `qwen4-bare` 4.1 portou do Strata:** DFlash 2 nativo em `163,7 MiB` (codebooks host-mapped + `uint4` SMEM), CUDA VMM Head-Alias (`37,5 ms`) + Layer-Major `chunk=1024`, `iq512x` multi-token CPU + fix `-128` no `IQ1_M`, L2 persistence `2,25 MiB` e DeltaNet 1-wave.
- **Por que o Strata v4 ainda abre `2,3×–2,9×` no Notebook real:** Whole-Model `TokenGraph` + `Verifier` Window Graph com doorbell na GPU, overlap simultâneo CPU (`iq512x` 1-dispatch) + PCIe no verify, `kIlRows58_86` (`1,96×` em `B=5..8`) e Layer-Major `chunk=2048–4096` com `mma.sync`/`ldmatrix`/`cp.async`.
- **Onde o `qwen4-bare` 4.1 se destaca:** motor **100% do zero em `19,5 MB`** (zero Python, zero cuBLAS, 784/784 funções 0 spills), Zero-Copy DMA via `cudaHostRegister` e perfil SPRO misto (`PT-BR + Código`).

### 4.3 Comparativo com Engines Públicas (Dados Documentados para Setups Equivalentes)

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

## 5. Auditorias Automatizadas da v4 (`88ece975f`)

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

## 6. Nota sobre Portabilidade para GPUs Pascal (`GTX 1060 6 GB`, `sm_61`)

O código v4 já contém a base `STRATA_EXPERIMENTAL_SM60=ON` em `engine/cmake/backends/cuda.cmake`. Para compilar para **GTX 1060 6 GB (`sm_61`) + i7-8750H (AVX2) + 32 GB RAM + NVMe**:
1. Instalar **CUDA Toolkit 12.8/12.9** (CUDA 13.x removeu `sm_61`);
2. Proteger 1 chamada `__match_any_sync` em `qsa_select.cu:2639` com `#if __CUDA_ARCH__ >= 700` e habilitar `native_q6_k_smem_mmvq_kernel` em `sm_61`;
3. Rodar `IQ3_XXS` com `--ple-io direct` (aproveitando o NVMe e economizando 10,73 GiB de RAM nos 32 GB), `--conversation-cache-mib 2048` e `--pool-workers 5`.
