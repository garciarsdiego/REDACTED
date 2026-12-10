# Strata v5.2 Qwen4-35B-A3B Portable Package ("3-GPU Lab + Selective Upstream Port @ 7db50583b")

Self-contained portable distribution of our `v5.2` (`feat/upstream-cherry-v5.2`, branched from `v5.1-3gpu-lab` @ `349ea78d2`, selectively ported from [`Niko1221/Strata @ 7db50583b`](https://github.com/Niko1221/Strata)) fork, shipping dedicated CUDA static-runtime binaries for **Desktop Blackwell (`2× RTX 5060 Ti 16 GB sm_120a` + Zen 5)**, **Ampere 6 GB Laptops (`RTX 3060 Laptop sm_86` + Tiger Lake AVX-512)**, and **Pascal 6 GB Laptops (`GTX 1060 6 GB sm_61` + Coffee Lake AVX2 + 32 GB RAM + NVMe via CUDA 12.9)**, plus native **Adaptive-Looped Qwen4 v3** and persistent streaming `--session-log` + Markdown exporter.

## Contents

- `strata-sm120.exe` (**`52.36 MiB`**) — Dedicated **`sm_120a`-only** Blackwell + Zen 5 (`/arch:AVX512` + `AVX512_BF16`) binary (`62 × sm_120a` ELFs ONLY, `0 sm_86`, `0 PTX`, `STRATA_WITH_LOOP=1`, **`0` CUDA spill violations** across all CUDA 13.3 kernels). Auto-selected by `run-desktop-api.ps1` on pure `12.x` GPUs.
- `strata-rtx3060.exe` (**`46.03 MiB`**) — Dedicated **`sm_86`-only** binary for RTX 3060 Laptop (`58 × sm_86` ELFs ONLY, `0 sm_120`, `0 PTX`, `STRATA_WITH_LOOP=1`, hard imports ONLY `KERNEL32.dll` + `ADVAPI32.dll` with **`cublas64_13.dll` strictly `/DELAYLOAD`**, **`0` CUDA spill violations**; 100% Tiger Lake i7-11800H safe). Auto-selected by `run-laptop-6gb-api.ps1` on `sm_86`.
- `strata-gtx1060.exe` (**`47.33 MiB`**) — Dedicated **`sm_61`-only** Pascal binary built with CUDA 12.9 (`60 × sm_61` ELFs, `STRATA_EXPERIMENTAL_SM60=ON`, `STRATA_WITH_LOOP=1`, native `sm_61` `nv_defaults`, `39.5 tok/s` `think-code` & `128K MFlashKV` on 2016 GTX 1060 6 GB!). Auto-selected by `run-laptop-6gb-api.ps1` on `CC 6.1` (ship alongside `cublas64_12.dll` / `cublasLt64_12.dll` / `cudart64_12.dll`).
- `strata.exe` (**`133.44 MiB`**) — Dual-arch portable binary (`sm_86` + `sm_120`/`sm_120a`, `STRATA_WITH_LOOP=1`, **`0` CUDA spill violations**) for mixed-GPU setups or `-UseDualArch`.
- `export-session-log.py` — Converts `--session-log` JSONL files (capturing TPS, PP, TTFT, reasoning tokens, draft acc, expert hit, `loop_avg_passes`, errors, and streamed `tool_names`) into Markdown reports (`-o report.md`) or `--json`.
- `cublas64_13.dll`, `cublasLt64_13.dll` — Bundled CUDA 13.3 cuBLAS runtime DLLs (`binary_deps.py` PASS + clean-`PATH` `C:\Windows\System32` launch PASS on both binaries; zero CUDA Toolkit or VC++ Redistributable installs required).
- `qwen4-35b-a3b-dflash2-q4.df2p` (`212.34 MiB`) — Packed Q4_0 DFlash2 speculative drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, `--q4_0 --q4_0-selector`, 81 tensors, 5 layers, taps `19,23,27,31,35`).
- `expert-profile-40x256.iq3xxs.calibrated.bin` (`81,944 B`) — Bundled Strata `STRP` v1 calibrated routing profile for `GSQ-RCO-IQ3_XXS` so even if a user did not copy a profile into `iq3_xxs\`, the ExpertCache starts hot from token 0.
- `draft_vocab_latin.bin` (`248 KB`) — Optional 62,102-token Latin pruned draft vocabulary (default uses `STRATA_DF2_HEAD=native` for full 248K multilingual/code coverage at 0 extra head VRAM).
- `server/` — Self-contained Strata OpenAI/Anthropic-compatible HTTP API server (`serve/server.py`, `strata_control/drafting.py`, `tools/`).
- `run-laptop-6gb-api.ps1` — Unified 6 GB Laptop launcher (v5.1) auto-selecting `strata-rtx3060.exe` on `sm_86` and `strata-gtx1060.exe` on `sm_61`, RAM-aware `--ple-io direct` + `ConvCache=2048 MiB` on ≤40 GB hosts (`--ple-io ram` + `12288 MiB` on 64 GB), `Pascal auto-MFlashKV`, NVML `256 MiB` WDDM guard, `-LongContext128K`, `-LoopSidecar`/`-LoopMode`/`-LoopKvMode`, `-LogSession`/`-SessionLog`, and `-UseMtp` (`--mtp-shortlist 65536`).
- `run-desktop-api.ps1` — Desktop launcher auto-selecting `strata-sm120.exe` on pure Blackwell `12.x` GPUs (`-UseDualArch` fallback to `strata.exe`), supporting `-Gpu "0,1" -LayerSplit auto` (2× GPU PP2), `-Topology layer_split|peer_device`, custom fine-tune GGUF/PLE (`-PleGguf`, `-ModelName`, `ple-source.txt`), **Adaptive-Looped Qwen4 v3** (`-LoopSidecar`, `-LoopMode off|adaptive|max_depth`, `-LoopTau1`, `-LoopTau2`, `-LoopKvMode commit_p1|per_pass`), and persistent streaming session logs (`-LogSession`, `-SessionLog <path>`).
- `requirements-server.txt`, `notices/nvidia-cuda-runtime.txt`, `LICENSE`.

## Prerequisites & Copying `GSQ-RCO-IQ3_XXS`

1. **NVIDIA Driver:** Windows driver supporting CUDA 13 (`>= 580.65`). No CUDA Toolkit or Visual C++ Redistributable is required.
2. **Python 3.10+** (only for the OpenAI HTTP API wrapper; `strata-rtx3060.exe` and `strata.exe` have zero Python dependency):
   ```powershell
   pip install -r requirements-server.txt
   ```
3. **Model & Pack Folder Layout** (e.g., `D:\qwen4-35b-a3b\` or `%USERPROFILE%\Documents\Strata\Models\qwen4-35b-a3b\`):
   - **Shared files (required for both quants):**
     - `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (10.73 GiB shared PLE Engram table)
     - `expert-profile-40x256.bin` (initial routing profile)
     - `qwen4-35b-a3b-dflash2-q4.df2p` (also bundled in this portable folder)
   - **Recommended `GSQ-RCO-IQ3_XXS` subfolder (`iq3_xxs\`, ~16.2 GiB total — `2,796` VRAM expert slots & zero-eviction 128K MFlashKV on 6 GB!):**
     - `iq3_xxs\trunk40-iq3xxs.gguf` (`14.02 GiB`)
     - `iq3_xxs\pack-iq3xxs\` (`dense.bin`, `index.txt`, `native_experts.txt`, `tokenizer\`)
     - `iq3_xxs\expert-profile-40x256.bin` (optional; falls back automatically to bundled `expert-profile-40x256.iq3xxs.calibrated.bin`)
     - `iq3_xxs\mtp-rt-iq3xxs\` (optional MTP fallback)
   - **Optional `UD-Q4_K_XL` fallback:** `trunk40.gguf` + `packs\qwen4-35b-a3b-ud-q4_k_xl\` (auto-selected whenever `iq3_xxs\` is absent or `-Model q4_k_xl` is passed; `1,356` VRAM slots in v4, `+189.7%` vs v3!).

## Quick Start

### Laptop (RTX 3060 6 GB `sm_86`, i7-11800H, 64 GB RAM)

```powershell
# Default v4: auto-detects GSQ-RCO-IQ3_XXS (fallback UD-Q4_K_XL), auto-selects strata-rtx3060.exe on sm_86,
# Native WMMA GEMM (0 MiB cuBLAS), NVML 256 MiB physical WDDM headroom, DFlash2 + 64K elastic k8v4 + 12 GiB RAM prefix cache
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095

# Enable 128K long-context mode (auto-MFlashKV q4_0_ram: ~1.27 MiB KV VRAM, 0 ExpertCache evictions on BOTH IQ3_XXS & Q4_K_XL!)
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095 -LongContext128K

# Opt-in MFlashKV at 64K (~1.21 MiB KV VRAM, 0 ExpertCache evictions)
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095 -KvRamOffload

# Use MTP fallback with shared 0-MiB shortlist (--mtp-shortlist 65536, ~2,873 slots)
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095 -UseMtp

# Force a specific quant, adjust NVML headroom, opt out of MFlashKV, or force dual-arch binary
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095 -Model q4_k_xl -VramHeadroomMiB 320
.\run-laptop-6gb-api.ps1 -Gpu 0 -Port 8095 -LongContext128K -NoKvRamOffload -UseDualArch
```

### Desktop (2× RTX 5060 Ti 16 GB `sm_120a`, Ryzen 9 9950X, 64 GB DDR5)

```powershell
# Default v5 on 2x RTX 5060 Ti (auto-selects strata-sm120.exe, 128K k8v4, PP2 K=20, DFlash 2, 100% VRAM experts + session log):
.\run-desktop-api.ps1 -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-tunadao" `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 -LogSession

# Base Qwen4-35B-A3B (UD-Q4_K_XL) with native Adaptive-Looped v3 (commit_p1 saves 936 MiB KV VRAM):
.\run-desktop-api.ps1 -ModelDir "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b" -Model q4_k_xl `
  -Gpu "0,1" -LayerSplit auto -LongContext128K -Port 8080 `
  -LoopSidecar "C:\Users\Diego\Documents\Strata\Models\qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors" `
  -LoopMode adaptive -LoopKvMode commit_p1 -LogSession

# Export session log JSONL to Markdown report (TPS, PP, TTFT, streaming tool_names, loop_avg_passes, errors):
python .\export-session-log.py .\logs\session-YYYYMMDD-HHMMSS.jsonl -o session_report.md

# Single GPU 16 GB or simulated 6 GB laptop cap:
.\run-desktop-api.ps1 -Gpu 1 -Port 8095 -LongContext128K
.\run-desktop-api.ps1 -Gpu 1 -Port 8095 -Simulate6GB -LongContext128K
```

## What's New in v5.2 ("Selective Upstream Port from `Niko1221/Strata @ 7db50583b`")

Selectively ported from 235 audited upstream commits (`7f7dda380..7db50583b`) on top of `v5.1-3gpu-lab`, preserving our GGUF + DFlash 2 + `MFlashKV` + `Adaptive-Looped` v3 stack and zero-spill CUDA budget (`241/241` `cpu-check-native`, `45/45` Python `unittest`, `0` CUDA spills across all 3 CUDA 13.3 presets, `12/12` `qsa_parity` on `sm_120a` & `sm_61`):

- **P0 Reliability Fixes (Always ON):**
  - `EMPTY-0229` (`frontend.py`): `_quoted_think_end` tracks code-fence state, fixing empty replies on `GSQ-RCO-IQ3_XXS` when ```` ``` ```` is glued to `</think>` (`244.6 tok/s` Desktop, `62.5 tok/s` RTX 3060, `39.5 tok/s` GTX 1060).
  - Web Monitor 1-token decode guards + About card `NaN` fix (`app.js`), Windows `WinError 32` state-file cleanup retry (`runtime.py`), `/health` dead-engine check (`runner.py`), and DFlash 2 OOM narrow-window retry preserving `STRATA_VERIFY_TRUNC_TAU` (`generate.cpp`).
- **Promoted Default-ON Switches (Verified via Live 3-GPU A/B):**
  - `STRATA_Q4_ELASTIC_IX` (**default ON** whenever CUDA VMM is available; opt-out **`STRATA_Q4_ELASTIC_IX=0`**): Indexer-only `ElasticPool` (`kvg.ix_only`) stacked with `FP16 idx_pooled` + `+64` tail-block guard for both `--kv-grow` and `MFlashKV` (`>= 64K`). 100% lossless; reclaims **+52 expert slots (+60 MiB VRAM)** at 128K `MFlashKV` on **both** RTX 3060 (`2,909 -> 2,961`) and GTX 1060 (`2,699 -> 2,751`), and **+17 slots** at 64K `k8v4` on RTX 3060 (`2,901 -> 2,918`).
  - `STRATA_QSA_K8V4_TC` (**default ON** on `sm_80+`, skipped on `sm_61`; opt-out **`STRATA_QSA_K8V4_TC=0`** or **`STRATA_EXACT=1`**): `m16n8k32` IMMA `k8v4` prompt attention (`0` spills). Delivers **+7.2%** (`3,980.0 -> 4,265.5 tok/s`) at 11.2K and **+11.8%** (`5,014.3 -> 5,606.9 tok/s`) at 38.6K on 2× RTX 5060 Ti (identical greedy output), and **+7.5%** (`1,184.0 -> 1,273.2 tok/s`) at 20K on RTX 3060.
- **New Opt-In Switches (Default OFF):**
  - `STRATA_QSA_LSA_SCAN=1` (default threshold `STRATA_QSA_LSA_MIN_TOK=65536`; `SORT_OUT=true` + `FP16 idx_pooled` + `sm_61` FP32 fallback; kept opt-in since <64K is slower).
  - `STRATA_QSA_VERIFY_SHARE=1` (lossy verify anchor sharing `M=2..9`, `kv_mode == 0` single-stream only; disabled by `STRATA_EXACT=1` or `STRATA_QSA_VERIFY_SHARE_EXACT=1`).
  - `--prefill-yield-tokens N` / `STRATA_PREFILL_YIELD_TOKENS=N` (plus `STRATA_PREFILL_YIELD_TOKENS_EXACT=1`; engine-only CLI/env cutting p99 ITL under `--serve --batch >= 2` with `0%` single-stream overhead).

## What's New in v5 ("Blackwell `sm_120` Desktop + 2× GPU PP2 + Adaptive-Looped Qwen4 v3")

- **`strata-sm120.exe` (`51.89 MiB`, 62/62 pure `sm_120a` ELFs, 0 PTX, 0 spills across 3,600 kernels):** First-class 36-SM RTX 5060 Ti unlock (`nv8211 sku=4`, `bw_q4 sku=6`, 36-SM `native_mmvq` `1.75×–2.46×` on `Q4_K`/`Q6_K`), dynamic `16.00 MiB` L2 persistence (7.1× old cap), register-resident QSA block scorer (`1.56×–1.76×` at 131K), 3-barrier + `__stcs` GDN rollback, 0-spill `native_gu_swiglu_kernel` (17 `sm_120` spills eliminated), and `gr_up75_kernel` 4 blk/SM occupancy.
- **2× RTX 5060 Ti WDDM PP2 (`K=20`) Speedups & `-571 MiB` VRAM Saved:** Per-stage async `commit()` overlapping `DFlash2::draft`, persistent `SplitOverlapWorker` (`STRATA_SPLIT_OVERLAP=1` default ON), coalesced 2D `gather_taps`, `STRATA_HANDOFF_PIPE=4` WDDM prefill default, GPU `ple_q5_0_dequant` + `gather_raw_compact`, 16 GiB WDDM pin cap, and fixed `1,000 MiB` false draft-head reserve (`qwen4-tunadao` `128K k8v4`: **261.6 tok/s** Python +7.0%, **175.8 tok/s** PT-BR +3.0%, **4,123.6 tok/s** 11.5K PP, `13,835 / 13,416 MiB` VRAM).
- **Native `Adaptive-Looped-Qwen4-35B-A3B` v3 + `commit_p1`:** Full `workspace_entry` + sparse `cross_pass_mixers.{15,19,23,27}` + 4-stream HC syndrome early-exit (`tau1=2.536153`, `tau2=2.607781`) + `commit_p1` saving **936 MiB** KV VRAM, controllable per-request via `loop_mode: "off" | "adaptive" | "max_depth"` and reported via `loop_avg_passes`.
- **Persistent Streaming `--session-log` + `export-session-log.py`:** Atomic per-turn JSONL logger capturing `tool_names` even across `stream: true` deltas, TPS, PP, TTFT, reasoning tokens, draft acc, expert hit, `loop_avg_passes`, and errors.

## What's New in v4 ("RTX 3060 Max-Residency Edition", Tier 1 + Tier 2)

- **2.2x–2.9x More VRAM Expert Residency on 6 GB (`1,260 -> 2,796` `IQ3_XXS` slots, `+121.9%`; `468 -> 1,356` `UD-Q4_K_XL` slots, `+189.7%`):**
  - **Native Ampere WMMA BF16/FP16 GEMM (`STRATA_NATIVE_WMMA_GEMM=1`, auto on `sm_86`) + `/DELAYLOAD:cublas64_13.dll`:** Eliminates `cublasCreate` on `sm_86` (`~248 MiB` saved, `0 MiB` cuBLAS drop on `sp.init()`), cutting post-cache `late_mib` from `384 MiB` to `96 MiB`.
  - **NVML WDDM Physical VRAM Guard (`STRATA_VRAM_FREE=device` auto under `--vram-profile 6g`):** Dynamically queries `nvml.dll` physical free VRAM (recovering the WDDM `cudaMemGetInfo` reporting gap safely with graceful commit-cap retry), with approved **`256 MiB`** default headroom (`192/256/320` WDDM guard band, configurable `128..4096`).
  - **Contiguous `NativeDense` / `HC_Q8` Arenas + Shared `HC` Scratch + `0 MiB` MTP Shortlist (`--mtp-shortlist 65536`):** Eliminates per-tensor alignment fragmentation and frees `+170 MiB` in MTP mode (`2,873` `IQ3_XXS` slots) by slicing borrowed `output.weight` rows + 33 special control tokens directly.
  - **Lazy/Ephemeral Prefill Taps (`0 MiB` pinned during decode) + FP16 `idx_pooled` & On-the-Fly RoPE (`+56/+112 MiB`) + Shrunk `30.6 MiB` `Verifier` Arena + Zero-Spill `qsa_select.cu` (`0` stack/local across all 88 kernels).**
- **Zero-Eviction 128K `MFlashKV` RAM-Tiered KV (`--kv-ram-offload`, auto-enabled at `128K` under 6G):**
  - Keeps full 128K Q4_0 KV in pinned host RAM with a **`1.27 MiB`** shared VRAM gather pool across all 10 QSA layers (`kv=q4_0_ram`), GQA-8 SMEM-staged deduplicated union-tiled PCIe gather, and **0 ExpertCache evictions** at any context length (`2,805` slots flat from 0 -> 128K on `IQ3_XXS`, `1,361` slots on `UD-Q4_K_XL`; 66K & 124K needle PASS).
- **CPU Pool & `sm_86` Decode Kernel Speedups:**
  - **1-Dispatch Fused Static-Slices CPU Pool + 50 ms Hot-Spin:** `-50%` wake phases, `-100%` `quant_ms`, **`+21.1%` effective CPU pool GB/s** (`27.88 -> 33.75 GB/s`, peak `34.16 GB/s` on 8c).
  - **Fast `sm_86` `Q6_K` `lm_head` (`B=1..8`):** Zero-spill SMEM-cached `native_q6_k_smem_mmvq_kernel<1..6>` (`+17.1%` at `B=2`, `422.7 GB/s` at `B=1`) + `kIlRows58_86` (`1.88x–1.96x` faster across `B=5..8` DFlash2 verify windows).
  - **Counter-Free `T=1` `fused_gr_read` `q8_mixed`:** Fuses `HC_post + RMSNorm + Q8_1` with zero atomics and CUDA Graph safety.
  - **Calibrated `IQ3_XXS` Profile Converter & Bundled Fallback (`tools/convert_spro_to_strp.py`):** Ships `expert-profile-40x256.iq3xxs.calibrated.bin` right inside the portable folder.

## Verified Benchmarks (GPU 1: RTX 5060 Ti 16 GB, `STRATA_NATIVE_WMMA_GEMM=1`, 6 GB Cap via `--vram-reserve-mib 10400`)

| Configuration | Slots (`cache MiB`) v3 -> **v4** | `nvidia-smi` VRAM (ready->peak) | Prompt 5 PT-BR Dec (`hit%`) | `bench-630` (1,037t) PP Cold/Warm | `bench-630` Dec Cold/Warm | `py-lru` 512t Dec (v3 -> **v4**) / Needles |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`IQ3_XXS` 64K + DF2** (15w) | `1,260` (`1,446`) -> **`2,796` (`3,189`, +121.9%)** | `5,644 -> 5,648 MiB` | `89.5` -> **`136.9`** (`82.4%`) | `1,072.9/1,353.5` -> **`1,624.4 / 1,601.3`** | `119.8/124.0` -> **`158.5 / 171.8`** (`90.1%`) | `147.2` -> **`232.1 tok/s`** (**+57.7%**) |
| **`IQ3_XXS` 64K + DF2** (8c i7-11800H sim) | `1,260` (`1,446`) -> **`2,796` (`3,189`, +121.9%)** | `5,644 -> 5,648 MiB` | `107.8` -> **`144.4`** (`82.6%`) | `1,000.0/1,188.9` -> **`1,632.3 / 1,519.9`** | `114.5/126.7` -> **`173.5 / 165.3`** (`89.2%`) | `147.4` -> **`200.0 tok/s`** (**+35.7%**) |
| **`IQ3_XXS` 64K + MTP** (`--mtp-shortlist 65536`) | `1,248` (`1,433`) -> **`2,873` (`3,277`, +130.2%)** | `5,624 -> 5,626 MiB` (`0 MB` `dhead_`) | `89.3` -> **`121.8`** (`83.6%`) | `1,035.2/1,508.9` -> **`1,675.3 / 1,662.7`** | `112.3/113.2` -> **`134.6 / 141.5`** (`90.7%`) | `120.6` -> **`152.5 tok/s`** (**+26.5%**) |
| **`IQ3_XXS` 128K + DF2** (auto `MFlashKV`) | `1,167` (`1,340`) -> **`2,805` (`3,199`, +140.4%)** | `5,644 -> 5,648 MiB` (`1.27 MiB` KV) | `102.3` -> **`117.3`** (`82.0%`) | — | — | **66K Needle PASS** (`1,551.3` PP / `95.9` Dec); **124K Needle PASS** (`1,439.7` PP / `117.9` Dec, **`0` evicted**) |
| **`UD-Q4_K_XL` 64K + DF2** (15w) | `468` (`929`) -> **`1,356` (`2,700`, +189.7%)** | `5,648 -> 5,652 MiB` | `49.3` -> **`90.0`** (`57.3%`) | `770.5` -> **`1,395.5 / 1,347.8`** | `82.0` -> **`94.4 / 96.7`** (`57.6%`) | `86.1` -> **`119.7 tok/s`** (**+39.0%**) |
| **`UD-Q4_K_XL` 128K + DF2** (auto `MFlashKV`) | **`1,361` (`2,711`)** (`kv=q4_0_ram`, `1.27 MiB` KV) | `5,650 -> 5,654 MiB` | **`78.5`** (`55.2%`) | — | — | **24K Needle PASS** (`1,712.3` PP / `77.9` Dec, **`0` evicted**) |
| **Desktop 16 GB Ref (`IQ3_XXS`, headroom `384`)** | **`10,240 / 10,240` (100% VRAM residency)** | `14,597 MiB` (`838` CUDA / `1,454` NVML free) | **`171.7`** (`100%` device hits) | **`2,377.9 / 2,391.6`** | **`184.0 / 184.3`** | **`287.8 tok/s`** |

## Verified Live HTTP API Smoke Tests (`run-laptop-6gb-api.ps1`, GPU 1, `VramReserveMiB 10400`)

- **Smoke A (64K Default, `-Model auto` -> `iq3_xxs` + DFlash2):** HTTP 200 on `/health`, `/v1/models`, `/v1/status`, `/metrics` (`expert_slots=2796`, `expert_cache_mib=3189`, `kv=k8v4`, `drafting=dflash2`), `POST /v1/chat/completions` **`141.2 tok/s`** (`80.9%` hit, `48/65` drafts accepted, VRAM `5,644 MiB` flat, clean shutdown `0 MiB`).
- **Smoke B (128K Auto-MFlashKV, `-LongContext128K`):** HTTP 200 on `/health` (`max_context=131072`), `/v1/models`, `/v1/status`, `/metrics` (`expert_slots=2805`, `expert_cache_mib=3199`, `kv=q4_0_ram`, `kv_ram_offload=1`, `mflash_vram_mib=1.27`), `POST /v1/chat/completions` **`140.2 tok/s`** (`81.6%` hit, `50/72` drafts accepted, VRAM `5,644 MiB` flat, clean shutdown `0 MiB`).
- **Smoke C (64K MTP Shortlist, `-UseMtp`):** HTTP 200 on `/health`, `/v1/models`, `/v1/status`, `/metrics` (`expert_slots=2873`, `expert_cache_mib=3277`, `kv=k8v4`, `drafting=mtp`), `POST /v1/chat/completions` **`130.9 tok/s`** (`82.4%` hit, `52/79` drafts accepted, VRAM `5,624 -> 5,626 MiB`, clean shutdown `0 MiB`).

## Verified Audits & Automated Tests (`feat/qwen4-sm86-v4` @ `88ece975f`)

- **CPU & Python Tests:** `cpu-check-native` **240/240 PASS**, `cpu-check` **206/206 PASS**, `pytest terminal/strata_control/test_drafting_q4_lite.py` **14/14 PASS**, `tools/convert_spro_to_strp.py --self-test` **PASS**.
- **CUDA Parity & Core Unit Suite (Idle GPU 1):**
  - **16/16** Core/VRAM/Cache/KV/MTP/Defaults/Conversation tests PASS (`vram_guard_test`, `low_vram_rules_test`, `auto_cache_test`, `nv_defaults_test`, `mtp_head_rule_test`, `native_dense_hc_default_test`, `kv_grow_rules_test`, `kv_grow_refused_test`, `expert_cache_per_layer_test`, `expert_cache_segmented_test`, `expert_cache_slot_guard_test`, `device_free_error_test`, `conversation_snapshot_test` default + `STRATA_KV_RAM_OFFLOAD=1` 4,623 checks each, `conversation_validation_test` 972 checks, `conversation_file_test` 194 checks).
  - **8/8** WMMA / GEMM tests PASS with BOTH `STRATA_NATIVE_WMMA_GEMM=1` AND `=0` (`gemm_bf16_parity`, `gemm_dequant_side_parity`, `gemm_w16_parity`, `gr_upmix_parity`).
  - **5/5** KV / Verify / MFlashKV tests PASS (`kv_stream_parity`, `kv_steps_parity`, `kv_window_parity`, `kv_host_dma_parity`, `verify_batch_parity`).
  - **46/46** DFlash2 / MMVQ / GDN / GR / IQ / Expert tests PASS: `dflash2_q4lite_test` **3/3** (`TC=0`, `TC=1 HOST_CB=0`, `TC=1 HOST_CB=1`), `dflash2_q4_parity` **96/96**, `mmvq_multi_parity`, `mmvq_il_parity`, `gdn_parity` **2/2** (`--selftest`, `--deferred-parity`), `gr_parity --selftest` (`STRATA_HC_Q8_Q4=1`), `iq_multi_parity`, `native_grouped_parity`, and `native_expert_parity_q4ista_*` **35/35**.
- **CUDA Register Spills (`tools/check_cuda_spills.py`):**
  - `windows-sm86-only`: **0 violations (EXIT 0)** across `strata_kernels.lib` (`3,188` kernels), `strata_core.lib` (`1`), `strata_prefill.lib` (`97`), `strata_pf_own.lib` (`189`), `dflash2.cu.obj` (`0/98`), `qsa_select.cu.obj` (`0/88`), `kv_stream.cu.obj` (`21`), `gemm.cu.obj` (`0/16`).
  - `windows-dual-86-120`: **0 `sm_86` violations** AND **0 violations on BOTH `sm_86` and `sm_120`** across all 9 v4/v3 owned files (`qsa_select.cu`, `gemm.cu`, `native_mmvq.cu`, `fused_gr.cu`, `fused_gdn.cu`, `iq_kernels.cu`, `kv_stream.cu`, `kv_q4.cu`, `dflash2.cu`).
- **Portability, Delay-Load & Tiger Lake ISA Audits:**
  - `strata-rtx3060.exe`: `58 sm_86` ELFs ONLY (`0 sm_120`, `0 sm_120a`, `0 PTX`); eager imports ONLY `KERNEL32.dll`, `ADVAPI32.dll` with `cublas64_13.dll` strictly delay-loaded.
  - Capstone `.text` scan (**`1,957,562`** insns on `strata-rtx3060.exe`, **`1,964,211`** insns on `strata.exe`): **0 Zen 5-only / AVX512-BF16 / AVX512-FP16 / AMX / VEX-AVXVNNI instructions**, `1,739` native Tiger Lake EVEX AVX512-VNNI insns, `2` CPUID-guarded WAITPKG (`umonitor`, `umwait`), `6` standard F16C VEX `vcvtps2ph`.
  - `binary_deps.py C:\strata-qwen4-portable`: **PASS** + clean `C:\Windows\System32`-only `PATH` launch (`--version` / `--help`) **PASS** on both `strata-rtx3060.exe` and `strata.exe`.
