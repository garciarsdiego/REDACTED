<#
.SYNOPSIS
    Launches the Strata v4 Qwen4-35B-A3B OpenAI-compatible HTTP API server tuned for a 6 GB VRAM Laptop
    (RTX 3060 Laptop 6 GB sm_86 + Intel i7-11800H Tiger Lake AVX-512 + 64 GB DDR4 + SATA SSD).
.DESCRIPTION
    v4 Defaults ("RTX 3060 Max-Residency Edition", Tier 1 + Tier 2):
      - Model auto-detection (-Model auto|iq3_xxs|q4_k_xl, default auto): automatically selects
        GSQ-RCO-IQ3_XXS (iq3_xxs\trunk40-iq3xxs.gguf + iq3_xxs\pack-iq3xxs) when present, falling
        back cleanly to UD-Q4_K_XL (trunk40.gguf + pack).
      - Binary auto-selection: launches the slim sm_86-only strata-rtx3060.exe (~47.3 MB, 0 sm_120/PTX,
        0 sm_86 spills, delay-loaded cublas64_13.dll, 100% Tiger Lake AVX-512 safe) on compute capability
        8.6 GPUs unless -UseDualArch is passed; automatically falls back to dual-arch strata.exe on
        non-8.6 GPUs (e.g. RTX 5060 Ti).
      - Max-Residency 6 GB VRAM stack (~2,796+ IQ3_XXS slots / ~1,356+ UD-Q4_K_XL slots):
          * Native Ampere WMMA BF16/FP16 GEMM (auto on sm_86, 0 MiB cuBLAS drop, 96 MiB late_mib).
          * NVML WDDM physical VRAM guard (STRATA_VRAM_FREE=device) with 256 MiB default headroom
            (-VramHeadroomMiB, adjustable 128..4096).
          * Contiguous NativeDense/HC_Q8 arenas, shared HC scratch, lazy prefill taps (0 MiB pinned),
            FP16 idx_pooled + on-the-fly RoPE, and shrunk 30.6 MiB Verifier arena.
          * 1-dispatch fused static-slices CPU pool (+50 ms hot-spin), sm_86 fast Q6_K lm_head (B=1..8),
            T=1 fused_gr_read q8_mixed, GA106 3 MB L2 persistence, and Tiger Lake AVX-512 IQ kernels.
      - DFlash2 speculative drafter (qwen4-35b-a3b-dflash2-q4.df2p, host-mapped Q4_0 codebooks,
        STRATA_DF2_HEAD=native, --draft-tap block-input, --draft-conf 0.50, --spec 6, --lookup-max-t 12).
      - MTP fallback (-UseMtp): passes --mtp-shortlist 65536 (0 MiB dhead_, +170 MiB saved, ~2,873 slots).
      - Context & MFlashKV:
          * 64K default: elastic k8v4 (--max-context 65536 --kv-grow), or opt-in MFlashKV via -KvRamOffload.
          * 128K (-LongContext128K): auto-MFlashKV (--max-context 131072 --kv-ram-offload, ~1.27 MiB KV VRAM,
            0 ExpertCache evictions on BOTH iq3_xxs and q4_k_xl; pass -NoKvRamOffload for legacy elastic/tiered KV).
      - Calibrated IQ3_XXS expert profile bundled (expert-profile-40x256.iq3xxs.calibrated.bin),
        RAM-shadowed --prefill-head-alias, --ple-io ram, and 12 GiB RAM prefix cache.
#>
param(
    [ValidateSet("auto", "iq3_xxs", "q4_k_xl")]
    [string]$Model = "auto",
    [string]$ModelDir = "",
    [string]$PackDir = "",
    [string]$DraftModel = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8095,
    [string]$Gpu = "0",
    [int]$VramReserveMiB = 0,
    [ValidateRange(128, 4096)]
    [int]$VramHeadroomMiB = 256,
    [int]$MaxContext = 65536,
    [string]$Kv = "",
    [switch]$LongContext128K,
    [switch]$KvRamOffload,
    [switch]$NoKvRamOffload,
    [switch]$UseDualArch,
    [switch]$UseMtp,
    [switch]$NoDraft,
    [switch]$NoMtp,
    [switch]$NoHeadAlias,
    [switch]$NoKvGrow
)

$ErrorActionPreference = "Stop"
if ($KvRamOffload -and $NoKvRamOffload) {
    throw "Cannot specify both -KvRamOffload and -NoKvRamOffload."
}

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ServerPy = Join-Path $Root "server\serve\server.py"
if (-not (Test-Path $ServerPy)) { throw "Missing server.py at $ServerPy" }

# Detect compute capability of target GPU (first index in $Gpu)
$primaryGpuIdx = ($Gpu -split ",")[0].Trim()
$detectedCC = "unknown"
$detectedGpuName = "unknown"
try {
    $smiLines = & nvidia-smi --query-gpu=index,compute_cap,name --format=csv,noheader 2>$null
    foreach ($line in $smiLines) {
        $parts = $line -split ","
        if ($parts.Count -ge 3 -and $parts[0].Trim() -eq $primaryGpuIdx) {
            $detectedCC = $parts[1].Trim()
            $detectedGpuName = $parts[2].Trim()
            break
        }
    }
} catch {
    $detectedCC = "unknown"
}

# Binary auto-selection: strata-rtx3060.exe on sm_86 unless -UseDualArch; fallback to strata.exe otherwise
$Exe3060 = Join-Path $Root "strata-rtx3060.exe"
$ExeDual = Join-Path $Root "strata.exe"
$Exe = ""
$binReason = ""
if (-not $UseDualArch -and $detectedCC -eq "8.6" -and (Test-Path $Exe3060)) {
    $Exe = $Exe3060
    $binReason = "sm_86-only (RTX 3060 auto-selected, CC $detectedCC, delay-load cuBLAS)"
} elseif (Test-Path $ExeDual) {
    $Exe = $ExeDual
    if ($UseDualArch) {
        $binReason = "dual-arch (-UseDualArch requested, CC $detectedCC)"
    } else {
        $binReason = "dual-arch (auto-fallback for GPU CC $detectedCC)"
    }
} elseif (Test-Path $Exe3060) {
    $Exe = $Exe3060
    $binReason = "sm_86-only (only binary present, CC $detectedCC)"
} else {
    throw "Missing both strata-rtx3060.exe and strata.exe in $Root"
}

# Drive-letter-independent ModelDir auto-detection
if (-not $ModelDir) {
    $DriveRoot = Split-Path -Qualifier $Root
    $modelCandidates = [System.Collections.Generic.List[string]]::new()
    $modelCandidates.Add((Join-Path $DriveRoot "qwen4-35b-a3b"))
    $modelCandidates.Add((Join-Path $Root "qwen4-35b-a3b"))
    $modelCandidates.Add((Join-Path $env:USERPROFILE "Documents\Strata\Models\qwen4-35b-a3b"))
    foreach ($drv in (Get-PSDrive -PSProvider FileSystem | Sort-Object Name)) {
        $cand = Join-Path $drv.Root "qwen4-35b-a3b"
        if (-not $modelCandidates.Contains($cand)) { $modelCandidates.Add($cand) }
    }
    foreach ($c in $modelCandidates) {
        if ((Test-Path (Join-Path $c "iq3_xxs\trunk40-iq3xxs.gguf")) -or (Test-Path (Join-Path $c "trunk40.gguf"))) {
            $ModelDir = $c
            break
        }
    }
}
if (-not $ModelDir -or -not (Test-Path $ModelDir)) {
    throw "Model directory not found. Pass -ModelDir <path>."
}

# Model quant selection (auto -> iq3_xxs if present, else q4_k_xl)
$IqDir = Join-Path $ModelDir "iq3_xxs"
$IqTrunk = Join-Path $IqDir "trunk40-iq3xxs.gguf"
$IqPack = Join-Path $IqDir "pack-iq3xxs"
$HasIq3 = (Test-Path $IqTrunk) -and (Test-Path (Join-Path $IqPack "dense.bin"))

$Q4Trunk = Join-Path $ModelDir "trunk40.gguf"
$HasQ4 = Test-Path $Q4Trunk

$SelectedModel = ""
if ($Model -eq "iq3_xxs") {
    if (-not $HasIq3) { throw "Requested -Model iq3_xxs but missing $IqTrunk or $IqPack\dense.bin" }
    $SelectedModel = "iq3_xxs"
} elseif ($Model -eq "q4_k_xl") {
    if (-not $HasQ4) { throw "Requested -Model q4_k_xl but missing $Q4Trunk" }
    $SelectedModel = "q4_k_xl"
} else {
    if ($HasIq3) {
        $SelectedModel = "iq3_xxs"
    } elseif ($HasQ4) {
        $SelectedModel = "q4_k_xl"
    } else {
        throw "Neither iq3_xxs\trunk40-iq3xxs.gguf nor trunk40.gguf found under $ModelDir."
    }
}

$Trunk = ""
$MtpDir = ""
$ModelName = ""
$BaseProfile = Join-Path $ModelDir "expert-profile-40x256.bin"
$ProfileLoad = ""
$ProfileSave = ""

if ($SelectedModel -eq "iq3_xxs") {
    $Trunk = $IqTrunk
    if (-not $PackDir) { $PackDir = $IqPack }
    $MtpDir = Join-Path $IqDir "mtp-rt-iq3xxs"
    if (-not (Test-Path $MtpDir)) { $MtpDir = Join-Path $ModelDir "mtp-rt" }
    $ModelName = "qwen4-35b-a3b-gsq-rco-iq3_xxs"

    # v4 profile lookup order: iq3_xxs\expert-profile -> learned -> bundled calibrated -> ModelDir base
    $IqProfile = Join-Path $IqDir "expert-profile-40x256.bin"
    $FallbackLearned = Join-Path $Root "expert-profile-40x256.iq3xxs.learned.bin"
    $BundledCalibrated = Join-Path $Root "expert-profile-40x256.iq3xxs.calibrated.bin"
    if (Test-Path $IqProfile) {
        $ProfileLoad = $IqProfile
    } elseif (Test-Path $FallbackLearned) {
        $ProfileLoad = $FallbackLearned
    } elseif (Test-Path $BundledCalibrated) {
        $ProfileLoad = $BundledCalibrated
    } elseif (Test-Path $BaseProfile) {
        $ProfileLoad = $BaseProfile
    }
    # Check if iq3_xxs\ is writable for --expert-profile-save
    $iqWritable = $false
    try {
        $probe = Join-Path $IqDir ".strata-write-probe.tmp"
        [System.IO.File]::WriteAllText($probe, "")
        Remove-Item -Force $probe -ErrorAction SilentlyContinue
        $iqWritable = $true
    } catch {
        $iqWritable = $false
    }
    $ProfileSave = if ($iqWritable) { $IqProfile } else { $FallbackLearned }
} else {
    $Trunk = $Q4Trunk
    if (-not $PackDir) {
        $DriveRoot = Split-Path -Qualifier $Root
        $packCandidates = [System.Collections.Generic.List[string]]::new()
        $packCandidates.Add((Join-Path $ModelDir "pack"))
        $packCandidates.Add((Join-Path (Split-Path -Parent $ModelDir) "packs\qwen4-35b-a3b-ud-q4_k_xl"))
        $packCandidates.Add((Join-Path $DriveRoot "packs\qwen4-35b-a3b-ud-q4_k_xl"))
        $packCandidates.Add((Join-Path $env:USERPROFILE "Documents\Strata\packs\qwen4-35b-a3b-ud-q4_k_xl"))
        $packCandidates.Add((Join-Path $Root "pack"))
        foreach ($drv in (Get-PSDrive -PSProvider FileSystem | Sort-Object Name)) {
            $cand = Join-Path $drv.Root "packs\qwen4-35b-a3b-ud-q4_k_xl"
            if (-not $packCandidates.Contains($cand)) { $packCandidates.Add($cand) }
        }
        foreach ($c in $packCandidates) {
            if (Test-Path (Join-Path $c "dense.bin")) { $PackDir = $c; break }
        }
    }
    $MtpDir = Join-Path $ModelDir "mtp-rt"
    $ModelName = "qwen4-35b-a3b-ud-q4_k_xl"
    $LearnedProfile = Join-Path $Root "expert-profile-40x256.learned.bin"
    $ProfileLoad = if (Test-Path $LearnedProfile) { $LearnedProfile } elseif (Test-Path $BaseProfile) { $BaseProfile } else { "" }
    $ProfileSave = $LearnedProfile
}

if (-not $PackDir -or -not (Test-Path (Join-Path $PackDir "dense.bin"))) {
    throw "Prepared pack directory (containing dense.bin and tokenizer\) not found. Pass -PackDir <path>."
}

$PleShard = Join-Path $ModelDir "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
$TokDir = Join-Path $PackDir "tokenizer"
if (-not (Test-Path $PleShard)) { throw "Missing Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf in $ModelDir" }
if (-not (Test-Path (Join-Path $TokDir "vocab.json"))) { throw "Missing tokenizer\vocab.json in $PackDir" }

# Auto-detect DFlash2 pack in ModelDir or portable $Root
if (-not $DraftModel) {
    foreach ($c in @(
        (Join-Path $ModelDir "qwen4-35b-a3b-dflash2-q4.df2p"),
        (Join-Path $Root "qwen4-35b-a3b-dflash2-q4.df2p")
    )) {
        if (Test-Path $c) { $DraftModel = $c; break }
    }
}

$drafterMode = "off"
if (-not $NoDraft) {
    if (-not $UseMtp -and $DraftModel -and (Test-Path $DraftModel)) {
        $drafterMode = "dflash2"
    } elseif (-not $NoMtp -and (Test-Path $MtpDir)) {
        $drafterMode = "mtp"
    }
}

$effectiveMaxContext = if ($LongContext128K) { 131072 } elseif ($MaxContext -gt 0) { $MaxContext } else { 65536 }

$engineArgs = @(
    "--pack", $PackDir,
    "--native", $Trunk,
    "--native-dense-gguf", $Trunk,
    "--ple-gguf", $PleShard,
    "--expert-cache", "auto",
    "--gpu", $Gpu,
    "--vram-profile", "6g",
    "--vram-headroom-mb", "$VramHeadroomMiB",
    "--ple-io", "ram",
    "--prefill", "4096",
    "--prompt-cache", "16",
    "--conversation-cache-mib", "12288",
    "--prompt-cache-every", "4096",
    "--prompt-cache-tail"
)

if ($ProfileLoad -and (Test-Path $ProfileLoad)) {
    $engineArgs += @("--expert-profile", $ProfileLoad)
}
if ($ProfileSave) {
    $engineArgs += @("--expert-profile-save", $ProfileSave)
}

$cfgEnv = @{}
if ($env:STRATA_NATIVE_WMMA_GEMM) {
    $cfgEnv["STRATA_NATIVE_WMMA_GEMM"] = $env:STRATA_NATIVE_WMMA_GEMM
}

if ($drafterMode -eq "dflash2") {
    $engineArgs += @(
        "--draft", "dflash2",
        "--draft-model", $DraftModel,
        "--draft-tap", "block-input",
        "--draft-conf", "0.50",
        "--spec", "6",
        "--lookup-max-t", "12"
    )
    $cfgEnv["STRATA_DF2_HEAD"] = "native"
} elseif ($drafterMode -eq "mtp") {
    $engineArgs += @(
        "--mtp", $MtpDir,
        "--mtp-shortlist", "65536",
        "--spec", "3",
        "--spec-min-p", "0.5",
        "--lookup-max-t", "12"
    )
} else {
    $engineArgs += @("--spec", "2", "--suffix-draft", "0")
}

if (-not $NoHeadAlias -and $drafterMode -ne "off") {
    $engineArgs += @("--prefill-head-alias")
}
if ($VramReserveMiB -gt 0) {
    $engineArgs += @("--vram-reserve-mib", "$VramReserveMiB")
}

# Context & MFlashKV mode handling
$ctxDesc = ""
$engineArgs += @("--max-context", "$effectiveMaxContext")
$useMFlash = $KvRamOffload -or (($LongContext128K -or $effectiveMaxContext -ge 131072) -and -not $NoKvRamOffload)

if ($useMFlash) {
    $engineArgs += @("--kv-ram-offload")
    if ($Kv) { $engineArgs += @("--kv", $Kv) }
    $kvLabel = if ($Kv) { "${Kv}_ram" } else { "q4_0_ram" }
    $estMiB = if ($effectiveMaxContext -ge 131072) { "1.27" } else { "1.21" }
    $srcTag = if ($KvRamOffload) { "opt-in MFlashKV" } else { "auto-MFlashKV" }
    $ctxDesc = "$effectiveMaxContext ($srcTag $kvLabel, ~$estMiB MiB KV VRAM, 0 ExpertCache evictions)"
} elseif ($LongContext128K -and $NoKvRamOffload) {
    $engineArgs += @("--no-kv-ram-offload")
    if ($SelectedModel -eq "iq3_xxs") {
        if (-not $NoKvGrow) { $engineArgs += @("--kv-grow") } else { $engineArgs += @("--no-kv-grow") }
        if ($Kv) { $engineArgs += @("--kv", $Kv) }
        $ctxDesc = "131072 (128K elastic k8v4, -NoKvRamOffload)"
    } else {
        $kvType = if ($Kv) { $Kv } else { "q4_0" }
        $engineArgs += @("--kv", $kvType, "--kv-resident", "20480")
        $ctxDesc = "131072 (legacy RAM-tiered $kvType KV, 20480 resident cells, -NoKvRamOffload)"
    }
} else {
    if ($NoKvRamOffload) { $engineArgs += @("--no-kv-ram-offload") }
    if ($NoKvGrow) {
        $engineArgs += @("--no-kv-grow")
        $ctxDesc = "$effectiveMaxContext (static KV)"
    } else {
        $engineArgs += @("--kv-grow")
        $ctxDesc = "$effectiveMaxContext (elastic 4K->$effectiveMaxContext k8v4)"
    }
    if ($Kv) { $engineArgs += @("--kv", $Kv) }
}

$wmmaDesc = if ($env:STRATA_NATIVE_WMMA_GEMM -eq "1") {
    "ON (env STRATA_NATIVE_WMMA_GEMM=1, 0 MiB cuBLAS, 96 MiB late_mib)"
} elseif ($env:STRATA_NATIVE_WMMA_GEMM -eq "0") {
    "OFF (env STRATA_NATIVE_WMMA_GEMM=0, legacy cuBLAS)"
} elseif ($detectedCC -eq "8.6") {
    "AUTO-ON (sm_86 native Ampere WMMA, 0 MiB cuBLAS, 96 MiB late_mib)"
} else {
    "AUTO (CC $detectedCC; set STRATA_NATIVE_WMMA_GEMM=1 to force native WMMA)"
}

$cfgPath = Join-Path $env:TEMP "strata-qwen4-laptop-6gb-$Port.json"
$cfg = @{
    exe          = $Exe
    arch         = "qwen4exp_q4_lite"
    model_name   = $ModelName
    tokenizer    = $TokDir
    host         = $HostAddr
    port         = $Port
    open_browser = $false
    drafting     = $drafterMode
    args         = $engineArgs
    env          = $cfgEnv
}
$cfg | ConvertTo-Json -Depth 5 | Set-Content -Path $cfgPath -Encoding UTF8

Write-Host "=== Strata v4 Qwen4-35B-A3B (RTX 3060 6 GB Max-Residency Profile) ===" -ForegroundColor Cyan
Write-Host "Binary   : $Exe [$binReason]"
Write-Host "Model    : $SelectedModel ($ModelName) [requested=$Model]"
Write-Host "ModelDir : $ModelDir"
Write-Host "PackDir  : $PackDir"
Write-Host "Profile  : $(if ($ProfileLoad) { $ProfileLoad } else { '(none)' })"
Write-Host "Drafter  : $drafterMode $(if ($drafterMode -eq 'dflash2') { "($DraftModel, HEAD=native, host codebooks, lookup=12)" } elseif ($drafterMode -eq 'mtp') { "($MtpDir, MTP shortlist 65536 = 0 MiB dhead_, lookup=12)" } else { '(disabled)' })"
Write-Host "Context  : $ctxDesc"
Write-Host "WMMA GEMM: $wmmaDesc"
Write-Host "Headroom : NVML $VramHeadroomMiB MiB physical WDDM guard (STRATA_VRAM_FREE=device)"
Write-Host "HeadAlias: $(if (-not $NoHeadAlias -and $drafterMode -ne 'off') { 'ON (RAM-shadowed fixed-VA VMM)' } else { 'OFF' })"
Write-Host "GPU      : $Gpu ($detectedGpuName, CC $detectedCC) $(if ($VramReserveMiB -gt 0) { "(reserve $VramReserveMiB MiB)" } else { '' })"
Write-Host "Endpoint : http://${HostAddr}:${Port}/v1/chat/completions"
Write-Host ""
Write-Host "Test with PowerShell:" -ForegroundColor Yellow
Write-Host @"
`$body = @{ model='$ModelName'; temperature=0; max_tokens=128; reasoning_effort='none'; messages=@(@{ role='user'; content='Explain HTTP/2 multiplexing in 3 bullet points.' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://${HostAddr}:${Port}/v1/chat/completions' -Method Post -ContentType 'application/json' -Body `$body | ConvertTo-Json -Depth 6
"@
Write-Host ""

$env:PYTHONPATH = Join-Path $Root "server"
& python $ServerPy --engine strata --config $cfgPath --host $HostAddr --port $Port --no-api-key
