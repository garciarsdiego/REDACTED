<#
.SYNOPSIS
    Launches the Strata v5.1 Qwen4-35B-A3B OpenAI/Anthropic-compatible HTTP API server tuned for 6 GB VRAM Laptops
    (RTX 3060 Laptop 6 GB sm_86 + GTX 1060 Laptop 6 GB sm_61 Pascal + fallback sm_120/dual-arch).
.DESCRIPTION
    v5.1 Defaults (100% backward-compatible with v4 parameters):
      - Multi-GPU-Arch Binary Auto-Selection:
          * CC 8.6 (RTX 3060): strata-rtx3060.exe (sm_86-only, delay-loaded cublas64_13.dll) unless -UseDualArch.
          * CC 6.1 (GTX 1060 Pascal): requires sm_61-only strata-gtx1060.exe (dual-arch strata.exe omits sm_61).
          * CC 12.x (Blackwell): strata-sm120.exe when present and not -UseDualArch, else strata.exe.
          * Fallback: dual-arch strata.exe.
      - RAM-Aware Auto-Tuning (via Win32_ComputerSystem TotalPhysicalMemory):
          * -PleIo auto (default): <= 40 GiB RAM (e.g. 32 GB Predator Helios 300 + NVMe) -> --ple-io direct
            (saves 10.73 GiB RAM) + --conversation-cache-mib 2048; > 40 GiB RAM (e.g. 64 GB) -> --ple-io ram
            + --conversation-cache-mib 12288. Override explicitly with -PleIo ram|direct and -ConvCacheMiB.
      - Model auto-detection (-Model auto|iq3_xxs|q4_k_xl|custom, default auto) + -PleGguf + -ModelName +
        ple-source.txt auto-detection: selects GSQ-RCO-IQ3_XXS when iq3_xxs\trunk40-iq3xxs.gguf +
        iq3_xxs\pack-iq3xxs are present, falling back to UD-Q4_K_XL or custom.
      - Adaptive-Looped Qwen4 v3 sidecar: pass -LoopSidecar <path> (auto-defaults -LoopMode to adaptive if
        omitted) and optional -LoopMode off|adaptive|max_depth, -LoopTau1, -LoopTau2, -LoopKvMode
        per_pass|commit_p1 (defaults to commit_p1 when sidecar is active).
      - Persistent per-turn JSONL session logging: pass -LogSession (writes logs\session-YYYYMMDD-HHMMSS.jsonl)
        or -SessionLog <path.jsonl>.
      - DFlash2 speculative drafter (qwen4-35b-a3b-dflash2-q4.df2p, STRATA_DF2_HEAD=native, --draft-tap
        block-input, --draft-conf 0.50, --spec 6, --lookup-max-t 12), or MTP fallback (-UseMtp).
      - Context & MFlashKV:
          * RTX 3060 (sm_86): 64K default elastic k8v4 (--max-context 65536 --kv-grow), or 128K auto-MFlashKV.
          * GTX 1060 (sm_61 Pascal): auto-enables MFlashKV (--kv-ram-offload) when -MaxContext > 8192 or
            -LongContext128K (unless -NoKvRamOffload), since Pascal WDDM lacks CUDA VMM (--kv-grow).
#>
param(
    [ValidateSet("auto", "iq3_xxs", "q4_k_xl", "custom")]
    [string]$Model = "auto",
    [string]$ModelDir = "",
    [string]$PackDir = "",
    [string]$PleGguf = "",
    [string]$ModelName = "",
    [string]$DraftModel = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8095,
    [string]$Gpu = "0",
    [int]$VramReserveMiB = 0,
    [ValidateRange(128, 4096)]
    [int]$VramHeadroomMiB = 256,
    [int]$MaxContext = 65536,
    [string]$Kv = "",
    [ValidateSet("auto", "ram", "direct")]
    [string]$PleIo = "auto",
    [int]$ConvCacheMiB = 0,
    [switch]$LongContext128K,
    [switch]$KvRamOffload,
    [switch]$NoKvRamOffload,
    [switch]$UseDualArch,
    [switch]$UseMtp,
    [switch]$NoDraft,
    [switch]$NoMtp,
    [switch]$NoHeadAlias,
    [switch]$NoKvGrow,
    [string]$LoopSidecar = "",
    [ValidateSet("off", "adaptive", "max_depth")]
    [string]$LoopMode = "off",
    [double]$LoopTau1 = 0,
    [double]$LoopTau2 = 0,
    [ValidateSet("", "per_pass", "commit_p1")]
    [string]$LoopKvMode = "",
    [switch]$LogSession,
    [string]$SessionLog = ""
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
$isPascal = ($detectedCC -eq "6.1")

# Multi-GPU-Arch Binary Auto-Selection
$Exe3060 = Join-Path $Root "strata-rtx3060.exe"
$Exe1060 = Join-Path $Root "strata-gtx1060.exe"
$ExeSm120 = Join-Path $Root "strata-sm120.exe"
$ExeDual = Join-Path $Root "strata.exe"
$Exe = ""
$binReason = ""

if ($isPascal) {
    if (-not (Test-Path $Exe1060)) {
        throw "Detected Pascal GPU ($detectedGpuName, CC 6.1), which requires sm_61-only binary strata-gtx1060.exe in $Root (dual-arch strata.exe does not contain sm_61). Build or copy strata-gtx1060.exe to $Root."
    }
    if ($UseDualArch) {
        Write-Warning "Ignoring -UseDualArch on CC 6.1 ($detectedGpuName): dual-arch strata.exe does not contain sm_61; using strata-gtx1060.exe."
    }
    $Exe = $Exe1060
    $binReason = "sm_61-only (GTX 1060 Pascal auto-selected, CC $detectedCC)"
} elseif (-not $UseDualArch -and $detectedCC -eq "8.6" -and (Test-Path $Exe3060)) {
    $Exe = $Exe3060
    $binReason = "sm_86-only (RTX 3060 auto-selected, CC $detectedCC, delay-load cuBLAS)"
} elseif (-not $UseDualArch -and ($detectedCC -match '^12\.') -and (Test-Path $ExeSm120)) {
    $Exe = $ExeSm120
    $binReason = "sm_120-only (Blackwell auto-selected, CC $detectedCC)"
} elseif (Test-Path $ExeDual) {
    $Exe = $ExeDual
    if ($UseDualArch) {
        $binReason = "dual-arch (-UseDualArch requested, CC $detectedCC)"
    } else {
        $binReason = "dual-arch (auto-fallback for GPU CC $detectedCC)"
    }
} elseif (($detectedCC -eq "8.6" -or $detectedCC -eq "unknown") -and (Test-Path $Exe3060)) {
    $Exe = $Exe3060
    $binReason = "sm_86-only (fallback; strata.exe missing, CC $detectedCC)"
} elseif (($detectedCC -match '^12\.') -and (Test-Path $ExeSm120)) {
    $Exe = $ExeSm120
    $binReason = "sm_120-only (fallback; strata.exe missing, CC $detectedCC)"
} else {
    throw "Missing compatible strata binary in $Root for GPU CC $detectedCC (expected strata.exe, strata-rtx3060.exe, strata-gtx1060.exe, or strata-sm120.exe)."
}

# RAM-Aware Auto-Tuning via Win32_ComputerSystem TotalPhysicalMemory
$totalRamBytes = [uint64]0
$totalRamGiB = 0.0
try {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
    if ($cs -and $cs.TotalPhysicalMemory) {
        $totalRamBytes = [uint64]$cs.TotalPhysicalMemory
        $totalRamGiB = [math]::Round($totalRamBytes / 1GB, 1)
    }
} catch {
    try {
        $cs = Get-WmiObject -Class Win32_ComputerSystem -ErrorAction SilentlyContinue
        if ($cs -and $cs.TotalPhysicalMemory) {
            $totalRamBytes = [uint64]$cs.TotalPhysicalMemory
            $totalRamGiB = [math]::Round($totalRamBytes / 1GB, 1)
        }
    } catch { }
}
$isLowRam = ($totalRamBytes -gt 0) -and ($totalRamBytes -le ([uint64]40 * 1GB))

$effectivePleIo = if ($PleIo -eq "auto") {
    if ($isLowRam) { "direct" } else { "ram" }
} else {
    $PleIo
}
$effectiveConvCacheMiB = if ($ConvCacheMiB -gt 0) {
    $ConvCacheMiB
} elseif ($isLowRam) {
    2048
} else {
    12288
}
$ramLabel = if ($totalRamGiB -gt 0) { "$totalRamGiB GiB" } else { "unknown" }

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

# Model quant selection (auto -> iq3_xxs if present, else q4_k_xl/custom)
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
} elseif ($Model -eq "q4_k_xl" -or $Model -eq "custom") {
    if (-not $HasQ4) { throw "Requested -Model $Model but missing $Q4Trunk" }
    $SelectedModel = $Model
} else {
    if ($HasIq3) {
        $SelectedModel = "iq3_xxs"
    } elseif ($HasQ4) {
        $dirLeaf = Split-Path -Leaf $ModelDir
        $SelectedModel = if ($dirLeaf -and $dirLeaf -ne "qwen4-35b-a3b") { "custom" } else { "q4_k_xl" }
    } else {
        throw "Neither iq3_xxs\trunk40-iq3xxs.gguf nor trunk40.gguf found under $ModelDir."
    }
}

$Trunk = ""
$MtpDir = ""
$ResolvedModelName = $ModelName
$BaseProfile = Join-Path $ModelDir "expert-profile-40x256.bin"
$ProfileLoad = ""
$ProfileSave = ""

if ($SelectedModel -eq "iq3_xxs") {
    $Trunk = $IqTrunk
    if (-not $PackDir) { $PackDir = $IqPack }
    $MtpDir = Join-Path $IqDir "mtp-rt-iq3xxs"
    if (-not (Test-Path $MtpDir)) { $MtpDir = Join-Path $ModelDir "mtp-rt" }
    if (-not $ResolvedModelName) { $ResolvedModelName = "qwen4-35b-a3b-gsq-rco-iq3_xxs" }

    # v4/v5 profile lookup order: iq3_xxs\expert-profile -> learned -> bundled calibrated -> ModelDir base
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
} elseif ($SelectedModel -eq "custom") {
    $Trunk = $Q4Trunk
    if (-not $PackDir) {
        $candPack = Join-Path $ModelDir "pack"
        if (Test-Path (Join-Path $candPack "dense.bin")) { $PackDir = $candPack }
    }
    $MtpDir = Join-Path $ModelDir "mtp-rt"
    $dirSlug = ((Split-Path -Leaf $ModelDir) -replace '[^a-zA-Z0-9._-]', '-').ToLowerInvariant()
    if (-not $ResolvedModelName) { $ResolvedModelName = if ($dirSlug) { $dirSlug } else { "qwen4-custom" } }
    $LearnedProfile = Join-Path $ModelDir "expert-profile-40x256.learned.bin"
    $parentModelsProf = Split-Path -Parent $ModelDir
    $SiblingProfile = Join-Path $parentModelsProf "qwen4-35b-a3b\expert-profile-40x256.bin"
    $BundledCalibrated = Join-Path $Root "expert-profile-40x256.iq3xxs.calibrated.bin"
    if (Test-Path $LearnedProfile) { $ProfileLoad = $LearnedProfile }
    elseif (Test-Path $BaseProfile) { $ProfileLoad = $BaseProfile }
    elseif (Test-Path $SiblingProfile) { $ProfileLoad = $SiblingProfile }
    elseif (Test-Path $BundledCalibrated) { $ProfileLoad = $BundledCalibrated }
    else { $ProfileLoad = "" }
    $ProfileSave = $LearnedProfile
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
    if (-not $ResolvedModelName) { $ResolvedModelName = "qwen4-35b-a3b-ud-q4_k_xl" }
    $LearnedProfile = Join-Path $Root "expert-profile-40x256.learned.bin"
    $ProfileLoad = if (Test-Path $LearnedProfile) { $LearnedProfile } elseif (Test-Path $BaseProfile) { $BaseProfile } else { "" }
    $ProfileSave = $LearnedProfile
}
$ModelName = $ResolvedModelName

if (-not $PackDir -or -not (Test-Path (Join-Path $PackDir "dense.bin"))) {
    throw "Prepared pack directory (containing dense.bin and tokenizer\) not found. Pass -PackDir <path>."
}

$PleShard = $PleGguf
if (-not $PleShard) {
    $plePtr = Join-Path $ModelDir "ple-source.txt"
    if (Test-Path $plePtr) {
        $candPle = (Get-Content $plePtr -Raw -Encoding UTF8).Trim()
        if ($candPle -and (Test-Path $candPle)) { $PleShard = $candPle }
    }
}
if (-not $PleShard) {
    foreach ($c in @(
        (Join-Path $ModelDir "ple.gguf"),
        (Join-Path $ModelDir "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
    )) {
        if (Test-Path $c) { $PleShard = $c; break }
    }
}
$TokDir = Join-Path $PackDir "tokenizer"
if (-not $PleShard -or -not (Test-Path $PleShard)) {
    throw "PLE GGUF shard not found under $ModelDir (expected ple-source.txt, ple.gguf, or Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf). Pass -PleGguf <path>."
}
if (-not (Test-Path (Join-Path $TokDir "vocab.json"))) { throw "Missing tokenizer\vocab.json in $PackDir" }

# Auto-detect DFlash2 pack in ModelDir, sibling base model dir, Documents, or portable $Root
if (-not $DraftModel) {
    $parentModels = Split-Path -Parent $ModelDir
    foreach ($c in @(
        (Join-Path $ModelDir "qwen4-35b-a3b-dflash2-q4.df2p"),
        (Join-Path $parentModels "qwen4-35b-a3b\qwen4-35b-a3b-dflash2-q4.df2p"),
        (Join-Path $env:USERPROFILE "Documents\Strata\Models\qwen4-35b-a3b\qwen4-35b-a3b-dflash2-q4.df2p"),
        (Join-Path $Root "qwen4-35b-a3b-dflash2-q4.df2p")
    )) {
        if ($c -and (Test-Path $c)) { $DraftModel = $c; break }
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

# Adaptive-Looped Qwen4 sidecar resolution
if ($LoopSidecar) {
    if (-not (Test-Path $LoopSidecar)) {
        throw "Loop sidecar not found at $LoopSidecar"
    }
    if (-not $PSBoundParameters.ContainsKey("LoopMode")) {
        $LoopMode = "adaptive"
    }
} elseif ($LoopMode -ne "off") {
    $parentModelsLoop = Split-Path -Parent $ModelDir
    foreach ($c in @(
        (Join-Path $ModelDir "loop-adaptive\loop_sidecar.safetensors"),
        (Join-Path $parentModelsLoop "qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors"),
        (Join-Path $env:USERPROFILE "Documents\Strata\Models\qwen4-35b-a3b\loop-adaptive\loop_sidecar.safetensors"),
        (Join-Path $Root "loop_sidecar.safetensors")
    )) {
        if ($c -and (Test-Path $c)) { $LoopSidecar = $c; break }
    }
    if (-not $LoopSidecar) {
        throw "Requested -LoopMode $LoopMode but -LoopSidecar was not provided and loop_sidecar.safetensors was not found."
    }
}

$effectiveLoopKvMode = ""
$loopActive = ($LoopSidecar -ne "") -and ($LoopMode -ne "off")
if ($loopActive) {
    $effectiveLoopKvMode = if ($LoopKvMode) { $LoopKvMode } else { "commit_p1" }
}

# Session log resolution
$resolvedSessionLog = ""
if ($SessionLog) {
    $resolvedSessionLog = $SessionLog
} elseif ($LogSession) {
    $stamp = (Get-Date).ToString("yyyyMMdd-HHmmss")
    $resolvedSessionLog = Join-Path $Root "logs\session-$stamp.jsonl"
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
    "--ple-io", $effectivePleIo,
    "--prefill", "4096",
    "--prompt-cache", "16",
    "--conversation-cache-mib", "$effectiveConvCacheMiB",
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
foreach ($envName in @(
    "STRATA_NATIVE_WMMA_GEMM",
    "STRATA_SM86_PERF",
    "STRATA_PIN_BY_NEED",
    "STRATA_QSA_ROWS",
    "STRATA_DENSE_F32"
)) {
    $envVal = [Environment]::GetEnvironmentVariable($envName)
    if ($null -ne $envVal -and $envVal -ne "") {
        $cfgEnv[$envName] = $envVal
    }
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
# On Pascal 6.1 (GTX 1060), WDDM lacks CUDA VMM (--kv-grow), so >8K context auto-enables MFlashKV unless -NoKvRamOffload.
$ctxDesc = ""
$engineArgs += @("--max-context", "$effectiveMaxContext")
$pascalAutoMFlash = $isPascal -and ($effectiveMaxContext -gt 8192) -and (-not $NoKvRamOffload) -and (-not $KvRamOffload)
$useMFlash = $KvRamOffload -or ((($LongContext128K -or $effectiveMaxContext -ge 131072) -or ($isPascal -and $effectiveMaxContext -gt 8192)) -and -not $NoKvRamOffload)
$effectiveNoKvGrow = $NoKvGrow -or $isPascal

if ($useMFlash) {
    $engineArgs += @("--kv-ram-offload")
    if ($Kv) { $engineArgs += @("--kv", $Kv) }
    $kvLabel = if ($Kv) { "${Kv}_ram" } else { "q4_0_ram" }
    $estMiB = if ($effectiveMaxContext -ge 131072) { "1.27" } else { "1.21" }
    $srcTag = if ($KvRamOffload) { "opt-in MFlashKV" } elseif ($pascalAutoMFlash) { "Pascal auto-MFlashKV" } else { "auto-MFlashKV" }
    $ctxDesc = "$effectiveMaxContext ($srcTag $kvLabel, ~$estMiB MiB KV VRAM, 0 ExpertCache evictions)"
} elseif ($LongContext128K -and $NoKvRamOffload) {
    $engineArgs += @("--no-kv-ram-offload")
    if ($SelectedModel -eq "iq3_xxs") {
        if (-not $effectiveNoKvGrow) { $engineArgs += @("--kv-grow") } else { $engineArgs += @("--no-kv-grow") }
        if ($Kv) { $engineArgs += @("--kv", $Kv) }
        $ctxDesc = if ($effectiveNoKvGrow) {
            "131072 (128K static k8v4, -NoKvRamOffload)"
        } else {
            "131072 (128K elastic k8v4, -NoKvRamOffload)"
        }
    } else {
        $kvType = if ($Kv) { $Kv } else { "q4_0" }
        $engineArgs += @("--kv", $kvType, "--kv-resident", "20480")
        $ctxDesc = "131072 (legacy RAM-tiered $kvType KV, 20480 resident cells, -NoKvRamOffload)"
    }
} else {
    if ($NoKvRamOffload) { $engineArgs += @("--no-kv-ram-offload") }
    if ($effectiveNoKvGrow) {
        $engineArgs += @("--no-kv-grow")
        $ctxDesc = if ($isPascal -and -not $NoKvGrow) {
            "$effectiveMaxContext (static KV, Pascal sm_61 no-VMM)"
        } else {
            "$effectiveMaxContext (static KV)"
        }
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
} elseif ($isPascal) {
    "OFF (CC 6.1 Pascal has no tensor cores; scalar/DP4A + cuBLAS)"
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

$loopDesc = if ($loopActive) {
    $tauParts = @()
    if ($LoopTau1 -gt 0) { $tauParts += ("tau1=" + [string]::Format([System.Globalization.CultureInfo]::InvariantCulture, "{0}", $LoopTau1)) }
    if ($LoopTau2 -gt 0) { $tauParts += ("tau2=" + [string]::Format([System.Globalization.CultureInfo]::InvariantCulture, "{0}", $LoopTau2)) }
    $tauSuffix = if ($tauParts.Count -gt 0) { ", " + ($tauParts -join ", ") } else { "" }
    "$LoopMode (passes=3, kv=$effectiveLoopKvMode$tauSuffix, sidecar=$LoopSidecar)"
} else {
    "off"
}

Write-Host "=== Strata v5.1 Qwen4-35B-A3B (6 GB Laptop Profile: RTX 3060 / GTX 1060) ===" -ForegroundColor Cyan
Write-Host "Binary   : $Exe [$binReason]"
Write-Host "Model    : $SelectedModel ($ModelName) [requested=$Model]"
Write-Host "ModelDir : $ModelDir"
Write-Host "PackDir  : $PackDir"
Write-Host "PLE GGUF : $PleShard"
Write-Host "RAM/PLE  : $ramLabel physical RAM -> --ple-io $effectivePleIo (requested=$PleIo), ConvCache=$effectiveConvCacheMiB MiB"
Write-Host "Profile  : $(if ($ProfileLoad) { $ProfileLoad } else { '(none)' })"
Write-Host "Drafter  : $drafterMode $(if ($drafterMode -eq 'dflash2') { "($DraftModel, HEAD=native, host codebooks, lookup=12)" } elseif ($drafterMode -eq 'mtp') { "($MtpDir, MTP shortlist 65536 = 0 MiB dhead_, lookup=12)" } else { '(disabled)' })"
Write-Host "Loop     : $loopDesc"
Write-Host "Context  : $ctxDesc"
Write-Host "WMMA GEMM: $wmmaDesc"
Write-Host "Headroom : NVML $VramHeadroomMiB MiB physical WDDM guard (STRATA_VRAM_FREE=device)"
Write-Host "HeadAlias: $(if (-not $NoHeadAlias -and $drafterMode -ne 'off') { 'ON (RAM-shadowed fixed-VA VMM)' } else { 'OFF' })"
Write-Host "GPU      : $Gpu ($detectedGpuName, CC $detectedCC) $(if ($VramReserveMiB -gt 0) { "(reserve $VramReserveMiB MiB)" } else { '' })"
if ($resolvedSessionLog) {
    Write-Host "LogFile  : $resolvedSessionLog"
}
Write-Host "Endpoint : http://${HostAddr}:${Port}/v1/chat/completions"
Write-Host ""
Write-Host "Test with PowerShell:" -ForegroundColor Yellow
Write-Host @"
`$body = @{ model='$ModelName'; temperature=0; max_tokens=128; reasoning_effort='none'; messages=@(@{ role='user'; content='Explain HTTP/2 multiplexing in 3 bullet points.' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://${HostAddr}:${Port}/v1/chat/completions' -Method Post -ContentType 'application/json' -Body `$body | ConvertTo-Json -Depth 6
"@
Write-Host ""

$serverArgs = @("--engine", "strata", "--config", $cfgPath, "--host", $HostAddr, "--port", "$Port", "--no-api-key")
if ($loopActive) {
    $inv = [System.Globalization.CultureInfo]::InvariantCulture
    $serverArgs += @("--loop-sidecar", $LoopSidecar, "--loop-passes", "3")
    if ($LoopMode -eq "adaptive") {
        $serverArgs += @("--loop-adaptive")
    }
    if ($LoopTau1 -gt 0) {
        $serverArgs += @("--loop-tau1", [string]::Format($inv, "{0}", $LoopTau1))
    }
    if ($LoopTau2 -gt 0) {
        $serverArgs += @("--loop-tau2", [string]::Format($inv, "{0}", $LoopTau2))
    }
    if ($effectiveLoopKvMode) {
        $serverArgs += @("--loop-kv-mode", $effectiveLoopKvMode)
    }
}
if ($resolvedSessionLog) {
    $serverArgs += @("--session-log", $resolvedSessionLog)
}

$env:PYTHONPATH = Join-Path $Root "server"
& python $ServerPy @serverArgs
