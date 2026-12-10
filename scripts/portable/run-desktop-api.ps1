<#
.SYNOPSIS
    Launches the Strata v4 Qwen4-35B-A3B OpenAI-compatible HTTP API server tuned for a 16 GB+ Desktop GPU
    (e.g., RTX 5060 Ti 16 GB sm_120 + Ryzen 9 9950X + NVMe).
.DESCRIPTION
    v4 Defaults ("RTX 3060 Max-Residency Edition", Tier 1 + Tier 2):
      - Model auto-detection (-Model auto|iq3_xxs|q4_k_xl, default auto): selects GSQ-RCO-IQ3_XXS
        when iq3_xxs\trunk40-iq3xxs.gguf + iq3_xxs\pack-iq3xxs are present (100% 10,240/10,240
        VRAM expert residency on 16 GB!), falling back to UD-Q4_K_XL otherwise.
      - Uses dual-arch strata.exe (sm_86 + sm_120/120a).
      - DFlash2 speculative drafter (STRATA_DF2_HEAD=native, --draft-tap block-input, --draft-conf 0.50,
        --spec 6, --lookup-max-t 12); pass -UseMtp for MTP fallback (uses --mtp-shortlist 65536 under -Simulate6GB).
      - Elastic 64K default context or 128K via -LongContext128K; supports -KvRamOffload / -NoKvRamOffload
        (MFlashKV RAM-tiered KV, auto-enabled at 128K under -Simulate6GB), --vram-headroom-mb (default 384 on
        16 GB desktop, 256 under -Simulate6GB), --ple-io ram, 12 GiB RAM prefix cache, and optional -Simulate6GB.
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
    [string]$Gpu = "1",
    [string]$LayerSplit = "auto",
    [int]$MaxContext = 65536,
    [string]$Kv = "",
    [int]$VramReserveMiB = 0,
    [ValidateRange(128, 4096)]
    [int]$VramHeadroomMiB = 384,
    [switch]$LongContext128K,
    [switch]$KvRamOffload,
    [switch]$NoKvRamOffload,
    [switch]$Simulate6GB,
    [switch]$UseMtp,
    [switch]$NoDraft,
    [switch]$NoMtp
)

$ErrorActionPreference = "Stop"
if ($KvRamOffload -and $NoKvRamOffload) {
    throw "Cannot specify both -KvRamOffload and -NoKvRamOffload."
}

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Exe = Join-Path $Root "strata.exe"
$ServerPy = Join-Path $Root "server\serve\server.py"

if (-not (Test-Path $Exe)) { throw "Missing strata.exe at $Exe" }
if (-not (Test-Path $ServerPy)) { throw "Missing server.py at $ServerPy" }

if ($Simulate6GB -and -not $PSBoundParameters.ContainsKey("VramHeadroomMiB")) {
    $VramHeadroomMiB = 256
}

if (-not $ModelDir) {
    $modelCandidates = [System.Collections.Generic.List[string]]::new()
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
    if ($HasIq3) { $SelectedModel = "iq3_xxs" }
    elseif ($HasQ4) {
        $dirLeaf = Split-Path -Leaf $ModelDir
        $SelectedModel = if ($dirLeaf -and $dirLeaf -ne "qwen4-35b-a3b") { "custom" } else { "q4_k_xl" }
    }
    else { throw "Neither iq3_xxs\trunk40-iq3xxs.gguf nor trunk40.gguf found under $ModelDir." }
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
    $IqProfile = Join-Path $IqDir "expert-profile-40x256.bin"
    $LearnedProfile = Join-Path $Root "expert-profile-40x256.desktop.iq3xxs.learned.bin"
    $BundledCalibrated = Join-Path $Root "expert-profile-40x256.iq3xxs.calibrated.bin"
    if (Test-Path $IqProfile) { $ProfileLoad = $IqProfile }
    elseif (Test-Path $LearnedProfile) { $ProfileLoad = $LearnedProfile }
    elseif (Test-Path $BundledCalibrated) { $ProfileLoad = $BundledCalibrated }
    elseif (Test-Path $BaseProfile) { $ProfileLoad = $BaseProfile }
    $ProfileSave = $LearnedProfile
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
        $packCandidates = [System.Collections.Generic.List[string]]::new()
        $packCandidates.Add((Join-Path $env:USERPROFILE "Documents\Strata\packs\qwen4-35b-a3b-ud-q4_k_xl"))
        $packCandidates.Add((Join-Path $ModelDir "pack"))
        $packCandidates.Add((Join-Path (Split-Path -Parent $ModelDir) "packs\qwen4-35b-a3b-ud-q4_k_xl"))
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
    $LearnedProfile = Join-Path $Root "expert-profile-40x256.desktop.learned.bin"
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

$effectiveMaxContext = if ($LongContext128K) { 131072 } elseif ($MaxContext -gt 0) { $MaxContext } else { 65536 }
$effectiveKv = if ($Kv) { $Kv } elseif ($SelectedModel -eq "iq3_xxs") { "k8v4" } else { "int8" }

$gpuIndices = @($Gpu -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$isMultiGpu = $gpuIndices.Count -gt 1

$engineArgs = @(
    "--pack", $PackDir,
    "--native", $Trunk,
    "--native-dense-gguf", $Trunk,
    "--ple-gguf", $PleShard,
    "--expert-cache", "auto",
    "--vram-headroom-mb", "$VramHeadroomMiB",
    "--ple-io", "ram",
    "--prefill", "4096",
    "--prompt-cache", "16",
    "--conversation-cache-mib", "12288",
    "--prompt-cache-every", "4096",
    "--prompt-cache-tail"
)
if (-not $isMultiGpu) {
    $engineArgs += @("--gpu", $Gpu)
}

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
    $engineArgs += @("--mtp", $MtpDir, "--spec", "3", "--spec-min-p", "0.5", "--lookup-max-t", "12")
    if ($Simulate6GB) {
        $engineArgs += @("--mtp-shortlist", "65536")
    }
} else {
    $engineArgs += @("--spec", "2", "--suffix-draft", "0")
}

$modeDesc = ""
if ($Simulate6GB) {
    $reserve = if ($VramReserveMiB -gt 0) { $VramReserveMiB } else { 10400 }
    $engineArgs += @("--vram-profile", "6g", "--vram-reserve-mib", "$reserve", "--max-context", "$effectiveMaxContext")
    if ($drafterMode -ne "off") { $engineArgs += @("--prefill-head-alias") }
    $useMFlashSim = $KvRamOffload -or (($LongContext128K -or $effectiveMaxContext -ge 131072) -and -not $NoKvRamOffload)
    if ($useMFlashSim) {
        $engineArgs += @("--kv-ram-offload")
        if ($Kv) { $engineArgs += @("--kv", $Kv) }
        $modeDesc = "Simulate 6 GB (reserve $reserve MiB, NVML $VramHeadroomMiB MiB, $effectiveMaxContext MFlashKV RAM-tiered KV, 0 evictions)"
    } elseif ($LongContext128K -and $NoKvRamOffload -and $SelectedModel -eq "q4_k_xl") {
        $kvType = if ($Kv) { $Kv } else { "q4_0" }
        $engineArgs += @("--no-kv-ram-offload", "--kv", $kvType, "--kv-resident", "20480")
        $modeDesc = "Simulate 6 GB (reserve $reserve MiB, legacy 128K RAM-tiered $kvType KV)"
    } else {
        if ($NoKvRamOffload) { $engineArgs += @("--no-kv-ram-offload") }
        $engineArgs += @("--kv-grow")
        if ($Kv) { $engineArgs += @("--kv", $Kv) }
        $modeDesc = "Simulate 6 GB (reserve $reserve MiB, NVML $VramHeadroomMiB MiB, $effectiveMaxContext elastic k8v4 + head-alias)"
    }
} else {
    $engineArgs += @("--max-context", "$effectiveMaxContext")
    if ($KvRamOffload) {
        $engineArgs += @("--kv-ram-offload")
        if ($Kv) { $engineArgs += @("--kv", $Kv) }
        $kvLabel = if ($Kv) { "${Kv}_ram" } else { "q4_0_ram" }
        $modeDesc = "Desktop $(if ($isMultiGpu) { "Multi-GPU ($Gpu, split=$LayerSplit)" } else { '16 GB+' }) ($effectiveMaxContext MFlashKV $kvLabel, headroom $VramHeadroomMiB MiB)"
    } else {
        if ($NoKvRamOffload) { $engineArgs += @("--no-kv-ram-offload") }
        if ($isMultiGpu) {
            $engineArgs += @("--kv", $effectiveKv)
            $modeDesc = "Desktop Multi-GPU ($Gpu, layer-split=$LayerSplit, $effectiveMaxContext static $effectiveKv, headroom $VramHeadroomMiB MiB)"
        } else {
            $engineArgs += @("--kv", $effectiveKv, "--kv-grow")
            $modeDesc = "Desktop 16 GB+ ($effectiveMaxContext elastic $effectiveKv, headroom $VramHeadroomMiB MiB)"
        }
    }
    if ($VramReserveMiB -gt 0) { $engineArgs += @("--vram-reserve-mib", "$VramReserveMiB") }
}

$cfgPath = Join-Path $env:TEMP "strata-qwen4-desktop-$Port.json"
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
if ($isMultiGpu) {
    $cfg["gpu"] = $Gpu
    $cfg["layer_split"] = $LayerSplit
}
$cfg | ConvertTo-Json -Depth 5 | Set-Content -Path $cfgPath -Encoding UTF8

Write-Host "=== Strata v4 Qwen4-35B-A3B (Desktop API Server) ===" -ForegroundColor Cyan
Write-Host "Binary   : $Exe (dual-arch sm_86 + sm_120)"
Write-Host "Model    : $SelectedModel ($ModelName) [requested=$Model]"
Write-Host "ModelDir : $ModelDir"
Write-Host "PackDir  : $PackDir"
Write-Host "PLE GGUF : $PleShard"
Write-Host "Profile  : $(if ($ProfileLoad) { $ProfileLoad } else { '(none)' })"
Write-Host "Drafter  : $drafterMode $(if ($drafterMode -eq 'dflash2') { "($DraftModel, HEAD=native, lookup=12)" } elseif ($drafterMode -eq 'mtp') { "($MtpDir$(if ($Simulate6GB) { ', MTP shortlist 65536' } else { '' }), lookup=12)" } else { '(disabled)' })"
Write-Host "Mode     : $modeDesc"
Write-Host "GPU      : $Gpu $(if ($isMultiGpu) { "(layer-split=$LayerSplit)" } else { '' })"
Write-Host "Endpoint : http://${HostAddr}:${Port}/v1/chat/completions"
Write-Host ""
Write-Host "Test with PowerShell:" -ForegroundColor Yellow
Write-Host @"
`$body = @{ model='$ModelName'; temperature=0; max_tokens=128; reasoning_effort='none'; messages=@(@{ role='user'; content='Explain HTTP/2 multiplexing in 3 bullet points.' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri 'http://${HostAddr}:${Port}/v1/chat/completions' -Method Post -ContentType 'application/json' -Body `$body | ConvertTo-Json -Depth 6
"@
Write-Host ""

$env:PYTHONPATH = Join-Path $Root "server"
if ($isMultiGpu) {
    & python $ServerPy --engine strata --config $cfgPath --gpu $Gpu --host $HostAddr --port $Port --no-api-key
} else {
    & python $ServerPy --engine strata --config $cfgPath --host $HostAddr --port $Port --no-api-key
}
