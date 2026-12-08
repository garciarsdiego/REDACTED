<#
.SYNOPSIS
    End-to-end HTTP API benchmark suite for Strata v4 on a 6 GB VRAM Laptop (RTX 3060 sm_86).
.DESCRIPTION
    Tests four production configurations cleanly (restarting the server between modes to guarantee
    zero VRAM leakage):
      1) GSQ-RCO-IQ3_XXS 64K + DFlash 2 (short PT-BR, ~1K prefill, 512-tok Python code)
      2) GSQ-RCO-IQ3_XXS 128K + DFlash 2 (auto MFlashKV 1.27 MiB KV VRAM)
      3) GSQ-RCO-IQ3_XXS 64K + MTP (shared 0-MiB 65536+33 shortlist)
      4) UD-Q4_K_XL 64K + DFlash 2
#>
param(
    [string]$PortableDir = "C:\strata-qwen4-portable",
    [string]$ModelDir = "",
    [string]$Prompt1KPath = "",
    [int]$Port = 8095,
    [int]$VramHeadroomMiB = 256,
    [int]$VramReserveMiB = 0,
    [string]$Gpu = "0"
)

$ErrorActionPreference = "Stop"
$BaseUrl = "http://127.0.0.1:$Port"

if (-not $ModelDir) {
    foreach ($cand in @(
        (Join-Path $env:USERPROFILE "OneDrive\Área de Trabalho\Bare\qwen4-35b-a3b"),
        (Join-Path $env:USERPROFILE "Documents\Strata\Models\qwen4-35b-a3b"),
        "C:\qwen4-35b-a3b"
    )) {
        if (Test-Path $cand) { $ModelDir = $cand; break }
    }
}
if (-not $ModelDir -or -not (Test-Path $ModelDir)) {
    throw "ModelDir not found. Pass -ModelDir <path>."
}

$p9 = ""
if ($Prompt1KPath -and (Test-Path $Prompt1KPath)) {
    $p9 = Get-Content $Prompt1KPath -Raw -Encoding UTF8
} else {
    $p9 = ("Explique detalhadamente como funcionam caches L1, L2, L3, largura de banda de memoria DDR4, VRAM GDDR6, PCIe 4.0 x8 e arquitetura Mixture-of-Experts em GPUs Ampere de 6 GB de VRAM. " * 20) + "`nCom base nisso, resuma em 2 frases objetivas qual e o principal gargalo no prefill e no decode."
}

function Stop-StrataTree($proc) {
    if ($null -ne $proc -and -not $proc.HasExited) { & taskkill /PID $proc.Id /T /F 2>$null | Out-Null }
    Get-Process -Name "strata-rtx3060","strata" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

function Start-StrataServer([string]$ExtraArgsStr, [string]$Tag) {
    Stop-StrataTree $null
    $outLog = Join-Path $env:TEMP "strata-v4-bench-$Tag.out.log"
    $errLog = Join-Path $env:TEMP "strata-v4-bench-$Tag.err.log"
    Remove-Item $outLog, $errLog -Force -ErrorAction SilentlyContinue
    $scriptPath = Join-Path $PortableDir "run-laptop-6gb-api.ps1"
    $reserveArg = if ($VramReserveMiB -gt 0) { "-VramReserveMiB $VramReserveMiB" } else { "" }
    $argLine = "-NoProfile -ExecutionPolicy Bypass -File `"$scriptPath`" -ModelDir `"$ModelDir`" -Gpu $Gpu -Port $Port -VramHeadroomMiB $VramHeadroomMiB $reserveArg $ExtraArgsStr"
    $proc = Start-Process -FilePath "powershell.exe" -ArgumentList $argLine -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(240)
    $health = $null
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            if (Test-Path $outLog) { Get-Content $outLog -Tail 35 | Out-Host }
            if (Test-Path $errLog) { Get-Content $errLog -Tail 35 | Out-Host }
            throw "Strata exited prematurely ($Tag)"
        }
        try {
            $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 3
            if ($h.loaded -eq $true) { $health = $h; break }
        } catch {}
        Start-Sleep -Seconds 1
    }
    if ($null -eq $health) { Stop-StrataTree $proc; throw "Timeout waiting for /health ($Tag)" }
    return @{ Proc = $proc; Health = $health; OutLog = $outLog; ErrLog = $errLog }
}

function Invoke-StrataPrompt([string]$ModelName, [string]$Prompt, [int]$MaxTok = 128) {
    $bodyJson = @{
        model            = $ModelName
        temperature      = 0
        max_tokens       = $MaxTok
        reasoning_effort = "none"
        messages         = @(@{ role = "user"; content = $Prompt })
    } | ConvertTo-Json -Depth 6
    $resp = Invoke-WebRequest -Uri "$BaseUrl/v1/chat/completions" `
        -Method Post -ContentType "application/json; charset=utf-8" `
        -Body ([Text.Encoding]::UTF8.GetBytes($bodyJson)) -UseBasicParsing -TimeoutSec 600
    return ([Text.Encoding]::UTF8.GetString($resp.RawContentStream.ToArray()) | ConvertFrom-Json)
}

$results = New-Object System.Collections.Generic.List[object]

function Run-Stage([string]$Title, [string]$Tag, [string]$ServerArgsStr, [object[]]$Prompts) {
    Write-Host "`n============================================================" -ForegroundColor Yellow
    Write-Host " $Title" -ForegroundColor Yellow
    Write-Host "============================================================" -ForegroundColor Yellow
    $srv = Start-StrataServer -ExtraArgsStr $ServerArgsStr -Tag $Tag
    try {
        $s   = Invoke-RestMethod "$BaseUrl/v1/status"
        $eng = (Invoke-RestMethod "$BaseUrl/metrics").engine
        $bin = (Get-Process -Name "strata-rtx3060","strata" -ErrorAction SilentlyContinue | Select-Object -First 1).ProcessName
        Write-Host ("{0}.exe | model={1} | ctx={2} | kv={3} | slots={4} ({5} MiB) | VRAM={6}/{7} MiB (free={8} MiB) | RAM={9}/{10} GiB" -f `
            $bin, $srv.Health.model, $eng.max_context, $eng.kv, $eng.expert_slots, $eng.expert_cache_mib, `
            $s.machine.gpu.used_mib, $s.machine.gpu.total_mib, $eng.vram_free_mib, $s.machine.ram.used_gib, $s.machine.ram.total_gib) -ForegroundColor Green

        foreach ($p in $Prompts) {
            $r = Invoke-StrataPrompt -ModelName $srv.Health.model -Prompt $p.Text -MaxTok $p.MaxTok
            $t = $r.timings
            $acc = if ($t.draft_n -gt 0) { [math]::Round(100.0 * $t.draft_n_accepted / $t.draft_n, 1) } else { 0.0 }
            $vramNow = (Invoke-RestMethod "$BaseUrl/v1/status").machine.gpu.used_mib
            Write-Host ("{0,-18} | PP={1,6} ({2,4}t / {3,6}ms) | DEC={4,5} ({5,3}t) | Draft={6}/{7} ({8}%) | VRAM={9} MiB" -f `
                $p.Label, $t.prompt_per_second, $t.prompt_n, $t.prompt_ms, $t.predicted_per_second, $t.predicted_n, $t.draft_n_accepted, $t.draft_n, $acc, $vramNow)
            $results.Add([PSCustomObject]@{
                Caso     = $p.Label
                Ctx      = $eng.max_context
                KV       = $eng.kv
                Slots    = $eng.expert_slots
                PP_tps   = $t.prompt_per_second
                Dec_tps  = $t.predicted_per_second
                Tokens   = $t.predicted_n
                Draft    = "$($t.draft_n_accepted)/$($t.draft_n) ($acc%)"
                VRAM_MiB = $vramNow
            })
        }
    } finally { Stop-StrataTree $srv.Proc }
}

if (Test-Path (Join-Path $ModelDir "iq3_xxs\trunk40-iq3xxs.gguf")) {
    Run-Stage "1) IQ3_XXS 64K + DFlash 2" "iq3-64k-df2" "-Model iq3_xxs" @(
        @{ Label="4) IQ3 64K GPU";     Text="Explique em 2 frases curtas o que e uma GPU."; MaxTok=128 },
        @{ Label="5) IQ3 64K RAM/SSD"; Text="Explique a diferenca entre memoria RAM e SSD em 2 frases."; MaxTok=128 },
        @{ Label="9) IQ3 64K ~1K";     Text=$p9; MaxTok=96 },
        @{ Label="Code 512t DF2";      Text="Escreva uma classe Python completa (stdlib apenas) de cache LRU thread-safe com TTL por item, metricas de hit/miss e testes unitarios."; MaxTok=512 }
    )
    Run-Stage "2) IQ3_XXS 128K + DFlash 2 (MFlashKV)" "iq3-128k-df2" "-Model iq3_xxs -LongContext128K" @(
        @{ Label="6) IQ3 128K RAM/SSD"; Text="Explique a diferenca entre memoria RAM e SSD em 2 frases."; MaxTok=128 },
        @{ Label="9) IQ3 128K ~1K";     Text=$p9; MaxTok=96 }
    )
    Run-Stage "3) IQ3_XXS 64K + MTP (0 MB shortlist)" "iq3-64k-mtp" "-Model iq3_xxs -UseMtp" @(
        @{ Label="5) IQ3 64K MTP";      Text="Explique a diferenca entre memoria RAM e SSD em 2 frases."; MaxTok=128 },
        @{ Label="9) IQ3 MTP ~1K";      Text=$p9; MaxTok=96 }
    )
}

if (Test-Path (Join-Path $ModelDir "trunk40.gguf")) {
    Run-Stage "4) UD-Q4_K_XL 64K + DFlash 2" "q4-64k-df2" "-Model q4_k_xl" @(
        @{ Label="7) Q4 64K RAM/SSD";   Text="Explique a diferenca entre memoria RAM e SSD em 2 frases."; MaxTok=128 },
        @{ Label="9) Q4 64K ~1K";       Text=$p9; MaxTok=96 }
    )
}

Write-Host "`n================ RESUMO FINAL STRATA v4 ================" -ForegroundColor Green
$results | Format-Table -AutoSize
