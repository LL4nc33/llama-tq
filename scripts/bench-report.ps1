# Benchmark report for llama-tq on Windows: detects the system, runs a short fixed llama-bench set on every backend
# it finds (CUDA, Vulkan, CPU) and prints a Markdown block to paste into a "Benchmark report" issue on GitHub.
#
#   powershell -ExecutionPolicy Bypass -File scripts\bench-report.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\bench-report.ps1 -BinDir build\bin\Release
#
# Options: -BinDir (the directory that holds llama-bench.exe), -Threads N, -CpuOnly, -NoCpu, -SmallOnly,
#          -DetectOnly (system block only, no downloads, no runs).
# The two models (about 3.3 GB together) are downloaded once into %LOCALAPPDATA%\llama-tq-bench, or into
# $env:LLAMA_TQ_BENCH_DIR. The report holds no host name, user name or path.
param(
    [string]$BinDir = "",
    [int]$Threads = 0,
    [switch]$CpuOnly,
    [switch]$NoCpu,
    [switch]$SmallOnly,
    [switch]$DetectOnly
)
# native tools (llama-bench, nvidia-smi, git) write logs to stderr: in Windows PowerShell 5.1 a "Stop" preference
# would turn those into terminating errors, so errors are handled where they matter
$ErrorActionPreference = "Continue"

$Small  = @{ Repo = "unsloth/Qwen3.5-0.8B-GGUF";           File = "Qwen3.5-0.8B-Q8_0.gguf" }
$Medium = @{ Repo = "unsloth/Qwen3-4B-Instruct-2507-GGUF"; File = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf" }
$Cache  = if ($env:LLAMA_TQ_BENCH_DIR) { $env:LLAMA_TQ_BENCH_DIR } else { Join-Path $env:LOCALAPPDATA "llama-tq-bench" }

# llama-bench.exe: -BinDir, then PATH, then the usual build places
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Bench = $null
$candidates = @($BinDir, (Join-Path $Here "..\build\bin\Release"), (Join-Path $Here "..\build\bin"), $Here, (Join-Path $Here ".."), ".")
$onPath = Get-Command llama-bench.exe -ErrorAction SilentlyContinue
if ($onPath) { $candidates = @($BinDir, (Split-Path -Parent $onPath.Source)) + $candidates[1..($candidates.Count - 1)] }
foreach ($d in $candidates) {
    if ($d -and (Test-Path (Join-Path $d "llama-bench.exe"))) { $Bench = (Resolve-Path (Join-Path $d "llama-bench.exe")).Path; break }
}
if (-not $Bench -and -not $DetectOnly) {
    Write-Host "llama-bench.exe not found: build llama-tq, then pass its directory with -BinDir"
    exit 1
}

# --- system ---------------------------------------------------------------------------------------------------------
$osInfo = Get-CimInstance Win32_OperatingSystem
$os = "$($osInfo.Caption.Trim()) (build $($osInfo.BuildNumber), $env:PROCESSOR_ARCHITECTURE)"
$model = (Get-CimInstance Win32_ComputerSystem).Model
if ($model -match "Virtual|VMware|KVM|QEMU") { $os += ", virtual machine" }
$cpus = @(Get-CimInstance Win32_Processor)
$cpuDesc = "$($cpus[0].Name.Trim()) ($(($cpus | Measure-Object NumberOfCores -Sum).Sum) cores, $(($cpus | Measure-Object NumberOfLogicalProcessors -Sum).Sum) threads)"
$ram = "{0:N0} GiB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)

$gpus = @()
$smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($smi) {
    foreach ($l in (& nvidia-smi.exe --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null)) {
        $p = $l.Split(",") | ForEach-Object { $_.Trim() }
        if ($p.Count -ge 3) {
            $mem = if ($p[1] -eq "[N/A]") { "memory shared with the CPU" } else { $p[1] }
            $gpus += "$($p[0]), $mem, NVIDIA driver $($p[2])"
        }
    }
}
foreach ($v in (Get-CimInstance Win32_VideoController)) {
    if ($v.Name -notmatch "NVIDIA|Microsoft Basic|Remote") { $gpus += "$($v.Name), driver $($v.DriverVersion)" }
}
if ($gpus.Count -eq 0) { $gpus = @("none found") }
$gpus = $gpus | Group-Object | ForEach-Object { if ($_.Count -gt 1) { "$($_.Count)× $($_.Name)" } else { $_.Name } }

# --- runs -----------------------------------------------------------------------------------------------------------
$rows = @(); $build = ""; $ran = @()

function Get-Model($m) {
    $out = Join-Path $Cache $m.File
    if (-not (Test-Path $out) -or (Get-Item $out).Length -eq 0) {
        New-Item -ItemType Directory -Force -Path $Cache | Out-Null
        Write-Host "downloading $($m.File) from huggingface.co/$($m.Repo) ..."
        $ProgressPreference = "SilentlyContinue"
        Invoke-WebRequest -Uri "https://huggingface.co/$($m.Repo)/resolve/main/$($m.File)" -OutFile "$out.part" -ErrorAction Stop
        Move-Item -Force "$out.part" $out
    }
    return $out
}

function Invoke-Bench($label, $modelPath, [string[]]$benchArgs) {
    Write-Host "llama-bench on ${label}: $(Split-Path -Leaf $modelPath) $($benchArgs -join ' ')"
    $a = @("-m", $modelPath, "-o", "jsonl", "-r", "3") + $benchArgs
    if ($Threads -gt 0) { $a += @("-t", "$Threads") }
    $out = & $Bench @a 2>$null
    if (-not $out) {
        $script:rows += "| $label | $([IO.Path]::GetFileNameWithoutExtension($modelPath)) | $($benchArgs -join ' ') | failed | |"
        return
    }
    foreach ($line in $out) {
        if (-not $line.Trim()) { continue }
        $r = $line | ConvertFrom-Json
        if (-not $script:build) { $script:build = "b$($r.build_number) ($($r.build_commit))" }
        $test = if ($r.n_prompt -ne 0) { "pp$($r.n_prompt)" } else { "tg$($r.n_gen)" }
        if ($r.n_depth -ne 0) { $test += " @ d$($r.n_depth)" }
        $script:rows += ("| {0} | {1} | {2} | {3}/{4} | {5:N1} ± {6:N1} |" -f $label, $r.model_type, $test, $r.type_k, $r.type_v, $r.avg_ts, $r.stddev_ts)
    }
}

if (-not $DetectOnly) {
    $smallPath = Get-Model $Small
    if (-not $SmallOnly) { $mediumPath = Get-Model $Medium }

    if (-not $CpuOnly) {
        # the first device of every GPU backend of this build (CUDA0, Vulkan0, ...)
        $seen = @{}
        foreach ($l in (& $Bench --list-devices 2>$null)) {
            if ($l -match '^\s+([A-Za-z]+)(\d+):') {
                $dev = "$($Matches[1])$($Matches[2])"
                if ($seen.ContainsKey($Matches[1])) { continue }
                $seen[$Matches[1]] = $true
                $ran += $dev
                Invoke-Bench $dev $smallPath @("-dev", $dev, "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128")
                if (-not $SmallOnly) {
                    Invoke-Bench $dev $mediumPath @("-dev", $dev, "-ngl", "99", "-fa", "1", "-p", "512", "-n", "128")
                    # long-context decode with the default and a TurboQuant KV cache
                    Invoke-Bench $dev $mediumPath @("-dev", $dev, "-ngl", "99", "-fa", "1", "-p", "0", "-n", "64", "-d", "4096", "-ctk", "f16", "-ctv", "f16")
                    Invoke-Bench $dev $mediumPath @("-dev", $dev, "-ngl", "99", "-fa", "1", "-p", "0", "-n", "64", "-d", "4096", "-ctk", "ktq4_1", "-ctv", "vtq4_1")
                }
            }
        }
    }
    if (-not $NoCpu) {
        $ran += "CPU"
        Invoke-Bench "CPU" $smallPath @("-dev", "none", "-ngl", "0", "-fa", "1", "-p", "512", "-n", "128")
        if (-not $SmallOnly) { Invoke-Bench "CPU" $mediumPath @("-dev", "none", "-ngl", "0", "-fa", "1", "-p", "512", "-n", "128") }
    }
}

# a build from a git checkout without build info: take the commit from git
if (-not $build -or $build -like "*unknown*") {
    $c = $null
    try { $c = & git -C (Join-Path $Here "..") rev-parse --short=10 HEAD 2>$null } catch { }
    if ($c -and $LASTEXITCODE -eq 0) { $build = "commit $c" }
}

# --- report ---------------------------------------------------------------------------------------------------------
$report = @("### llama-tq benchmark report", "", "| | |", "|---|---|",
    "| llama-tq | $(if ($build) { $build } else { 'not run' }) |", "| OS | $os |", "| CPU | $cpuDesc |", "| RAM | $ram |")
$report += $gpus | ForEach-Object { "| GPU | $_ |" }
if ($ran.Count -gt 0) { $report += "| Backends run | $($ran -join ' ') |" }
if ($rows.Count -gt 0) {
    $report += @("", "| Backend | Model | Test | KV cache (K/V) | t/s |", "|---|---|---|---|---|") + $rows
    $models = "$($Small.Repo) $($Small.File)" + $(if (-not $SmallOnly) { ", $($Medium.Repo) $($Medium.File)" } else { "" })
    $report += @("", "llama-bench, 3 repetitions, flash attention on$(if ($Threads -gt 0) { ", $Threads CPU threads" }); models: $models.")
}
$report | Write-Output
