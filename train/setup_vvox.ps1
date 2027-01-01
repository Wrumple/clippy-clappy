<#
.SYNOPSIS
Turnkey setup for Clippy Clappy v0.29.0 + Qwen3-VL-8B-Instruct + Astra R3 RL LoRA on Vvox (or any Windows PC).

.DESCRIPTION
1. Pulls latest `main` (unless -SkipPull) and builds `clippy-clappy.exe` (`--release -j 4`).
2. Stops any running `clippy-clappy` / `llama-server` and installs into `%LOCALAPPDATA%\ClippyClappy\bin`.
3. Finds or downloads `Qwen3VL-8B-Instruct-Q4_K_M.gguf` and `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`
   into `Z:\SiegeVault-AI\models\clippy-clappy` (when Z:\ exists, else `%LOCALAPPDATA%\ClippyClappy\models`),
   and registers the folder in `%LOCALAPPDATA%\ClippyClappy\models\elsewhere.txt`.
4. Copies `clappy-qwen3vl-8b-r3-astra-lora.gguf` beside the 8B GGUF (checks -LoraPath, train\out,
   Downloads, Google Drive, or Z:\SiegeVault-AI\models).
5. Runs `clippy-clappy --doctor` and `--server-start` to warm the GPU server.

.EXAMPLE
.\train\setup_vvox.ps1
.\train\setup_vvox.ps1 -LoraPath "$env:USERPROFILE\Downloads\clappy-qwen3vl-8b-r3-astra-lora.gguf"
#>
param(
    [string]$ModelDir = "",
    [string]$LoraPath = "",
    [string]$LoraUrl = "",
    [switch]$SkipPull,
    [switch]$SkipBuild,
    [switch]$SkipStart
)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if (-not $SkipPull) {
    $dirty = git status --porcelain
    if (-not $dirty) {
        Write-Host "[setup] Pulling origin/main..."
        git pull --ff-only origin main
        if ($LASTEXITCODE -ne 0) { throw "git pull failed" }
    } else {
        Write-Host "[setup] Working tree has local edits; skipping git pull."
    }
}

$appRoot = Join-Path $env:LOCALAPPDATA "ClippyClappy"
$binDir = Join-Path $appRoot "bin"
$localModelsDir = Join-Path $appRoot "models"
$installedExe = Join-Path $binDir "clippy-clappy.exe"

if (-not $SkipBuild) {
    Write-Host "[setup] Building clippy-clappy release binary (-j 4)..."
    cargo build --release -j 4
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
}

# Stop running processes before replacing binary
if (Test-Path $installedExe) {
    & $installedExe --server-stop 2>$null | Out-Null
}
Get-Process -Name "clippy-clappy", "llama-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 400

$builtExe = Join-Path $repoRoot "target\release\clippy-clappy.exe"
if (-not (Test-Path $builtExe)) {
    throw "Release binary not found at $builtExe. Re-run without -SkipBuild."
}
New-Item -ItemType Directory -Force -Path $binDir, $localModelsDir | Out-Null
Copy-Item -Path $builtExe -Destination $installedExe -Force
Write-Host "[setup] Installed $installedExe"

# Ensure binDir is on User PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$parts = if ($userPath) { $userPath -split ";" | Where-Object { $_ } } else { @() }
$normBin = $binDir.TrimEnd("\").ToLowerInvariant()
if (-not ($parts | Where-Object { $_.TrimEnd("\").ToLowerInvariant() -eq $normBin })) {
    [Environment]::SetEnvironmentVariable("Path", ((@($parts) + $binDir) -join ";"), "User")
    $env:Path = "$env:Path;$binDir"
}

# Pick model directory (prefer Z:\ on Vvox or X:\AI on DOseE)
if (-not $ModelDir) {
    if (Test-Path "Z:\") {
        $ModelDir = "Z:\SiegeVault-AI\models\clippy-clappy"
    } elseif (Test-Path "X:\AI") {
        $ModelDir = "X:\AI\clippy-clappy\models"
    } else {
        $ModelDir = $localModelsDir
    }
}
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

function Get-ResumableFile {
    param([string]$Url, [string]$Dest, [int64]$MinBytes)
    if ((Test-Path $Dest) -and ((Get-Item $Dest).Length -ge $MinBytes)) {
        Write-Host "[setup] Cached: $(Split-Path -Leaf $Dest)"
        return
    }
    for ($try = 1; $try -le 40; $try++) {
        Write-Host "[setup] Downloading $(Split-Path -Leaf $Dest) (try $try)..."
        & curl.exe -L -C - --connect-timeout 20 --speed-limit 20000 --speed-time 30 --fail -sS -o $Dest $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $Dest) -and ((Get-Item $Dest).Length -ge $MinBytes)) {
            return
        }
        Start-Sleep -Seconds 3
    }
    throw "Failed to download $Url -> $Dest"
}

# Reuse existing Qwen3VL-8B GGUF if already on Z:\SiegeVault-AI\models or %LOCALAPPDATA%
$modelName = "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
$mmprojName = "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
$loraName = "clappy-qwen3vl-8b-r3-astra-lora.gguf"

$searchRoots = @($ModelDir, $localModelsDir, "Z:\SiegeVault-AI\models", "X:\AI\clippy-clappy\models") | Where-Object { Test-Path $_ }
foreach ($pair in @(
    @($modelName, 4900000000, "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/$modelName"),
    @($mmprojName, 700000000, "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/$mmprojName")
)) {
    $fname = $pair[0]; $minSz = [int64]$pair[1]; $url = $pair[2]
    $dst = Join-Path $ModelDir $fname
    if (-not ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $minSz))) {
        $existing = $null
        foreach ($sr in $searchRoots) {
            $hit = Get-ChildItem -Path $sr -Filter $fname -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.Length -ge $minSz } | Select-Object -First 1
            if ($hit) { $existing = $hit.FullName; break }
        }
        if ($existing -and ($existing -ne $dst)) {
            Write-Host "[setup] Copying cached $fname from $existing..."
            Copy-Item -Path $existing -Destination $dst -Force
        } else {
            Get-ResumableFile -Url $url -Dest $dst -MinBytes $minSz
        }
    } else {
        Write-Host "[setup] Ready: $dst"
    }
}

# Install Astra R3 8B LoRA adapter beside the 8B GGUF
$loraDst = Join-Path $ModelDir $loraName
if (-not ((Test-Path $loraDst) -and ((Get-Item $loraDst).Length -ge 50000000))) {
    $loraSrc = ""
    if ($LoraPath -and (Test-Path $LoraPath)) {
        $loraSrc = $LoraPath
    } elseif ($LoraUrl) {
        Get-ResumableFile -Url $LoraUrl -Dest $loraDst -MinBytes 50000000
    } else {
        $candidates = @(
            (Join-Path $repoRoot "train\out\$loraName"),
            (Join-Path $env:USERPROFILE "Downloads\$loraName"),
            (Join-Path $env:USERPROFILE "Google Drive\My Drive\Clippy Clappy\$loraName"),
            "G:\My Drive\Clippy Clappy\$loraName",
            "Z:\SiegeVault-AI\models\$loraName",
            "Z:\SiegeVault-AI\models\clippy-clappy\$loraName"
        )
        foreach ($c in $candidates) {
            if ((Test-Path $c) -and ((Get-Item $c).Length -ge 50000000)) {
                $loraSrc = $c
                break
            }
        }
    }
    if ($loraSrc -and ($loraSrc -ne $loraDst)) {
        Write-Host "[setup] Installing Astra R3 LoRA from $loraSrc -> $loraDst"
        Copy-Item -Path $loraSrc -Destination $loraDst -Force
    } elseif (-not (Test-Path $loraDst)) {
        Write-Warning "[setup] $loraName not found locally yet. Download it from Google Drive (Clippy Clappy/$loraName) into $ModelDir and re-run, or pass -LoraPath."
    }
} else {
    Write-Host "[setup] Ready: $loraDst"
}

# Register ModelDir in elsewhere.txt when outside %LOCALAPPDATA%\ClippyClappy\models
if ($ModelDir.TrimEnd("\").ToLowerInvariant() -ne $localModelsDir.TrimEnd("\").ToLowerInvariant()) {
    $elsewhere = Join-Path $localModelsDir "elsewhere.txt"
    $lines = if (Test-Path $elsewhere) { Get-Content $elsewhere } else { @() }
    $normModel = $ModelDir.TrimEnd("\").ToLowerInvariant()
    if (-not ($lines | Where-Object { $_.Trim().Trim('"').TrimEnd("\").ToLowerInvariant() -eq $normModel })) {
        $lines = @($lines | Where-Object { $_.Trim() }) + $ModelDir
        Set-Content -Path $elsewhere -Value ($lines -join "`r`n") -Encoding UTF8
        Write-Host "[setup] Registered $ModelDir in $elsewhere"
    }
}

# Verify llama-server.exe exists, run --doctor, and start server
Write-Host "[setup] Running clippy-clappy --doctor..."
& $installedExe --doctor
if (-not $SkipStart) {
    $llamaExe = Join-Path $appRoot "llama\llama-server.exe"
    if (Test-Path $llamaExe) {
        Write-Host "[setup] Warming local GPU server (--server-start)..."
        & $installedExe --server-start
    } else {
        Write-Warning "[setup] llama-server.exe not yet in $appRoot\llama. Run 'clippy-clappy --setup' once to download llama.cpp Vulkan."
    }
}
Write-Host "[setup] Done! Clippy Clappy v0.29.0 is ready."
