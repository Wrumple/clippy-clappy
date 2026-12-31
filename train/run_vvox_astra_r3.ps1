<#
.SYNOPSIS
Turnkey Astra R3 SFT + Online Verifiable GRPO RL training runner for vvox (discrete ROCm/CUDA GPUs).

.DESCRIPTION
Runs on vvox to train `clappy-qwen3vl-8b-r3-astra-lora.gguf` (~10-15x faster than DOseE's Radeon 880M):
  1. Auto-detects Python training venv (Z:\clippy-train-venv or X:\AI\clippy-clappy\train-venv).
  2. Auto-downloads Qwen/Qwen3-VL-8B-Instruct-FP8 (~10.1 GB, resumable curl) if not cached locally.
  3. Builds train/data/{sft_r3_astra,sft_r3_val,grpo_r3_astra}.jsonl reusing train/sonnet_r3_rft_seed.jsonl.
  4. Runs Stage-1 W8A16 LoRA SFT (240 steps, eff_bs=16, r=16, lr=1.8e-4).
  5. Runs Stage-2 Online Verifiable GRPO RL (80 updates, G=6, oracle rescue, KL ref = Stage-1 SFT).
  6. Exports train/out/clappy-qwen3vl-8b-r3-astra-lora.gguf (~83 MiB).
#>
param(
    [string]$ModelDir = "",
    [string]$TrainPython = "",
    [int]$SftSteps = 240,
    [int]$GrpoUpdates = 80
)
$ErrorActionPreference = "Stop"

# 1. Pick Python venv
if (-not $TrainPython) {
    foreach ($cand in @(
        "Z:\clippy-train-venv\Scripts\python.exe",
        "X:\AI\clippy-clappy\train-venv\Scripts\python.exe",
        "$env:USERPROFILE\clippy-train-venv\Scripts\python.exe"
    )) {
        if (Test-Path $cand) { $TrainPython = $cand; break }
    }
}
if (-not $TrainPython -or -not (Test-Path $TrainPython)) {
    throw "No training venv found. Pass -TrainPython <path-to-python.exe>"
}
Write-Host "[vvox] Using Python: $TrainPython"

# 2. Pick / download Qwen3-VL-8B-Instruct-FP8 (10.1 GB, 100% compatible with W8A16 ROCm/CUDA)
if (-not $ModelDir) {
    foreach ($cand in @(
        "Z:\SiegeVault-AI\models\hf-train\Qwen3-VL-8B-Instruct-FP8",
        "X:\AI\clippy-clappy\hf-models\Qwen3-VL-8B-Instruct-FP8",
        "Z:\SiegeVault-AI\models\hf-train\Qwen3-VL-8B-Instruct"
    )) {
        if (Test-Path (Join-Path $cand "config.json")) { $ModelDir = $cand; break }
    }
}
if (-not $ModelDir) {
    $ModelDir = if (Test-Path "Z:\") { "Z:\SiegeVault-AI\models\hf-train\Qwen3-VL-8B-Instruct-FP8" } else { "X:\AI\clippy-clappy\hf-models\Qwen3-VL-8B-Instruct-FP8" }
}
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

$hfBase = "https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8/resolve/main"
$hfFiles = @(
    @("config.json", 100),
    @("chat_template.json", 100),
    @("generation_config.json", 50),
    @("model.safetensors.index.json", 1000),
    @("preprocessor_config.json", 50),
    @("video_preprocessor_config.json", 50),
    @("tokenizer_config.json", 100),
    @("tokenizer.json", 10000000),
    @("vocab.json", 4000000),
    @("model-00001-of-00002.safetensors", 5363400000),
    @("model-00002-of-00002.safetensors", 5226800000)
)
foreach ($entry in $hfFiles) {
    $name = $entry[0]; $minSz = [int64]$entry[1]
    $dst = Join-Path $ModelDir $name
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $minSz)) { continue }
    $ok = $false
    for ($try = 1; $try -le 40; $try++) {
        Write-Host "[vvox] Downloading $name (try $try)..."
        & curl.exe -L -C - --connect-timeout 20 --speed-limit 20000 --speed-time 30 --fail -sS -o $dst "$hfBase/$name"
        if ($LASTEXITCODE -eq 0 -or ((Test-Path $dst) -and ((Get-Item $dst).Length -ge $minSz))) { $ok = $true; break }
        Start-Sleep -Seconds 3
    }
    if (-not $ok) { throw "Failed to download $name" }
}
Write-Host "[vvox] Base model ready at $ModelDir"

# 3. Build Astra R3 datasets (reusing verified Sonnet 5.6 RFT trajectories)
New-Item -ItemType Directory -Force -Path "train\data", "train\out" | Out-Null
if ((Test-Path "train\sonnet_r3_rft_seed.jsonl") -and -not (Test-Path "train\data\sonnet_r3_rft.jsonl")) {
    Copy-Item "train\sonnet_r3_rft_seed.jsonl" "train\data\sonnet_r3_rft.jsonl"
}
& python train\build_r3_astra.py --reuse-sonnet
if ($LASTEXITCODE -ne 0) { throw "build_r3_astra.py failed" }

# 4. Stage-1 SFT (W8A16 + masked lm_head + auto-resume)
$extraArgs = @()
if (Test-Path "train\data\real_sft.jsonl") { $extraArgs += @("--extra-train-file", "train\data\real_sft.jsonl") }
if (Test-Path "train\data\gold_rules_sft.jsonl") { $extraArgs += @("--extra-train-file", "train\data\gold_rules_sft.jsonl") }

Write-Host "[vvox] Starting Stage-1 SFT ($SftSteps steps)..."
& $TrainPython train\train_sft.py --quant8 --auto-resume `
    --model $ModelDir `
    --train-file train\data\sft_r3_astra.jsonl `
    @extraArgs `
    --val-file train\data\sft_r3_val.jsonl `
    --out train\out\clappy-qwen3vl8b-r3-sft `
    --batch-size 4 --grad-accum 4 --max-seq-len 768 `
    --lora-r 16 --lora-alpha 32 --lr 1.8e-4 `
    --max-steps $SftSteps --eval-steps 40 --eval-samples 80 --save-steps 20
if ($LASTEXITCODE -ne 0) { throw "Stage-1 SFT failed" }

$sftBest = if (Test-Path "train\out\clappy-qwen3vl8b-r3-sft\best") { "train\out\clappy-qwen3vl8b-r3-sft\best" } else { "train\out\clappy-qwen3vl8b-r3-sft" }

# 5. Stage-2 Online Verifiable GRPO RL (KL ref = Stage-1 SFT)
Write-Host "[vvox] Starting Stage-2 Online Verifiable GRPO RL ($GrpoUpdates updates)..."
& $TrainPython train\train_grpo.py --quant8 --auto-resume `
    --model $ModelDir `
    --init-lora $sftBest `
    --prompts train\data\grpo_r3_astra.jsonl `
    --out train\out\clappy-qwen3vl8b-r3-grpo `
    --num-generations 6 --mini-batch-size 2 `
    --target-updates $GrpoUpdates --max-steps ($GrpoUpdates * 4) `
    --mu 2 --lr 1.5e-5 --beta 0.03 --max-completion-len 72 `
    --oracle-rescue --save-steps 10
if ($LASTEXITCODE -ne 0) { throw "Stage-2 GRPO failed" }

$grpoBest = if (Test-Path "train\out\clappy-qwen3vl8b-r3-grpo\best") { "train\out\clappy-qwen3vl8b-r3-grpo\best" } else { "train\out\clappy-qwen3vl8b-r3-grpo" }

# 6. Export GGUF LoRA (~83 MiB)
Write-Host "[vvox] Exporting GGUF LoRA..."
& python train\export_lora.py `
    --lora-dir $grpoBest `
    --base-model $ModelDir `
    --name clappy-qwen3vl-8b-r3-astra-lora.gguf
if ($LASTEXITCODE -ne 0) { throw "export_lora.py failed" }

Write-Host "[vvox] DONE! Exported train\out\clappy-qwen3vl-8b-r3-astra-lora.gguf"
