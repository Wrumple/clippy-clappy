# Clippy Clappy Training Pipeline (SFT + Online Verifiable GRPO RL)

Train a fast, high-accuracy Clippy Clappy specialist LoRA (for **Qwen3.5-9B**, **GUI-Owl-1.5-8B**, **Qwen3-VL-8B**, **Gemma-4-12B/26B**, or **Qwen3.5/Qwen4-35B-A3B**) that:

1. Bakes the 2,500-token `planner.txt` + `split.txt` few-shot rules into the weights so `clippy-clappy` runs with the ~200-token compact prompt (`--short-prompt`, auto-enabled when a `*clappy*lora*.gguf` is loaded).
2. Learns single-turn multi-step bursts, cross-window `note:` + `go to`, and strict safety boundaries via online verifiable GRPO rewards.
3. Exports directly to a `llama.cpp` GGUF LoRA adapter auto-loaded by `clippy-clappy`.

## Pipeline Overview

| Script | Job |
|---|---|
| `train/synth_env.py` | 20-archetype verifiable Windows desktop simulator + stateful multi-turn `InteractiveApp` + deterministic GRPO reward functions (planner + GUI-R1 vision). |
| `train/collect_data.py` | Builds train/val JSONL from `synth_env.py`, real `--record-rl` desktop logs, `bench.py` harvests, frontier teacher RFT (`--distill`), and public HF GUI datasets (`--from-hf`). |
| `train/train_sft.py` | Stage 1 QLoRA/LoRA SFT (`TRL SFTTrainer`, assistant-only loss, cosine schedule). |
| `train/train_grpo.py` | Stage 2 online verifiable GRPO RL (`TRL GRPOTrainer`, grammar + grounding + state completion + safety + speed/batching rewards). |
| `train/eval_models.py` | Multi-turn live rollout benchmark arena comparing endpoints on end-to-end pass rate, safety, median task ms, and actions/min. |
| `train/export_lora.py` | Converts PEFT LoRA -> GGUF (`convert_lora_to_gguf.py`), installs into `%LOCALAPPDATA%\ClippyClappy\models`, and evaluates single-turn endpoints. |
| `train/run_train.sh` | Turnkey Linux / WSL2-ROCm / cloud H100 runner executing data generation -> Stage 1 SFT -> Stage 2 GRPO -> self-test in one command. |

## Step-by-Step Runbook

### 1. Generate verifiable training + eval datasets (runs on CPU in ~2 s)

```powershell
python train\collect_data.py --from-synth --count 10000 --val 500 --prompt-style compact --out train\data
```

Add real desktop trajectories from live use (`clippy-clappy --record-rl` or `CLIPPY_CLAPPY_RECORD_RL=1`):

```powershell
python train\collect_data.py --from-rl-logs --out train\data
```

Optional: distill verified trajectories from a frontier teacher (Claude / GPT / local 35B MoE):

```powershell
python train\collect_data.py --distill --teacher-endpoint http://127.0.0.1:8080/v1/chat/completions --teacher-model Qwen4-35B-A3B --count 1000 --out train\data
```

Optional: add public visual grounding data (ScreenSpot / OS-Atlas / Aguvis):

```powershell
python train\collect_data.py --from-hf OS-Copilot/OS-Atlas-data --count 10000 --out train\data
```

### 2. Stage 1 SFT + Stage 2 Online GRPO (Linux / WSL2 ROCm or Cloud CUDA GPU)

Install dependencies on your training box (Linux + CUDA H100/A100 80 GB, or Linux/WSL2 ROCm on RX 7900 XT 20 GB):

```bash
pip install torch transformers peft trl datasets accelerate bitsandbytes
```

Run Stage 1 (QLoRA SFT, ~20–40 min on 1x H100 for 8B–9B, ~2–3 h on RX 7900 XT):

```bash
python train/train_sft.py \
  --model Qwen/Qwen3.5-9B \
  --train-file train/data/sft_train.jsonl \
  --val-file train/data/sft_val.jsonl \
  --out train/out/clappy-sft-lora \
  --qlora --epochs 2
```

Run Stage 2 (Online Verifiable GRPO RL, ~1–3 h on 1x H100):

```bash
python train/train_grpo.py \
  --mode planner \
  --model Qwen/Qwen3.5-9B \
  --init-lora train/out/clappy-sft-lora \
  --prompts train/data/grpo_prompts.jsonl \
  --out train/out/clappy-grpo-lora \
  --num-generations 8 --max-steps 800 --qlora
```

### 3. Export GGUF LoRA & Deploy into Clippy Clappy

```powershell
python train\export_lora.py --lora-dir train\out\clappy-grpo-lora --base-model Qwen/Qwen3.5-9B --name clappy-qwen35-9b-lora.gguf --install
```

Clippy Clappy auto-loads `*clappy*lora*.gguf` from `%LOCALAPPDATA%\ClippyClappy\models\` and switches to `--short-prompt` automatically (or pass `--lora <path>` explicitly).

### 4. Measure Before vs. After

```powershell
# Fast 24-task multi-turn rollout arena (pass rate, safety, median ms, actions/min):
python train\eval_models.py --endpoint http://127.0.0.1:8080/v1/chat/completions --model Qwen3VL-8B --count 24

# Fast 64-task held-out single-turn benchmark (accuracy, safety, grammar, latency):
python train\export_lora.py --eval-endpoint http://127.0.0.1:8080/v1/chat/completions --eval-model Qwen3VL-8B --eval-count 64

# Full 99-task real Windows Edge/WinForms benchmark:
python tests\bench\bench.py
```

### Turnkey 1-Command Run (Cloud H100/A100 or Linux/WSL2 ROCm)

```bash
MODEL=Qwen/Qwen3.5-9B COUNT=15000 GRPO_STEPS=800 QLORA=1 bash train/run_train.sh
```
