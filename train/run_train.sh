#!/usr/bin/env bash
# Turnkey 2-stage SFT + Online Verifiable GRPO RL training runner for Clippy Clappy.
# Works on:
#   - Cloud 1x H100 / A100 80 GB (CUDA): ~1.5-3 hours end-to-end for 8B-9B (~$5-$15)
#   - Linux / WSL2 with AMD RX 7900 XT 20 GB (ROCm + --qlora)
#
# Usage:
#   MODEL=Qwen/Qwen3.5-9B bash train/run_train.sh
#   MODEL=mPLUG/GUI-Owl-1.5-8B-Instruct QLORA=1 bash train/run_train.sh
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"
COUNT="${COUNT:-15000}"
VAL="${VAL:-500}"
GRPO_STEPS="${GRPO_STEPS:-800}"
QLORA="${QLORA:-1}"
OUT_NAME="${OUT_NAME:-clappy-lora.gguf}"

echo "=== [1/5] Generating ${COUNT} verifiable multi-app episodes across 16 Windows archetypes ==="
python3 train/collect_data.py --from-synth --count "${COUNT}" --val "${VAL}" --prompt-style compact --out train/data

# Merge real desktop episodes if present
if [ -f train/data/real_sft.jsonl ]; then
  echo "Merging real desktop episodes from train/data/real_sft.jsonl..."
  cat train/data/sft_train.jsonl train/data/real_sft.jsonl > train/data/sft_combined.jsonl
  TRAIN_FILE="train/data/sft_combined.jsonl"
else
  TRAIN_FILE="train/data/sft_train.jsonl"
fi

QLORA_FLAG=""
if [ "${QLORA}" = "1" ]; then
  QLORA_FLAG="--qlora"
fi

echo "=== [2/5] Stage 1: LoRA SFT (prompt distillation + DSL mastery) on ${MODEL} ==="
python3 train/train_sft.py \
  --model "${MODEL}" \
  --train-file "${TRAIN_FILE}" \
  --val-file train/data/sft_val.jsonl \
  --out train/out/clappy-sft-lora \
  --epochs 2 ${QLORA_FLAG}

echo "=== [3/5] Stage 2: Online Verifiable GRPO RL (accuracy + safety + single-turn burst speed) ==="
python3 train/train_grpo.py \
  --mode planner \
  --model "${MODEL}" \
  --init-lora train/out/clappy-sft-lora \
  --prompts train/data/grpo_prompts.jsonl \
  --out train/out/clappy-grpo-lora \
  --num-generations 8 \
  --max-steps "${GRPO_STEPS}" \
  ${QLORA_FLAG}

echo "=== [4/5] Verifying GRPO reward sanity ==="
python3 train/train_grpo.py --self-test

echo "=== [5/5] Done! Export to GGUF LoRA with: ==="
echo "  python3 train/export_lora.py --lora-dir train/out/clappy-grpo-lora --base-model ${MODEL} --name ${OUT_NAME} --install"
