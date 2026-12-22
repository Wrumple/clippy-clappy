"""Stage 1: QLoRA / LoRA Supervised Fine-Tuning (SFT) for Clippy Clappy.

Bakes `planner.txt` + `split.txt` + verified teacher RFT / real desktop trajectories directly into
a LoRA adapter so the model runs with Clippy Clappy's compact ~200-token system prompt (~8x faster
prefill) and emits crisp batched multi-step plans in one shot.

Works on:
  - Linux / WSL2 with NVIDIA CUDA (A100/H100/RTX 4090/Quadro) or AMD ROCm (RX 7900 XT)
  - Models: Qwen3.5-9B, GUI-Owl-1.5-8B, Qwen3-VL-8B, Gemma-4-12B/26B, Qwen3.5-35B-A3B, Qwen4-35B-A3B

Usage:
  python train/train_sft.py \
      --model Qwen/Qwen3.5-9B \
      --train-file train/data/sft_train.jsonl \
      --val-file train/data/sft_val.jsonl \
      --out train/out/clappy-sft-lora \
      --qlora --epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def validate_jsonl(path: Path) -> int:
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            assert "messages" in row and len(row["messages"]) >= 2, f"bad row #{n}"
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA / QLoRA SFT trainer for Clippy Clappy.")
    ap.add_argument("--model", required=True, help="HF repo ID or local model directory")
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--val-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("train/out/clappy-sft-lora"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--qlora", action="store_true", help="4-bit NF4 base weights (fits 8B-12B in 16-20 GB VRAM)")
    ap.add_argument("--dry-run", action="store_true", help="Validate dataset & config without loading weights")
    a = ap.parse_args()

    n_train = validate_jsonl(a.train_file)
    n_val = validate_jsonl(a.val_file) if a.val_file and a.val_file.is_file() else 0
    print(f"Validated SFT data: train={n_train} ({a.train_file}), val={n_val}")
    if a.dry_run:
        print("Dry-run OK.")
        return

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as e:
        sys.exit(
            f"Missing training dependency ({e}). Install with:\n"
            "  pip install torch transformers peft trl datasets accelerate bitsandbytes"
        )

    bnb_cfg = None
    if a.qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if a.qlora:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    data_files = {"train": str(a.train_file)}
    if a.val_file and a.val_file.is_file():
        data_files["validation"] = str(a.val_file)
    ds = load_dataset("json", data_files=data_files)

    cfg = SFTConfig(
        output_dir=str(a.out),
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        max_length=a.max_seq_len,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if "validation" in ds else "no",
        assistant_only_loss=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
    )
    trainer.train()
    a.out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(a.out))
    tokenizer.save_pretrained(str(a.out))
    print(f"Saved SFT LoRA adapter to {a.out}")


if __name__ == "__main__":
    main()
