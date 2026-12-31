"""Stage 1: Native PyTorch + PEFT LoRA Supervised Fine-Tuning (SFT) for Clippy Clappy.

Works cleanly on Windows ROCm (RX 7900 XT), Linux CUDA/ROCm, and multimodal VLMs
(Qwen3-VL / GUI-Owl-1.5 / Qwen3.5 / Gemma-4) without requiring `torch.distributed` or `trl`.

Bakes `planner.txt` + `split.txt` + verified real desktop trajectories directly into a
language-model-only LoRA adapter (`q/k/v/o/gate/up/down_proj`) so `convert_lora_to_gguf.py`
exports a clean llama.cpp GGUF LoRA that leaves `mmproj` untouched and runs with Clippy Clappy's
compact ~200-token system prompt (~8x faster prefill).

Usage:
  Z:\\clippy-train-venv\\Scripts\\python.exe train/train_sft.py \\
      --model Z:\\SiegeVault-AI\\models\\hf-train\\GUI-Owl-1.5-4B-Instruct \\
      --train-file train/data/sft_train.jsonl \\
      --extra-train-file train/data/real_sft.jsonl \\
      --extra-train-file train/data/gold_rules_sft.jsonl \\
      --val-file train/data/sft_val.jsonl \\
      --out train/out/clappy-sft-lora \\
      --max-steps 500
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any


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


def _extract_ids(enc: Any) -> list[int]:
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if hasattr(enc, "input_ids"):
        ids = enc.input_ids
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]
    if isinstance(enc, dict) and "input_ids" in enc:
        ids = enc["input_ids"]
        return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]
    return [int(x) for x in enc]


def _encode_example(tokenizer: Any, msgs: list[dict[str, str]], max_len: int) -> tuple[list[int], list[int]] | None:
    prompt_ids = _extract_ids(
        tokenizer.apply_chat_template(
            msgs[:-1],
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    full_ids = _extract_ids(
        tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if len(full_ids) <= len(prompt_ids):
        return None
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    if all(x == -100 for x in labels):
        return None
    return full_ids, labels


def _collate(batch: list[tuple[list[int], list[int]]], pad_id: int, torch_mod: Any) -> dict[str, Any]:
    max_l = max(len(x[0]) for x in batch)
    # Round up to multiple of 8 for fast ROCm/CUDA GEMMs.
    max_l = ((max_l + 7) // 8) * 8
    input_ids, attn_mask, labels = [], [], []
    for ids, lbs in batch:
        pad = max_l - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn_mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbs + [-100] * pad)
    return {
        "input_ids": torch_mod.tensor(input_ids, dtype=torch_mod.long),
        "attention_mask": torch_mod.tensor(attn_mask, dtype=torch_mod.long),
        "labels": torch_mod.tensor(labels, dtype=torch_mod.long),
    }


def _load_vlm_or_lm(model_path: str, torch_mod: Any, quant8: bool = False):
    if quant8:
        HERE = Path(__file__).resolve().parent
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import w8a16_loader

        return w8a16_loader.load_vlm_or_lm_quant8(model_path, torch_mod)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_vlm = any("ConditionalGeneration" in x or "VL" in x for x in archs) or hasattr(cfg, "vision_config")
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    device = "cuda" if torch_mod.cuda.is_available() else "cpu"
    dtype = torch_mod.bfloat16 if (device == "cuda" and torch_mod.cuda.is_bf16_supported()) else torch_mod.float32
    print(f"Loading {model_path} via {cls.__name__} (vlm={is_vlm}, device={device}, dtype={dtype})...", flush=True)
    model = cls.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        use_kernels=False,
        trust_remote_code=True,
    )
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)
    model.to(device)
    for name, p in model.named_parameters():
        if "visual" in name or "vision" in name:
            p.requires_grad_(False)
    model.config.use_cache = False
    return model, device, dtype


def _forward_sft_loss(model: Any, batch: dict[str, Any], torch_mod: Any) -> Any:
    """Exact cross-entropy loss computing `lm_head` ONLY on non-masked response tokens (`labels != -100`).
    Mathematically identical to full-sequence CE, saving ~2 GB VRAM and ~9x lm_head FLOPs."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is not None and lm_head is not None:
        out = backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden = out.last_hidden_state[:, :-1, :]
        shift_labels = batch["labels"][:, 1:]
        active = shift_labels != -100
        if active.any():
            sel_logits = lm_head(hidden[active]).float()
            return torch_mod.nn.functional.cross_entropy(sel_logits, shift_labels[active])
    return model(**batch).loss


def main() -> None:
    ap = argparse.ArgumentParser(description="Native PyTorch + PEFT LoRA SFT trainer for Clippy Clappy.")
    ap.add_argument("--model", required=True, help="HF repo ID or local model directory")
    ap.add_argument("--init-lora", type=Path, default=None, help="Optional existing LoRA adapter to resume training from")
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--extra-train-file", type=Path, action="append", default=[])
    ap.add_argument("--val-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("train/out/clappy-sft-lora"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="Optional optimizer step cap (overrides epochs when > 0)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--eval-samples", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--auto-resume", action="store_true", help="Resume from <out>/latest + trainer_state.json if present")
    ap.add_argument("--quant8", action="store_true", help="Load frozen base weights in pure-PyTorch W8A16 Int8 (supports FP8 & BF16 HF checkpoints on 12-16 GB ROCm/CUDA)")
    ap.add_argument("--dry-run", action="store_true", help="Validate dataset & config without loading weights")
    a = ap.parse_args()

    train_files = [a.train_file] + [p for p in a.extra_train_file if p and p.is_file()]
    n_train = sum(validate_jsonl(p) for p in train_files)
    n_val = validate_jsonl(a.val_file) if a.val_file and a.val_file.is_file() else 0
    print(f"Validated SFT data: train={n_train} ({[str(p) for p in train_files]}), val={n_val}", flush=True)
    if a.dry_run:
        print("Dry-run OK.")
        return

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    def load_encoded(paths: list[Path], repeat_real: bool = True) -> list[tuple[list[int], list[int]]]:
        out = []
        for p in paths:
            reps = 6 if (repeat_real and "real_sft" in p.name) else 1
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    msgs = json.loads(line)["messages"]
                    enc = _encode_example(tokenizer, msgs, a.max_seq_len)
                    if enc is not None:
                        for _ in range(reps):
                            out.append(enc)
        return out

    t0 = time.perf_counter()
    train_data = load_encoded(train_files, repeat_real=True)
    val_data = load_encoded([a.val_file], repeat_real=False) if (a.val_file and a.val_file.is_file()) else []
    rng = random.Random(a.seed)
    rng.shuffle(train_data)
    avg_len = sum(len(x[0]) for x in train_data) / max(len(train_data), 1)
    print(f"Tokenized train={len(train_data)} (avg {avg_len:.0f} tok), val={len(val_data)} in {time.perf_counter()-t0:.1f}s", flush=True)

    model, device, _ = _load_vlm_or_lm(a.model, torch, quant8=a.quant8)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # Target ONLY language-model linear projections (never visual tower layers).
    resume_step = 0
    resume_best = float("inf")
    latest_dir = a.out / "latest"
    state_file = latest_dir / "trainer_state.json"
    init_lora_dir = a.init_lora
    if a.auto_resume and latest_dir.is_dir() and state_file.is_file():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        resume_step = int(st.get("step", 0))
        resume_best = float(st.get("best_val", float("inf")))
        init_lora_dir = latest_dir
        print(f"Auto-resuming SFT from {latest_dir} at step {resume_step} (best_val={resume_best:.4f})", flush=True)

    if init_lora_dir and init_lora_dir.is_dir():
        model = PeftModel.from_pretrained(model, str(init_lora_dir), is_trainable=True)
        print(f"Resumed trainable LoRA weights from {init_lora_dir}", flush=True)
    else:
        lang_targets = r".*(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$"
        lora_cfg = LoraConfig(
            r=a.lora_r,
            lora_alpha=a.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lang_targets,
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Verify zero vision modules were targeted.
    bad_vis = [n for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n)]
    assert not bad_vis, f"Vision parameters must not be trainable: {bad_vis[:3]}"

    micro_per_epoch = max(1, math.ceil(len(train_data) / a.batch_size))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / a.grad_accum))
    total_steps = a.max_steps if a.max_steps > 0 else max(1, int(round(steps_per_epoch * a.epochs)))
    warmup_steps = max(1, int(0.05 * total_steps))
    print(f"Training plan: total_steps={total_steps}, bs={a.batch_size}, grad_accum={a.grad_accum} (eff_bs={a.batch_size*a.grad_accum}), lr={a.lr}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    @torch.no_grad()
    def run_eval() -> float:
        if not val_data:
            return float("nan")
        model.eval()
        losses = []
        subset = val_data[: max(1, a.eval_samples)]
        for i in range(0, len(subset), a.batch_size):
            batch = _collate(subset[i : i + a.batch_size], pad_id, torch)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = _forward_sft_loss(model, batch, torch)
            losses.append(float(loss.item()))
        model.train()
        return sum(losses) / max(len(losses), 1)

    a.out.mkdir(parents=True, exist_ok=True)
    model.train()
    opt.zero_grad(set_to_none=True)

    def make_batches() -> list[list[tuple[list[int], list[int]]]]:
        # Length-bucketed mini-batching (within 64-batch mega-chunks) minimizes pad tokens for ~1.5x faster GPU SFT.
        order = list(train_data)
        rng.shuffle(order)
        bs = a.batch_size
        mega = max(bs, bs * 64)
        batches: list[list[tuple[list[int], list[int]]]] = []
        for i in range(0, len(order), mega):
            chunk = order[i : i + mega]
            chunk.sort(key=lambda x: len(x[0]))
            for j in range(0, len(chunk), bs):
                if j + bs <= len(chunk) or len(order) < bs:
                    batches.append(chunk[j : j + bs])
        rng.shuffle(batches)
        return batches

    step = resume_step
    batches = make_batches()
    b_idx = 0
    if resume_step > 0:
        for _ in range(resume_step):
            sched.step()
            for _ in range(a.grad_accum):
                if b_idx >= len(batches):
                    batches = make_batches()
                    b_idx = 0
                b_idx += 1
    accum_loss = 0.0
    tok_count = 0
    t_log = time.perf_counter()
    best_val = resume_best

    while step < total_steps:
        step_loss = 0.0
        for _ in range(a.grad_accum):
            if b_idx >= len(batches):
                batches = make_batches()
                b_idx = 0
            chunk = batches[b_idx]
            b_idx += 1
            batch = _collate(chunk, pad_id, torch)
            tok_count += int(batch["attention_mask"].sum().item())
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = _forward_sft_loss(model, batch, torch) / a.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        accum_loss += step_loss

        if step == 1 or step % 5 == 0 or step == total_steps:
            # Guard against Windows WDDM TDR silent GPU reset (produces garbage weights ~1e35 or NaNs)
            sample_max = max(float(p.detach().abs().max().item()) for p in model.parameters() if p.requires_grad)
            if not math.isfinite(step_loss) or not math.isfinite(sample_max) or sample_max > 100.0:
                sys.exit(f"FATAL: unstable/TDR-corrupted GPU state at step {step} (loss={step_loss}, max_w={sample_max}). Lower --batch-size or --max-seq-len.")
            dt = max(time.perf_counter() - t_log, 1e-3)
            denom = 1 if step == 1 else (step % 5 if step % 5 != 0 else 5)
            avg_l = accum_loss / denom
            tps = tok_count / dt
            vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            print(
                f"[SFT {step:4d}/{total_steps}] loss={avg_l:.4f} lr={sched.get_last_lr()[0]:.2e} "
                f"tok/s={tps:.0f} peak_vram={vram_gb:.2f}GB",
                flush=True,
            )
            accum_loss = 0.0
            tok_count = 0
            t_log = time.perf_counter()

        if val_data and a.eval_steps > 0 and (step % a.eval_steps == 0 or step == total_steps):
            vl = run_eval()
            print(f"  -> [SFT eval @ step {step}] val_loss={vl:.4f} (best={min(best_val, vl):.4f})", flush=True)
            if vl < best_val:
                best_val = vl
                best_dir = a.out / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))

        if a.save_steps > 0 and step % a.save_steps == 0 and step < total_steps:
            latest_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(latest_dir))
            tokenizer.save_pretrained(str(latest_dir))
            state_file.write_text(json.dumps({"step": step, "best_val": best_val}), encoding="utf-8")
            if step % (a.save_steps * 2) == 0:
                ckpt = a.out / f"step-{step}"
                ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt))
                tokenizer.save_pretrained(str(ckpt))

    model.save_pretrained(str(a.out))
    tokenizer.save_pretrained(str(a.out))
    print(f"Saved SFT LoRA adapter to {a.out} (best val_loss={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
