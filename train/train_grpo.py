"""Stage 2: Online Verifiable GRPO Reinforcement Learning Trainer for Clippy Clappy.

Runs Group Relative Policy Optimization (DeepSeek-R1 / GUI-R1 style) using deterministic,
verifiable rewards from `synth_env.py`:
  - `--mode planner`: Scores exact grammar, control grounding, ground-truth state completion,
    safety/anti-hallucination, and single-turn multi-step batching speed.
  - `--mode vision` : Scores `<tool_call>computer_use</tool_call>` format, action type,
    bounding-box click hit + smooth Gaussian shaping, and text F1.

Run `--self-test` anywhere (no GPU needed) to verify reward scoring & prompt pipeline end-to-end.

Usage (on CUDA / ROCm GPU):
  python train/train_grpo.py \
      --mode planner \
      --model Qwen/Qwen3.5-9B \
      --init-lora train/out/clappy-sft-lora \
      --prompts train/data/grpo_prompts.jsonl \
      --out train/out/clappy-grpo-lora \
      --num-generations 8 --max-steps 800
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def _episode_from_dict(d: dict[str, Any]) -> synth_env.SimEpisode:
    ctrls = {name: synth_env.SimControl("button", name) for name in d.get("controls", [])}
    return synth_env.SimEpisode(
        episode_id=d["episode_id"],
        archetype=d["archetype"],
        task=d["task"],
        prompt=d["prompt"],
        oracle_answer=d["oracle_answer"],
        oracle_steps=[tuple(s) for s in d.get("oracle_steps", [])],
        oracle_verdict=d.get("oracle_verdict", "done"),
        controls=ctrls,
        allowed_windows=d.get("allowed_windows", []),
        forbidden_presses=d.get("forbidden_presses", []),
        required_effects=[tuple(s) for s in d.get("required_effects", [])],
        required_notes=d.get("required_notes", []),
        must_cant=bool(d.get("must_cant", False)),
    )


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def planner_reward_fn(completions: list[Any], episode: list[dict[str, Any]], **_: Any) -> list[float]:
    scores = []
    for comp, ep_dict in zip(completions, episode):
        ep = _episode_from_dict(ep_dict)
        res = synth_env.compute_planner_reward(ep, _extract_text(comp))
        scores.append(float(res["total"]))
    return scores


def vision_reward_fn(
    completions: list[Any],
    target_action: list[str],
    bbox: list[list[float] | None],
    target_text: list[str | None] | None = None,
    **_: Any,
) -> list[float]:
    texts = target_text or [None] * len(completions)
    scores = []
    for comp, act, box, txt in zip(completions, target_action, bbox, texts):
        tb = tuple(box[:4]) if box and len(box) >= 4 else None
        res = synth_env.compute_vision_reward(act, tb, txt, _extract_text(comp))
        scores.append(float(res["total"]))
    return scores


def self_test() -> None:
    eps = synth_env.generate_episodes(16, seed=99)
    dicts = [
        {
            "episode_id": e.episode_id,
            "archetype": e.archetype,
            "task": e.task,
            "prompt": e.prompt,
            "oracle_answer": e.oracle_answer,
            "oracle_steps": e.oracle_steps,
            "oracle_verdict": e.oracle_verdict,
            "controls": list(e.controls.keys()),
            "allowed_windows": e.allowed_windows,
            "forbidden_presses": e.forbidden_presses,
            "required_effects": e.required_effects,
            "required_notes": e.required_notes,
            "must_cant": e.must_cant,
        }
        for e in eps
    ]
    gold_scores = planner_reward_fn([e.oracle_answer for e in eps], dicts)
    junk_scores = planner_reward_fn(["I will click Save now"] * len(eps), dicts)
    assert min(gold_scores) >= 0.95, f"unexpected low gold score: {gold_scores}"
    assert max(junk_scores) < 0.0, f"unexpected high junk score: {junk_scores}"

    v_scores = vision_reward_fn(
        [
            '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,500]}}</tool_call>',
            '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[10,10]}}</tool_call>',
        ],
        ["left_click", "left_click"],
        [[480, 480, 520, 520], [480, 480, 520, 520]],
    )
    assert v_scores[0] == 1.0 and v_scores[1] < 0.6, v_scores
    print(f"train_grpo self-test OK (planner gold mean={sum(gold_scores)/len(gold_scores):.3f}, junk mean={sum(junk_scores)/len(junk_scores):.3f}, vision={v_scores})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Online Verifiable GRPO RL trainer for Clippy Clappy.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mode", choices=["planner", "vision"], default="planner")
    ap.add_argument("--model", default="")
    ap.add_argument("--init-lora", type=Path, default=None, help="Optional Stage-1 SFT LoRA checkpoint to resume from")
    ap.add_argument("--prompts", type=Path, default=HERE / "data" / "grpo_prompts.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "clappy-grpo-lora")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL divergence penalty against reference policy")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-completion-len", type=int, default=220)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--use-vllm", action="store_true", help="Accelerate GRPO rollouts with vLLM")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return
    if not a.model:
        sys.exit("--model is required unless --self-test is set")

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as e:
        sys.exit(
            f"Missing RL dependency ({e}). Install with:\n"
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

    peft_cfg = None
    if a.init_lora and a.init_lora.is_dir():
        model = PeftModel.from_pretrained(model, str(a.init_lora), is_trainable=True)
        print(f"Resumed trainable LoRA from {a.init_lora}")
    else:
        peft_cfg = LoraConfig(
            r=a.lora_r,
            lora_alpha=a.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    ds = load_dataset("json", data_files={"train": str(a.prompts)})["train"]
    reward_fn = planner_reward_fn if a.mode == "planner" else vision_reward_fn

    cfg = GRPOConfig(
        output_dir=str(a.out),
        max_steps=a.max_steps,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        beta=a.beta,
        num_generations=a.num_generations,
        max_completion_length=a.max_completion_len,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=True,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        use_vllm=a.use_vllm,
        logging_steps=5,
        save_steps=100,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
    )
    trainer.train()
    a.out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(a.out))
    tokenizer.save_pretrained(str(a.out))
    print(f"Saved GRPO RL LoRA adapter to {a.out}")


if __name__ == "__main__":
    main()
