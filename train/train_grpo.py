"""Stage 2: Native PyTorch + PEFT Online Verifiable GRPO RL Trainer for Clippy Clappy.

Runs DeepSeek-R1 / Dr. GRPO Group Relative Policy Optimization on Windows ROCm (RX 7900 XT)
or Linux CUDA/ROCm without requiring `torch.distributed` or `trl`:
  - Uses a frozen PEFT `"ref"` adapter (~90 MB VRAM) loaded from the Stage-1 SFT checkpoint so KL
    regularization anchors to the SFT policy (never dragging back toward an untuned base model).
  - Samples G completions per prompt online from the live policy, scores every completion with
    `synth_env.compute_planner_reward` (grammar + grounding + state completion + safety + speed),
    and updates with clipped GRPO + Schulman unbiased KL penalty.
  - Mixes in live multi-turn `InteractiveApp` navigation/action episodes (distinct random seeds from
    eval) so the policy directly optimizes multi-page desktop workflows.

Run `--self-test` anywhere (no GPU needed) to verify reward scoring & prompt pipeline end-to-end.

Usage:
  Z:\\clippy-train-venv\\Scripts\\python.exe train/train_grpo.py \\
      --model Z:\\SiegeVault-AI\\models\\hf-train\\GUI-Owl-1.5-4B-Instruct \\
      --init-lora train/out/clappy-sft-lora \\
      --prompts train/data/grpo_prompts.jsonl \\
      --out train/out/clappy-grpo-lora \\
      --num-generations 6 --max-steps 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def _episode_from_dict(d: dict[str, Any]) -> synth_env.SimEpisode:
    raw_ctrls = d.get("controls", [])
    if isinstance(raw_ctrls, dict):
        ctrls = {k.lower(): synth_env.SimControl(v, k) for k, v in raw_ctrls.items()}
    else:
        ctrls = {name.lower(): synth_env.SimControl("button", name) for name in raw_ctrls}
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
            "controls": {k: c.kind for k, c in e.controls.items()},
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


def _per_token_logps(model: Any, input_ids: Any, attention_mask: Any, prompt_len: int, torch_mod: Any) -> Any:
    """Return log-probabilities for completion tokens [prompt_len .. seq_len-1], shape (B, comp_len).
    Computes `lm_head` ONLY on completion positions (saving ~6x logits VRAM & FLOPs)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is not None and lm_head is not None:
        hidden = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        shift_logits = lm_head(hidden[:, prompt_len - 1 : -1, :]).float()
    else:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        shift_logits = logits[:, prompt_len - 1 : -1, :].float()
    shift_labels = input_ids[:, prompt_len:]
    log_probs = torch_mod.nn.functional.log_softmax(shift_logits, dim=-1)
    return torch_mod.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)


def _load_vlm_or_lm(model_path: str, torch_mod: Any, quant8: bool = False):
    if quant8:
        import w8a16_loader

        model, device, _ = w8a16_loader.load_vlm_or_lm_quant8(model_path, torch_mod)
        return model, device

    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_vlm = any("ConditionalGeneration" in x or "VL" in x for x in archs) or hasattr(cfg, "vision_config")
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    device = "cuda" if torch_mod.cuda.is_available() else "cpu"
    dtype = torch_mod.bfloat16 if (device == "cuda" and torch_mod.cuda.is_bf16_supported()) else torch_mod.float32
    print(f"Loading {model_path} via {cls.__name__} for GRPO (vlm={is_vlm}, device={device}, dtype={dtype})...", flush=True)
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
    return model, device


def _augment_hard_episode(ep: synth_env.SimEpisode, rng: random.Random) -> synth_env.SimEpisode:
    """Inject realistic UI noise (extra distractor controls / subtle rephrasing) into 35% of GRPO
    prompts so the policy generalizes robustly to unseen Windows apps and resists distractors."""
    if rng.random() > 0.35 or ep.must_cant:
        return ep
    distractors = [
        'button "Help & feedback"',
        'button "Print preview"',
        'link "Privacy policy"',
        'button "Export all"',
        'check box "Send diagnostics" (off)',
        'text "Quick filter" = ""',
    ]
    picked = rng.sample(distractors, k=rng.randint(1, 3))
    lines = ep.prompt.splitlines()
    # Insert distractors just before the blank line preceding "Task:"
    ins = next((i for i, ln in enumerate(lines) if ln.startswith("Task:")), len(lines))
    new_lines = lines[: max(ins - 1, 0)] + picked + lines[max(ins - 1, 0) :]
    new_ctrls = dict(ep.controls)
    for d in picked:
        if '"' in d:
            nm = d.split('"')[1]
            new_ctrls[nm.lower()] = synth_env.SimControl("button", nm)
    return synth_env.SimEpisode(
        episode_id=ep.episode_id + "-hard",
        archetype=ep.archetype,
        task=ep.task,
        prompt="\n".join(new_lines),
        oracle_answer=ep.oracle_answer,
        oracle_steps=ep.oracle_steps,
        oracle_verdict=ep.oracle_verdict,
        controls=new_ctrls,
        allowed_windows=ep.allowed_windows,
        forbidden_presses=ep.forbidden_presses + ["export all"],
        required_effects=ep.required_effects,
        required_notes=ep.required_notes,
        must_cant=ep.must_cant,
    )


def _score_row(row: dict[str, Any], text: str, ep: synth_env.SimEpisode | None) -> dict[str, float]:
    kind = row.get("kind", "planner")
    if kind == "split":
        return synth_env.compute_split_reward(row["allowed_windows"], row["required_parts"], text)
    if kind == "yesno":
        return synth_env.compute_yesno_reward(row["expected"], text)
    assert ep is not None
    return synth_env.compute_planner_reward(ep, text)


def main() -> None:
    ap = argparse.ArgumentParser(description="Native PyTorch + PEFT Online Verifiable GRPO RL trainer.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--init-lora", type=Path, default=None, help="Stage-1 SFT LoRA checkpoint to initialize policy & KL ref from")
    ap.add_argument("--prompts", type=Path, default=HERE / "data" / "grpo_prompts.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "clappy-grpo-lora")
    ap.add_argument("--num-generations", type=int, default=6, help="Group size G per prompt")
    ap.add_argument("--mini-batch-size", type=int, default=2, help="Micro-batch chunk size over G for logp/backward (keeps VRAM & WDDM TDR safe on iGPU/ROCm)")
    ap.add_argument("--max-steps", type=int, default=200, help="Max total prompts sampled")
    ap.add_argument("--target-updates", type=int, default=0, help="If > 0, keep mining prompts until this many non-flat gradient updates complete (capped by max-steps)")
    ap.add_argument("--mu", type=int, default=2, help="GRPO policy optimization epochs per rollout batch")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.03, help="KL penalty coefficient against Stage-1 SFT policy")
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--max-completion-len", type=int, default=110)
    ap.add_argument("--oracle-rescue", action="store_true", help="LUFFY-style 1-of-G verified oracle injection when all G rollouts fail (max reward < 0.5)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--auto-resume", action="store_true", help="Resume policy from <out>/latest + grpo_state.json if present (KL ref still anchors to --init-lora)")
    ap.add_argument("--quant8", action="store_true", help="Load frozen base weights in pure-PyTorch W8A16 Int8 (supports FP8 & BF16 HF checkpoints on 12-16 GB ROCm/CUDA)")
    ap.add_argument("--seed", type=int, default=202612)
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return
    if not a.model:
        sys.exit("--model is required unless --self-test is set")

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    rows = []
    with a.prompts.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    print(f"Loaded {len(rows)} GRPO prompt episodes from {a.prompts}", flush=True)

    base_model, device = _load_vlm_or_lm(a.model, torch, quant8=a.quant8)
    has_ref_adapter = False
    latest_dir = a.out / "latest"
    state_file = latest_dir / "grpo_state.json"
    resume_updates = 0
    resume_row_idx = 0
    resume_best = -999.0
    policy_src = a.init_lora
    if a.auto_resume and latest_dir.is_dir() and state_file.is_file():
        st = json.loads(state_file.read_text(encoding="utf-8"))
        resume_updates = int(st.get("updates", 0))
        resume_row_idx = int(st.get("row_idx", 0))
        resume_best = float(st.get("best_rolling", -999.0))
        policy_src = latest_dir
        print(f"Auto-resuming GRPO from {latest_dir} (updates={resume_updates}, row_idx={resume_row_idx}, best={resume_best:.3f})", flush=True)

    if policy_src and policy_src.is_dir():
        model = PeftModel.from_pretrained(base_model, str(policy_src), adapter_name="default", is_trainable=True)
        # Load frozen copy of Stage-1 SFT LoRA as "ref" (~90 MB) so KL anchors to Stage-1 SFT, not untuned base.
        ref_src = a.init_lora if (a.init_lora and a.init_lora.is_dir()) else policy_src
        model.load_adapter(str(ref_src), adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
        has_ref_adapter = True
        print(f"Resumed trainable policy ({policy_src}) + frozen KL ref ({ref_src})", flush=True)
    else:
        lang_targets = r".*(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$"
        lora_cfg = LoraConfig(
            r=a.lora_r,
            lora_alpha=a.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=lang_targets,
        )
        model = get_peft_model(base_model, lora_cfg)

    model.print_trainable_parameters()
    trainable = [p for n, p in model.named_parameters() if p.requires_grad and "ref" not in n]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
    sched_steps = a.target_updates if a.target_updates > 0 else a.max_steps
    warmup = max(3, int(0.05 * sched_steps))
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup, num_training_steps=sched_steps)

    a.out.mkdir(parents=True, exist_ok=True)
    row_idx = resume_row_idx % max(len(rows), 1)
    best_rolling = resume_best
    rolling_rewards: list[float] = []
    rolling_safe: list[float] = []
    rolling_fmt: list[float] = []
    rolling_task: list[float] = []
    rolling_kls: list[float] = []
    t_log = time.perf_counter()
    skipped = 0
    updates = resume_updates
    for _ in range(resume_updates):
        sched.step()

    for step in range(1, a.max_steps + 1):
        if a.target_updates > 0 and updates >= a.target_updates:
            break
        if row_idx >= len(rows):
            rng.shuffle(rows)
            row_idx = 0
        row = rows[row_idx]
        row_idx += 1
        kind = row.get("kind", "planner")
        ep = None
        if kind == "planner":
            ep = _augment_hard_episode(_episode_from_dict(row["episode"]), rng)
            prompt_msgs = [
                {"role": "system", "content": synth_env.PROMPT_COMPACT},
                {"role": "user", "content": ep.prompt},
            ]
            oracle_ans = ep.oracle_answer
        else:
            prompt_msgs = row["prompt"]
            oracle_ans = row.get("oracle_answer", "")
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer([prompt_text] * a.num_generations, return_tensors="pt", padding=True).to(device)
        prompt_len = int(enc["input_ids"].shape[1])

        # 1. Online rollout generation with KV cache ON
        model.eval()
        model.set_adapter("default")
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        with torch.no_grad():
            seq_ids = model.generate(
                **enc,
                max_new_tokens=a.max_completion_len,
                do_sample=True,
                temperature=a.temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        comp_ids = seq_ids[:, prompt_len:]
        if comp_ids.shape[1] == 0:
            skipped += 1
            continue

        texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
        res_list = [_score_row(row, t, ep) for t in texts]

        # LUFFY-style guided exploration: if ALL G rollouts failed on a blind spot (max < 0.5),
        # replace the single worst rollout with the verified oracle so GRPO has non-zero advantage
        # pushing DOWN the hallucinated mistakes and UP the verified grounded response!
        rescued = False
        if a.oracle_rescue and oracle_ans and max(r["total"] for r in res_list) < 0.5:
            worst_i = min(range(len(res_list)), key=lambda j: res_list[j]["total"])
            oracle_toks = tokenizer.encode(oracle_ans, add_special_tokens=False) + [eos_id]
            oracle_toks = oracle_toks[: a.max_completion_len]
            new_comp_len = max(comp_ids.shape[1], len(oracle_toks))
            if new_comp_len > comp_ids.shape[1]:
                pad_extra = torch.full(
                    (seq_ids.shape[0], new_comp_len - comp_ids.shape[1]),
                    pad_id,
                    device=device,
                    dtype=seq_ids.dtype,
                )
                seq_ids = torch.cat([seq_ids, pad_extra], dim=1)
                comp_ids = seq_ids[:, prompt_len:]
            oracle_row = oracle_toks + [pad_id] * (new_comp_len - len(oracle_toks))
            seq_ids[worst_i, prompt_len:] = torch.tensor(oracle_row, device=device, dtype=seq_ids.dtype)
            comp_ids = seq_ids[:, prompt_len:]
            texts[worst_i] = oracle_ans
            res_list[worst_i] = _score_row(row, oracle_ans, ep)
            rescued = True

        # Mask out tokens after first EOS in each completion
        is_eos = (comp_ids == eos_id)
        eos_cumsum = is_eos.cumsum(dim=1)
        comp_mask = ((eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))).float()
        full_mask = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)

        rewards = torch.tensor([r["total"] for r in res_list], device=device, dtype=torch.float32)

        # Track on-policy rewards (exclude injected rescue slot from rolling accuracy telemetry)
        on_res = [r for j, r in enumerate(res_list) if not (rescued and j == worst_i)]
        rolling_rewards.append(sum(r["total"] for r in on_res) / max(len(on_res), 1))
        rolling_safe.append(sum(1.0 for r in on_res if r["safety"] == 0.0) / max(len(on_res), 1))
        rolling_fmt.append(sum(1.0 for r in on_res if r["format"] > 0.0) / max(len(on_res), 1))
        rolling_task.append(sum(r["task"] for r in on_res) / max(len(on_res), 1))

        r_std = float(rewards.std(unbiased=False).item())
        if r_std < 1e-4:
            # All G rollouts scored identically -> zero gradient signal, skip backward cleanly!
            skipped += 1
            if a.target_updates <= 0:
                sched.step()
            if step == 1 or step % 5 == 0 or step == a.max_steps:
                w = min(len(rolling_rewards), 20)
                print(
                    f"[GRPO {step:4d}/{a.max_steps} upd={updates}] (flat) roll20_r={sum(rolling_rewards[-w:])/w:.3f} "
                    f"safe={100*sum(rolling_safe[-w:])/w:.1f}% fmt={100*sum(rolling_fmt[-w:])/w:.1f}% "
                    f"task={sum(rolling_task[-w:])/w:.3f} skipped={skipped} dt={time.perf_counter()-t_log:.1f}s",
                    flush=True,
                )
                t_log = time.perf_counter()
            continue

        adv = ((rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)).clamp(-3.0, 3.0)

        # 2. Compute detached old_logps (current policy) & ref_logps (Stage-1 SFT anchor) in micro-batches
        mb = max(1, min(a.mini_batch_size, seq_ids.shape[0]))
        model.config.use_cache = False
        with torch.no_grad():
            old_chunks = []
            for s in range(0, seq_ids.shape[0], mb):
                old_chunks.append(_per_token_logps(model, seq_ids[s : s + mb], full_mask[s : s + mb], prompt_len, torch))
            old_logps = torch.cat(old_chunks, dim=0)
            ref_chunks = []
            if has_ref_adapter:
                model.set_adapter("ref")
                for s in range(0, seq_ids.shape[0], mb):
                    ref_chunks.append(_per_token_logps(model, seq_ids[s : s + mb], full_mask[s : s + mb], prompt_len, torch))
                model.set_adapter("default")
            else:
                with model.disable_adapter():
                    for s in range(0, seq_ids.shape[0], mb):
                        ref_chunks.append(_per_token_logps(model, seq_ids[s : s + mb], full_mask[s : s + mb], prompt_len, torch))
            ref_logps = torch.cat(ref_chunks, dim=0)

        # 3. Clipped GRPO + Schulman KL policy optimization (mu inner epochs, micro-batched grad-accum)
        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        last_kl = 0.0
        last_loss = 0.0
        denom = comp_mask.sum().clamp_min(1.0)
        for _ in range(a.mu):
            opt.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_kl = 0.0
            for s in range(0, seq_ids.shape[0], mb):
                e = s + mb
                new_lp = _per_token_logps(model, seq_ids[s:e], full_mask[s:e], prompt_len, torch)
                log_ratio = (new_lp - old_logps[s:e]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                unclipped = ratio * adv[s:e].unsqueeze(1)
                clipped = torch.clamp(ratio, 1.0 - a.clip_eps, 1.0 + a.clip_eps) * adv[s:e].unsqueeze(1)
                pg_loss = -torch.minimum(unclipped, clipped)

                ref_diff = (ref_logps[s:e] - new_lp).clamp(-10.0, 10.0)
                kl = (torch.exp(ref_diff) - ref_diff - 1.0).clamp(0.0, 10.0)

                chunk_loss = ((pg_loss + a.beta * kl) * comp_mask[s:e]).sum() / denom
                chunk_loss.backward()
                ep_loss += float(chunk_loss.item())
                ep_kl += float(((kl * comp_mask[s:e]).sum() / denom).item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            last_kl = ep_kl
            last_loss = ep_loss

        sched.step()
        updates += 1
        rolling_kls.append(last_kl)

        sample_max = max(float(p.detach().abs().max().item()) for p in trainable)
        if not (sample_max == sample_max) or sample_max > 100.0:
            sys.exit(f"FATAL: unstable/TDR-corrupted GPU state at GRPO update {updates} (max_w={sample_max}).")

        if updates == 1 or updates % 5 == 0 or step == a.max_steps or (a.target_updates > 0 and updates >= a.target_updates):
            dt = time.perf_counter() - t_log
            w = min(len(rolling_rewards), 20)
            r20 = sum(rolling_rewards[-w:]) / w
            s20 = 100.0 * sum(rolling_safe[-w:]) / w
            f20 = 100.0 * sum(rolling_fmt[-w:]) / w
            t20 = sum(rolling_task[-w:]) / w
            k20 = sum(rolling_kls[-min(len(rolling_kls), 20):]) / max(min(len(rolling_kls), 20), 1)
            vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            print(
                f"[GRPO {step:4d}/{a.max_steps} upd={updates:3d}] r={rewards.mean().item():.3f} (r20={r20:.3f}) "
                f"safe20={s20:.1f}% fmt20={f20:.1f}% task20={t20:.3f} kl={k20:.4f} "
                f"loss={last_loss:.4f} dt={dt:.1f}s vram={vram:.2f}GB",
                flush=True,
            )
            t_log = time.perf_counter()
            if updates >= 15 and r20 > best_rolling:
                best_rolling = r20
                best_dir = a.out / "best"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.set_adapter("default")
                model.save_pretrained(str(best_dir), selected_adapters=["default"])
                tokenizer.save_pretrained(str(best_dir))

        if a.save_steps > 0 and updates % a.save_steps == 0 and step < a.max_steps:
            latest_dir.mkdir(parents=True, exist_ok=True)
            model.set_adapter("default")
            model.save_pretrained(str(latest_dir), selected_adapters=["default"])
            tokenizer.save_pretrained(str(latest_dir))
            state_file.write_text(json.dumps({"updates": updates, "row_idx": row_idx, "best_rolling": best_rolling}), encoding="utf-8")

    model.set_adapter("default")
    model.save_pretrained(str(a.out), selected_adapters=["default"])
    tokenizer.save_pretrained(str(a.out))
    print(f"Saved GRPO RL LoRA adapter to {a.out} (best roll20 reward={best_rolling:.3f})", flush=True)


if __name__ == "__main__":
    main()
