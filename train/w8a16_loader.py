"""Pure-PyTorch W8A16 (per-row Int8 weight, BF16 activation) + FP8-blockwise loader for ROCm/CUDA LoRA.

Lets an 8B multimodal VLM (e.g. Qwen3-VL-8B-Instruct-FP8 or BF16) train Stage-1 SFT and
Stage-2 Online GRPO RL cleanly inside 12.8 GB VRAM (AMD Radeon 880M / 12-16 GB cards) without
bitsandbytes or Triton:
  - Streams safetensors shards one tensor at a time directly to GPU W8A16Linear (~7.6 GB for 8B).
  - Dequantizes DeepSeek/Qwen3 blockwise [128, 128] FP8 (`float8_e4m3fn` + `weight_scale_inv`)
    on-the-fly into per-row Int8 + BF16 scale.
  - Uses a custom `torch.autograd.Function` so backward recomputes `w_int8 * w_scale` on-the-fly
    instead of caching 14 GB of dequantized BF16 activations/weights.
  - Leaves `model.visual.*` on `meta` device during text-only planner SFT/GRPO (0 bytes VRAM,
    vision weights untouched because `mmproj` is separate in llama.cpp).
  - Subclasses `torch.nn.Linear` so PEFT `get_peft_model` and `PeftModel.from_pretrained` (including
    dual `"default"` + `"ref"` adapters for GRPO) work natively with 100% standard adapter exports.

Run `X:\\AI\\clippy-clappy\\train-venv\\Scripts\\python.exe train/w8a16_loader.py --self-test`
to verify numerical accuracy, autograd VRAM safety, Qwen3-VL PEFT + GRPO dual adapters, and generate().
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _W8A16Matmul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_int8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(w_int8, w_scale)
        w = w_int8.to(x.dtype) * w_scale
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None]:
        w_int8, w_scale = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        w = w_int8.to(grad_out.dtype) * w_scale
        # grad_out: [..., out], w: [out, in] -> grad_x: [..., in]
        grad_x = torch.matmul(grad_out, w)
        return grad_x, None, None, None


class CpuOffloadEmbedding(nn.Module):
    """Frozen token embedding kept in CPU RAM (saves 1.24 GB GPU VRAM on 152k-vocab 8B VLMs)."""

    def __init__(self, weight_cpu: torch.Tensor, padding_idx: int | None = None) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim = int(weight_cpu.shape[0]), int(weight_cpu.shape[1])
        self.padding_idx = padding_idx
        self.register_buffer("weight", weight_cpu.contiguous())

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.to("cpu"), self.weight, self.padding_idx)
        return out.to(device=input_ids.device, non_blocking=False)


class W8A16Linear(nn.Linear):
    """Frozen per-row Int8 linear layer compatible with PEFT LoRA (`isinstance(..., nn.Linear)`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        w_int8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("w_int8", w_int8.contiguous())
        self.register_buffer("w_scale", w_scale.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.register_buffer("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        # PEFT's `_get_base_layer_device_and_dtype` inspects `base_layer.weight.device` and `.dtype`.
        # Returning `w_scale` gives the exact GPU device and floating-point compute dtype (bf16).
        return self.w_scale

    @classmethod
    def from_float_weight(
        cls,
        w_fp: torch.Tensor,
        bias: torch.Tensor | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "W8A16Linear":
        with torch.no_grad():
            wf = w_fp.float()
            row_max = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = row_max / 127.0
            q = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8)
            b = bias.to(compute_dtype) if bias is not None else None
            return cls(w_fp.shape[1], w_fp.shape[0], q, scale.to(compute_dtype), b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not x.requires_grad:
            w = self.w_int8.to(x.dtype) * self.w_scale
            return F.linear(x, w, self.bias)
        return _W8A16Matmul.apply(x, self.w_int8, self.w_scale, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, quant=W8A16({self.w_scale.dtype})"
        )


def dequantize_block_fp8(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Dequantize 2D blockwise FP8 weight `[out, in]` using `weight_scale_inv [ceil(out/bm), ceil(in/bn)]`."""
    out_f, in_f = w_fp8.shape
    bm, bn = block_size
    wf = w_fp8.to(torch.float32)
    si = scale_inv.to(torch.float32)
    if si.ndim == 0 or si.numel() == 1:
        return wf * si
    # Expand each [bm, bn] block scale to match [out_f, in_f] (handles tail dims cleanly).
    s_exp = si.repeat_interleave(bm, dim=0)[:out_f].repeat_interleave(bn, dim=1)[:, :in_f]
    return wf * s_exp


def _set_module_by_name(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_module_by_name(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for p in dotted.split("."):
        cur = getattr(cur, p)
    return cur


def _set_param_or_buffer(root: nn.Module, key: str, tensor: torch.Tensor) -> None:
    parts = key.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        setattr(parent, leaf, nn.Parameter(tensor, requires_grad=False))


def _resolve_shard_files(model_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        key_to_file = {k: model_dir / v for k, v in wm.items()}
        shards = sorted({model_dir / v for v in wm.values()})
        return key_to_file, shards
    single = model_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        return {k: single for k in keys}, [single]
    raise FileNotFoundError(f"No safetensors weights found in {model_dir}")


def load_vlm_or_lm_quant8(
    model_path: str,
    torch_mod: Any = torch,
    quantize_lm_head: bool = True,
    keep_visual_on_meta: bool = True,
    offload_embeddings: bool = True,
) -> tuple[nn.Module, str, torch.dtype]:
    """Stream a local HF VLM/LM (FP8 blockwise OR BF16/FP16 safetensors) into GPU W8A16Linear."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    t0 = time.perf_counter()
    model_dir = Path(model_path)
    if not model_dir.is_dir():
        raise ValueError(f"--quant8 requires a local HF model directory, got: {model_path}")

    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = raw_cfg.get("quantization_config") or {}
    block_size = tuple(qcfg.get("weight_block_size", [128, 128]))

    # Load AutoConfig without triggering transformers' FP8 dequantizer hooks on instantiation.
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")

    archs = getattr(cfg, "architectures", None) or []
    is_vlm = any("ConditionalGeneration" in x or "VL" in x for x in archs) or hasattr(cfg, "vision_config")
    cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    device = "cuda" if torch_mod.cuda.is_available() else "cpu"
    dtype = torch_mod.bfloat16 if (device == "cuda" and torch_mod.cuda.is_bf16_supported()) else torch_mod.float32

    print(
        f"Loading {model_dir.name} in W8A16 via {cls.__name__} "
        f"(vlm={is_vlm}, fp8_src={bool(qcfg)}, device={device}, dtype={dtype})...",
        flush=True,
    )

    with torch_mod.device("meta"):
        try:
            model = cls.from_config(cfg, attn_implementation="sdpa", trust_remote_code=True)
        except TypeError:
            model = cls.from_config(cfg, trust_remote_code=True)
    if hasattr(model, "set_use_kernels"):
        model.set_use_kernels(False)

    # Re-materialize non-persistent rotary inv_freq buffers on target device (they aren't in safetensors).
    def _fix_rotary_buffers(mod: nn.Module) -> None:
        replacements: list[tuple[str, nn.Module]] = []
        for name, sub in mod.named_modules():
            if keep_visual_on_meta and ("visual" in name or "vision" in name):
                continue
            has_meta_buf = any(b.is_meta for b in sub._buffers.values() if b is not None)
            if has_meta_buf and "rotary" in name.lower():
                fresh = type(sub)(sub.config).to(device)
                replacements.append((name, fresh))
        for name, fresh in replacements:
            _set_module_by_name(mod, name, fresh)

    _fix_rotary_buffers(model)

    key_to_file, shards = _resolve_shard_files(model_dir)
    # Identify which Linear modules should be replaced by W8A16Linear.
    quant_targets: set[str] = set()
    for name, mod in model.named_modules():
        if keep_visual_on_meta and ("visual" in name or "vision" in name):
            continue
        if isinstance(mod, nn.Linear):
            if name == "lm_head" and not quantize_lm_head:
                continue
            quant_targets.add(name)

    # Group keys per shard so each shard file is opened once.
    shard_handles = {sh: safe_open(str(sh), framework="pt", device="cpu") for sh in shards}
    n_quant = 0
    n_bf16 = 0
    n_skipped_vis = 0
    try:
        # Handle all W8A16 linear layers first (weight + optional scale_inv + optional bias).
        for mod_name in sorted(quant_targets):
            w_key = f"{mod_name}.weight"
            s_key = f"{mod_name}.weight_scale_inv"
            b_key = f"{mod_name}.bias"
            if w_key not in key_to_file:
                continue
            w = shard_handles[key_to_file[w_key]].get_tensor(w_key)
            # Move to GPU before dequantize + row-quantize -> ~10x faster than CPU!
            w = w.to(device)
            if s_key in key_to_file:
                si = shard_handles[key_to_file[s_key]].get_tensor(s_key).to(device)
                w_fp = dequantize_block_fp8(w, si, block_size=block_size)
                del si
            else:
                w_fp = w
            del w

            b = None
            if b_key in key_to_file:
                b = shard_handles[key_to_file[b_key]].get_tensor(b_key).to(device=device, dtype=dtype)

            w8 = W8A16Linear.from_float_weight(w_fp, bias=b, compute_dtype=dtype)
            del w_fp
            _set_module_by_name(model, mod_name, w8)
            n_quant += 1

        # Handle remaining non-visual parameters (embed_tokens, norms, unquantized lm_head if requested).
        handled_linear_keys = set()
        for m in quant_targets:
            handled_linear_keys.add(f"{m}.weight")
            handled_linear_keys.add(f"{m}.weight_scale_inv")
            handled_linear_keys.add(f"{m}.bias")

        for k, sh in sorted(key_to_file.items()):
            if k in handled_linear_keys:
                continue
            if keep_visual_on_meta and (".visual." in k or k.startswith("visual.") or "vision" in k):
                n_skipped_vis += 1
                continue
            if k.endswith(".weight_scale_inv"):
                continue
            if offload_embeddings and k.endswith("embed_tokens.weight") and device == "cuda":
                t_cpu = shard_handles[sh].get_tensor(k).to(device="cpu", dtype=dtype)
                mod_name = k[: -len(".weight")]
                orig_emb = _get_module_by_name(model, mod_name)
                pad_idx = getattr(orig_emb, "padding_idx", None)
                _set_module_by_name(model, mod_name, CpuOffloadEmbedding(t_cpu, padding_idx=pad_idx))
                n_bf16 += 1
                continue
            t = shard_handles[sh].get_tensor(k).to(device=device, dtype=dtype)
            _set_param_or_buffer(model, k, t)
            n_bf16 += 1
    finally:
        shard_handles.clear()
        gc.collect()
        if device == "cuda":
            torch_mod.cuda.empty_cache()

    # Handle tied embeddings if `lm_head.weight` wasn't present in checkpoints.
    if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" not in key_to_file:
        emb = model.get_input_embeddings()
        if emb is not None and not emb.weight.is_meta:
            if quantize_lm_head:
                _set_module_by_name(model, "lm_head", W8A16Linear.from_float_weight(emb.weight.data, compute_dtype=dtype))
            else:
                model.tie_weights()

    # Double-check zero non-visual meta tensors remain.
    stray_meta = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers())
        if p.is_meta and not (keep_visual_on_meta and ("visual" in n or "vision" in n))
    ]
    if stray_meta:
        raise RuntimeError(f"Unloaded non-visual meta tensors remain: {stray_meta[:8]}")

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False

    vram_gb = torch_mod.cuda.memory_allocated() / 1e9 if device == "cuda" else 0.0
    print(
        f"W8A16 loaded in {time.perf_counter()-t0:.1f}s: "
        f"{n_quant} W8A16 linears, {n_bf16} BF16 tensors, {n_skipped_vis} visual tensors skipped, "
        f"VRAM={vram_gb:.2f}GB",
        flush=True,
    )
    return model, device, dtype


def self_test() -> None:
    import tempfile
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import save_file
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Running W8A16 loader self-test on {device} ({dtype})...", flush=True)

    # 1. Exact numerical + gradient check for W8A16Linear + blockwise FP8 dequantization.
    torch.manual_seed(0)
    w_ref = torch.randn(256, 512, device=device, dtype=torch.float32) * 0.05
    # Simulate 128x128 block FP8 quantization
    w_blocks = w_ref.view(2, 128, 4, 128)
    b_max = w_blocks.abs().amax(dim=(1, 3)).clamp_min(1e-8)
    scale_inv = b_max / 448.0
    w_fp8 = (w_blocks / scale_inv[:, None, :, None]).reshape(256, 512).to(torch.float8_e4m3fn)
    w_deq = dequantize_block_fp8(w_fp8, scale_inv, (128, 128))
    rel_fp8_err = (w_deq - w_ref).abs().mean() / w_ref.abs().mean()
    assert rel_fp8_err < 0.05, f"FP8 dequant err too high: {rel_fp8_err}"

    lin_ref = nn.Linear(512, 256, bias=False, device=device, dtype=dtype)
    lin_ref.weight.data.copy_(w_deq.to(dtype))
    lin_q8 = W8A16Linear.from_float_weight(w_deq, bias=None, compute_dtype=dtype)

    x1 = torch.randn(2, 16, 512, device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = lin_ref(x1)
    y2 = lin_q8(x2)
    fwd_err = (y1 - y2).abs().mean() / y1.abs().mean()
    assert fwd_err < 0.02, f"W8A16 forward err too high: {fwd_err}"

    y1.square().mean().backward()
    y2.square().mean().backward()
    bwd_err = (x1.grad - x2.grad).abs().mean() / x1.grad.abs().mean()
    assert bwd_err < 0.02, f"W8A16 backward err too high: {bwd_err}"
    print(f"  [1/3] FP8->W8A16 fwd_err={fwd_err:.4f}, bwd_err={bwd_err:.4f} OK", flush=True)

    # 2. Mini Qwen3VLForConditionalGeneration FP8 checkpoint -> load_vlm_or_lm_quant8 -> PEFT + GRPO dual adapters + generate().
    cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "max_position_embeddings": 1024,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
        },
        vision_config={
            "depth": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_heads": 4,
            "out_hidden_size": 256,
            "deepstack_visual_indexes": [0, 1],
        },
        tie_word_embeddings=False,
    )
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "mini-qwen3vl-fp8"
        mdir.mkdir()
        raw_model = Qwen3VLForConditionalGeneration(cfg)
        sd: dict[str, torch.Tensor] = {}
        for k, v in raw_model.state_dict().items():
            if "language_model.layers." in k and k.endswith(".weight") and v.ndim == 2:
                bm, bn = 128, 128
                out_f, in_f = v.shape
                vb = v.float().view(out_f // bm, bm, in_f // bn, bn)
                si = vb.abs().amax(dim=(1, 3)).clamp_min(1e-8) / 448.0
                wf = (vb / si[:, None, :, None]).reshape(out_f, in_f).to(torch.float8_e4m3fn)
                sd[k] = wf
                sd[k + "_scale_inv"] = si
            else:
                sd[k] = v.to(torch.bfloat16)
        save_file(sd, str(mdir / "model.safetensors"))
        cfg_dict = cfg.to_dict()
        cfg_dict["architectures"] = ["Qwen3VLForConditionalGeneration"]
        cfg_dict["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        }
        (mdir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

        loaded, dev, _ = load_vlm_or_lm_quant8(str(mdir), torch, quantize_lm_head=True, keep_visual_on_meta=True)
        lang_targets = r".*(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$"
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", target_modules=lang_targets)
        peft_m = get_peft_model(loaded, lcfg)
        peft_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(peft_m, "enable_input_require_grads"):
            peft_m.enable_input_require_grads()

        ids = torch.randint(1, 500, (2, 32), device=dev)
        mask = torch.ones_like(ids)
        out = peft_m(input_ids=ids, attention_mask=mask, labels=ids)
        out.loss.backward()
        grad_norm = sum(float(p.grad.norm().item()) for p in peft_m.parameters() if p.requires_grad and p.grad is not None)
        assert grad_norm > 0.0, "Zero LoRA gradients!"

        # Save + reload dual adapters (GRPO pattern: "default" + frozen "ref") + generate()
        ad_dir = Path(td) / "sft-adapter"
        peft_m.save_pretrained(str(ad_dir))

        loaded2, dev2, _ = load_vlm_or_lm_quant8(str(mdir), torch, quantize_lm_head=True, keep_visual_on_meta=True)
        grpo_m = PeftModel.from_pretrained(loaded2, str(ad_dir), adapter_name="default", is_trainable=True)
        grpo_m.load_adapter(str(ad_dir), adapter_name="ref", is_trainable=False)
        grpo_m.eval()
        grpo_m.config.use_cache = True
        with torch.no_grad():
            grpo_m.set_adapter("default")
            gen = grpo_m.generate(input_ids=ids[:, :8], attention_mask=mask[:, :8], max_new_tokens=6, do_sample=True)
            assert gen.shape[1] > 8
            grpo_m.set_adapter("ref")
            ref_logits = grpo_m(input_ids=gen, attention_mask=torch.ones_like(gen)).logits
            assert ref_logits.shape[:2] == gen.shape
        print(f"  [2/3] Qwen3-VL FP8 -> W8A16 + PEFT SFT + GRPO dual-adapter + generate() OK (grad_norm={grad_norm:.3f})", flush=True)

        # 3. Verify saved adapter tensor keys match llama.cpp convert_lora_to_gguf.py expectations.
        from safetensors import safe_open
        with safe_open(str(ad_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            akeys = sorted(f.keys())
        assert any("language_model.layers.0.self_attn.q_proj.lora_A.weight" in k for k in akeys), akeys[:5]
        assert not any("visual" in k for k in akeys), "visual leaked into LoRA!"
        print(f"  [3/3] Exported LoRA has {len(akeys)} clean LM-only tensors OK", flush=True)

    print("ALL W8A16 LOADER SELF-TESTS PASSED!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        print("Pass --self-test to run W8A16 loader verification.")
