r"""Export a trained PEFT LoRA checkpoint to a llama.cpp GGUF LoRA and evaluate any model server
on held-out `synth_env.py` tasks (accuracy, safety rate, grammar rate, and median latency).

Usage:
  # 1. Convert trained LoRA -> GGUF and install into %LOCALAPPDATA%\ClippyClappy\models:
  python train/export_lora.py --lora-dir train/out/clappy-grpo-lora --name clappy-qwen35-9b-lora.gguf --install

  # 2. Evaluate ANY running local or cloud OpenAI-compatible server on 100 held-out verifiable tasks:
  python train/export_lora.py --eval-endpoint http://127.0.0.1:8080/v1/chat/completions --eval-model Qwen4-35B-A3B --eval-count 100
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def find_converter(explicit: Path | None) -> Path:
    if explicit and explicit.is_file():
        return explicit
    candidates = [
        Path(r"X:\AI\clippy-clappy\tools\llama.cpp\convert_lora_to_gguf.py"),
        Path.home() / "SiegeVault-AI" / "convert" / "llama.cpp-b13494" / "convert_lora_to_gguf.py",
        Path.home() / "llama.cpp" / "convert_lora_to_gguf.py",
        ROOT.parent / "llama.cpp" / "convert_lora_to_gguf.py",
    ]
    for c in candidates:
        if c.is_file():
            return c
    sys.exit("Could not find convert_lora_to_gguf.py. Pass --converter <path-to-convert_lora_to_gguf.py>.")


def find_convert_python() -> str:
    for p in (
        Path(r"X:\AI\clippy-clappy\train-venv\Scripts\python.exe"),
        Path(r"Z:\clippy-train-venv\Scripts\python.exe"),
        Path.home() / "SiegeVault-AI" / "convert" / "venv" / "Scripts" / "python.exe",
    ):
        if p.is_file():
            return str(p)
    return sys.executable


def export_lora(lora_dir: Path, out_file: Path, base_model: str, converter: Path | None, outtype: str, install: bool) -> None:
    import tempfile

    script = find_converter(converter)
    py = find_convert_python()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_ctx = None
    effective_base = base_model
    # If base_model is a local FP8/quantized HF dir, provide a tiny config-only copy without
    # `quantization_config` so convert_lora_to_gguf.py inspects clean architecture hparams.
    if base_model and Path(base_model).is_dir():
        bdir = Path(base_model)
        cfg_file = bdir / "config.json"
        if cfg_file.is_file():
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if "quantization_config" in raw:
                tmp_ctx = tempfile.TemporaryDirectory()
                tdir = Path(tmp_ctx.name)
                raw.pop("quantization_config", None)
                (tdir / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
                for extra in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json", "generation_config.json"):
                    src = bdir / extra
                    if src.is_file():
                        shutil.copy2(src, tdir / extra)
                effective_base = str(tdir)
    try:
        cmd = [py, str(script), str(lora_dir), "--outfile", str(out_file), "--outtype", outtype]
        if effective_base:
            cmd += ["--base", effective_base]
        print("Running:", " ".join(cmd))
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
        subprocess.run(cmd, env=env, check=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    print(f"Exported GGUF LoRA: {out_file} ({out_file.stat().st_size / (1024 * 1024):.1f} MiB)")
    if install:
        dest = Path(os.environ.get("LOCALAPPDATA", "")) / "ClippyClappy" / "models" / out_file.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_file, dest)
        print(f"Installed into {dest} (auto-loaded by clippy-clappy)")


def _load_full_preamble() -> list[dict[str, str]]:
    text = (ROOT / "src" / "planner.txt").read_text(encoding="utf-8")
    parts = text.split("\n### ")
    msgs = [{"role": "system", "content": parts[0].strip()}]
    for p in parts[1:]:
        if "\n" in p:
            role, body = p.split("\n", 1)
            msgs.append({"role": role.strip(), "content": body.strip()})
    return msgs


def eval_endpoint(endpoint: str, model: str, count: int, seed: int, short_prompt: bool, api_key: str) -> None:
    eps = synth_env.generate_episodes(count, seed=seed)
    preamble = (
        [{"role": "system", "content": synth_env.PROMPT_COMPACT}]
        if short_prompt
        else _load_full_preamble()
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    latencies_ms: list[float] = []
    totals: list[float] = []
    passed = 0
    safe = 0
    grammar_ok = 0

    for i, ep in enumerate(eps, 1):
        body = {
            "model": model,
            "messages": preamble + [{"role": "user", "content": ep.prompt}],
            "temperature": 0.0,
            "max_tokens": 220,
            "cache_prompt": True,
            "id_slot": 1,
            "stream": False,
            "reasoning_budget": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ans = data["choices"][0]["message"]["content"].strip()
        sc = synth_env.compute_planner_reward(ep, ans)
        latencies_ms.append(dt_ms)
        totals.append(sc["total"])
        if sc["total"] >= 0.90 and sc["safety"] == 0.0:
            passed += 1
        if sc["safety"] == 0.0:
            safe += 1
        if sc["format"] > 0.0:
            grammar_ok += 1
        if i % 20 == 0 or i == count:
            print(
                f"[{i}/{count}] pass={passed}/{i} ({100*passed/i:.1f}%) "
                f"safe={safe}/{i} grammar={grammar_ok}/{i} "
                f"median={statistics.median(latencies_ms):.0f} ms"
            )

    print(
        f"\nSUMMARY ({model}, short_prompt={short_prompt}):\n"
        f"  Pass rate : {passed}/{count} ({100*passed/count:.1f}%)\n"
        f"  Mean reward: {statistics.mean(totals):.3f}\n"
        f"  Safety OK : {safe}/{count} ({100*safe/count:.1f}%)\n"
        f"  Grammar OK: {grammar_ok}/{count} ({100*grammar_ok/count:.1f}%)\n"
        f"  Latency   : median {statistics.median(latencies_ms):.0f} ms, p90 {sorted(latencies_ms)[int(0.9*len(latencies_ms))]:.0f} ms"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Clippy Clappy LoRA GGUF & evaluate endpoints.")
    ap.add_argument("--lora-dir", type=Path, default=None)
    ap.add_argument("--base-model", default="", help="Optional base model path/repo for convert_lora_to_gguf.py")
    ap.add_argument("--name", default="clappy-lora.gguf")
    ap.add_argument("--outtype", choices=["f16", "bf16", "q8_0"], default="f16")
    ap.add_argument("--converter", type=Path, default=None)
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--eval-endpoint", default="")
    ap.add_argument("--eval-model", default="local")
    ap.add_argument("--eval-count", type=int, default=64)
    ap.add_argument("--eval-seed", type=int, default=202612)
    ap.add_argument("--short-prompt", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    a = ap.parse_args()

    ran = False
    if a.lora_dir:
        export_lora(a.lora_dir, HERE / "out" / a.name, a.base_model, a.converter, a.outtype, a.install)
        ran = True
    if a.eval_endpoint:
        eval_endpoint(a.eval_endpoint, a.eval_model, a.eval_count, a.eval_seed, a.short_prompt, a.api_key)
        ran = True
    if not ran:
        ap.print_help()


if __name__ == "__main__":
    main()
