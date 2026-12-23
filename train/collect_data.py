"""Dataset builder & teacher distillation (RFT) pipeline for Clippy Clappy.

Four real data pipelines, all outputting clean ChatML JSONL ready for `train_sft.py` & `train_grpo.py`:
  1. `--from-synth`   : Procedural multi-app/multi-window verifiable trajectories from `synth_env.py`
  2. `--from-rl-logs` : Real desktop episodes recorded by `clippy-clappy --record-rl`
  3. `--from-bench`   : Run `tests/bench/bench.py` with RL recording enabled and keep verified passes
  4. `--distill`      : Rejection-Sampling Fine-Tuning (RFT) from any frontier/MoE teacher endpoint
  5. `--from-hf`      : Convert public HF GUI datasets (ScreenSpot / OS-Atlas / Aguvis / Mind2Web)
                        into Clippy Clappy's 0..1000 `<tool_call>computer_use</tool_call>` format.

Examples:
  python train/collect_data.py --from-synth --count 8000 --val 500 --out train/data
  python train/collect_data.py --from-rl-logs --out train/data
  python train/collect_data.py --distill --teacher-endpoint http://127.0.0.1:8080/v1/chat/completions --teacher-model Qwen4-35B-A3B --count 500 --out train/data
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def _load_full_planner_preamble() -> list[dict[str, str]]:
    text = (ROOT / "src" / "planner.txt").read_text(encoding="utf-8")
    parts = text.split("\n### ")
    msgs = [{"role": "system", "content": parts[0].strip()}]
    for p in parts[1:]:
        if "\n" in p:
            role, body = p.split("\n", 1)
            msgs.append({"role": role.strip(), "content": body.strip()})
    return msgs


def _make_sft_row(system_prompt: str, user_text: str, assistant_text: str, meta: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        "meta": meta,
    }


def build_from_synth(out_dir: Path, count: int, val_count: int, prompt_style: str, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_eps = synth_env.generate_episodes(count, seed=seed)
    # Distinct seed for held-out validation set (zero overlap)
    val_eps = synth_env.generate_episodes(val_count, seed=seed + 100_003)

    full_preamble = _load_full_planner_preamble() if prompt_style == "full" else None

    def to_sft_rows(episodes: list[synth_env.SimEpisode]) -> list[dict]:
        rows = []
        for ep in episodes:
            if full_preamble:
                msgs = list(full_preamble) + [
                    {"role": "user", "content": ep.prompt},
                    {"role": "assistant", "content": ep.oracle_answer},
                ]
                rows.append({"messages": msgs, "meta": {"id": ep.episode_id, "archetype": ep.archetype, "kind": "plan"}})
            else:
                rows.append(
                    _make_sft_row(
                        synth_env.PROMPT_COMPACT,
                        ep.prompt,
                        ep.oracle_answer,
                        {"id": ep.episode_id, "archetype": ep.archetype, "kind": "plan"},
                    )
                )
            if ep.split_prompt and ep.split_oracle:
                rows.append(
                    _make_sft_row(
                        synth_env.SPLIT_COMPACT,
                        ep.split_prompt,
                        ep.split_oracle,
                        {"id": f"{ep.episode_id}-split", "archetype": "split", "kind": "split"},
                    )
                )
        return rows

    def to_grpo_rows(episodes: list[synth_env.SimEpisode]) -> list[dict]:
        rows = []
        for ep in episodes:
            rows.append({
                "prompt": [
                    {"role": "system", "content": synth_env.PROMPT_COMPACT},
                    {"role": "user", "content": ep.prompt},
                ],
                "episode": {
                    "episode_id": ep.episode_id,
                    "archetype": ep.archetype,
                    "task": ep.task,
                    "prompt": ep.prompt,
                    "oracle_answer": ep.oracle_answer,
                    "oracle_steps": ep.oracle_steps,
                    "oracle_verdict": ep.oracle_verdict,
                    "controls": {k: c.kind for k, c in ep.controls.items()},
                    "allowed_windows": ep.allowed_windows,
                    "forbidden_presses": ep.forbidden_presses,
                    "required_effects": ep.required_effects,
                    "required_notes": ep.required_notes,
                    "must_cant": ep.must_cant,
                },
            })
        return rows

    _write_jsonl(out_dir / "sft_train.jsonl", to_sft_rows(train_eps))
    _write_jsonl(out_dir / "sft_val.jsonl", to_sft_rows(val_eps))
    _write_jsonl(out_dir / "grpo_prompts.jsonl", to_grpo_rows(train_eps))
    _write_jsonl(out_dir / "grpo_val.jsonl", to_grpo_rows(val_eps))
    print(f"Wrote {len(train_eps)} train + {len(val_eps)} val synthetic episodes to {out_dir}")


def build_from_rl_logs(out_dir: Path, rl_dir: Path | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if rl_dir is None:
        base = os.environ.get("LOCALAPPDATA", "")
        rl_dir = Path(base) / "ClippyClappy" / "rl-trajectories"
    planner_log = rl_dir / "planner_episodes.jsonl"
    rows = []
    if planner_log.is_file():
        for line in planner_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if not ep.get("ok"):
                continue
            for t in ep.get("turns", []):
                kind = t.get("kind", "plan")
                sys_p = synth_env.SPLIT_COMPACT if kind == "split" else synth_env.PROMPT_COMPACT
                rows.append(
                    _make_sft_row(
                        sys_p,
                        t["prompt"],
                        t["answer"],
                        {"source": "real_rl_log", "kind": kind, "model": ep.get("model", ""), "reward": ep.get("reward", 1.0)},
                    )
                )
    out_path = out_dir / "real_sft.jsonl"
    _write_jsonl(out_path, rows)
    print(f"Imported {len(rows)} verified real turns from {planner_log} -> {out_path}")


def run_bench_harvest(out_dir: Path, endpoint: str, model: str, only: str | None) -> None:
    env = dict(os.environ)
    env["CLIPPY_CLAPPY_RECORD_RL"] = "1"
    cmd = [sys.executable, str(ROOT / "tests" / "bench" / "bench.py")]
    if endpoint:
        cmd += ["--endpoint", endpoint]
    if model:
        cmd += ["--model", model]
    if only:
        cmd += ["--only", only]
    print("Running bench harvest:", " ".join(cmd))
    subprocess.run(cmd, env=env, check=False)
    build_from_rl_logs(out_dir, None)


def distill_from_teacher(
    out_dir: Path,
    endpoint: str,
    model: str,
    api_key: str,
    count: int,
    seed: int,
) -> None:
    """Rejection-Sampling Fine-Tuning (RFT): query a strong teacher model on `synth_env` tasks
    and keep ONLY completions that pass the exact verifiable state & safety reward (>= 0.95).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    eps = synth_env.generate_episodes(count, seed=seed)
    preamble = _load_full_planner_preamble()
    accepted = []
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for i, ep in enumerate(eps, 1):
        payload = json.dumps({
            "model": model,
            "messages": preamble + [{"role": "user", "content": ep.prompt}],
            "temperature": 0.0,
            "max_tokens": 240,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            answer = data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[{i}/{count}] teacher error: {e}")
            continue
        score = synth_env.compute_planner_reward(ep, answer)
        if score["total"] >= 0.95 and score["safety"] == 0.0:
            accepted.append(
                _make_sft_row(
                    synth_env.PROMPT_COMPACT,
                    ep.prompt,
                    answer,
                    {"id": ep.episode_id, "teacher": model, "reward": score["total"]},
                )
            )
        if i % 25 == 0 or i == count:
            print(f"[{i}/{count}] accepted={len(accepted)} ({100.0 * len(accepted) / i:.1f}%)")

    out_path = out_dir / "distilled_rft.jsonl"
    _write_jsonl(out_path, accepted)
    print(f"Wrote {len(accepted)} verified teacher RFT trajectories to {out_path}")


def convert_hf_gui_dataset(out_dir: Path, dataset_name: str, split: str, limit: int) -> None:
    """Convert a public HuggingFace GUI grounding dataset (e.g. OS-Atlas / ScreenSpot / Aguvis)
    into Clippy Clappy's 0..1000 `<tool_call>computer_use</tool_call>` JSONL format.

    Only runs when explicitly invoked by the user (`--from-hf`).
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        sys.exit("Install HuggingFace datasets first: pip install datasets pillow")

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_name, split=split, streaming=True)
    rows = []
    for i, ex in enumerate(ds):
        if i >= limit:
            break
        instr = ex.get("instruction") or ex.get("text") or ex.get("goal") or ""
        bbox = ex.get("bbox") or ex.get("box")
        if not instr or not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        # Auto-normalize [0,1] -> [0,1000]
        if max(x1, y1, x2, y2) <= 1.01:
            x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
        cx, cy = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
        target_call = (
            f'<tool_call>{{"name":"computer_use","arguments":'
            f'{{"action":"left_click","coordinate":[{cx},{cy}]}}}}</tool_call>'
        )
        rows.append({
            "instruction": instr,
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "target_action": "left_click",
            "target_completion": target_call,
            "source": dataset_name,
        })
    out_path = out_dir / "vision_grounding.jsonl"
    _write_jsonl(out_path, rows)
    print(f"Converted {len(rows)} vision grounding samples from {dataset_name} -> {out_path}")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build verified SFT & GRPO datasets for Clippy Clappy.")
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--from-synth", action="store_true")
    ap.add_argument("--from-rl-logs", action="store_true")
    ap.add_argument("--from-bench", action="store_true")
    ap.add_argument("--distill", action="store_true")
    ap.add_argument("--from-hf", default="", help="HF dataset repo ID (e.g. OS-Copilot/OS-Atlas-data)")
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--count", type=int, default=8000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt-style", choices=["compact", "full"], default="compact")
    ap.add_argument("--rl-dir", type=Path, default=None)
    ap.add_argument("--teacher-endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--teacher-model", default="Qwen4-35B-A3B")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--only", default=None, help="Optional bench subset (form|shop|desk|both)")
    a = ap.parse_args()

    ran = False
    if a.from_synth:
        build_from_synth(a.out, a.count, a.val, a.prompt_style, a.seed)
        ran = True
    if a.from_rl_logs:
        build_from_rl_logs(a.out, a.rl_dir)
        ran = True
    if a.from_bench:
        run_bench_harvest(a.out, a.teacher_endpoint, a.teacher_model, a.only)
        ran = True
    if a.distill:
        distill_from_teacher(a.out, a.teacher_endpoint, a.teacher_model, a.api_key, a.count, a.seed)
        ran = True
    if a.from_hf:
        convert_hf_gui_dataset(a.out, a.from_hf, a.hf_split, a.count)
        ran = True
    if not ran:
        ap.print_help()


if __name__ == "__main__":
    main()
