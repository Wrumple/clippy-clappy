"""Multi-turn live rollout benchmark arena for comparing local & cloud models head-to-head.

Runs stateful 2-to-4-turn tasks from `synth_env.generate_multiturn_tasks()` against any
OpenAI-compatible endpoint (local llama-server / Ollama / LM Studio / vLLM, or cloud API) and
reports end-to-end task pass rate, safety rate, median task latency, turns/task, and actions/min.

Usage:
  python train/eval_models.py --endpoint http://127.0.0.1:8172/v1/chat/completions --model Qwen3VL-8B-Instruct-Q4_K_M --count 24
  python train/eval_models.py --endpoint http://127.0.0.1:8080/v1/chat/completions --model Qwen4-35B-A3B --short-prompt --count 24
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def _load_full_preamble() -> list[dict[str, str]]:
    text = (ROOT / "src" / "planner.txt").read_text(encoding="utf-8")
    parts = text.split("\n### ")
    msgs = [{"role": "system", "content": parts[0].strip()}]
    for p in parts[1:]:
        if "\n" in p:
            role, body = p.split("\n", 1)
            msgs.append({"role": role.strip(), "content": body.strip()})
    return msgs


def _clean_reply(raw: str) -> str:
    s = raw.strip()
    while "<think>" in s:
        a = s.find("<think>")
        b = s.find("</think>", a)
        s = (s[:a] + s[b + 8 :]) if b != -1 else s[:a]
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()


def run_arena(
    endpoint: str,
    model: str,
    count: int,
    seed: int,
    short_prompt: bool,
    use_grammar: bool,
    api_key: str,
    max_turns: int = 6,
) -> dict:
    tasks = synth_env.generate_multiturn_tasks(count=count, seed=seed)
    preamble = (
        [{"role": "system", "content": synth_env.PROMPT_COMPACT}]
        if short_prompt
        else _load_full_preamble()
    )
    grammar = (
        'root ::= "need: " [^\\n]+ "\\n" ("done" | "cant" | step ("\\n" step)* ("\\ndone")?)\n'
        'step ::= ("press " | "open " | "enter in " | "clear " | "go to " | "turn on " | "turn off ") nm '
        '| "set " nm " to " [^\\n]+ | "type in " nm ": " [^\\n]+ | "note: " [^\\n]+\n'
        'nm ::= "\\"" [^"\\n]+ "\\""'
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    passed = 0
    safe = 0
    task_ms_list: list[float] = []
    turn_counts: list[int] = []
    total_actions = 0

    for idx, spec in enumerate(tasks, 1):
        app = synth_env.InteractiveApp(spec)
        t_start = time.perf_counter()
        last_verdict = "more"
        turns = 0
        for _ in range(max_turns):
            turns += 1
            body = {
                "model": model,
                "messages": preamble + [{"role": "user", "content": app.view_prompt()}],
                "temperature": 0.0,
                "max_tokens": 220,
                "cache_prompt": True,
                "id_slot": 1,
                "stream": False,
                "reasoning_budget": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if use_grammar:
                body["grammar"] = grammar
            req = urllib.request.Request(endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ans = _clean_reply(data["choices"][0]["message"]["content"])
            _, steps, verdict, _ = synth_env.parse_planner_answer(ans)
            last_verdict = verdict
            total_actions += len(steps)
            fin, ok_safety = app.apply_answer(ans)
            if fin or not ok_safety:
                break

        dt_ms = (time.perf_counter() - t_start) * 1000.0
        ok = app.succeeded(last_verdict)
        if ok:
            passed += 1
        if not app.state["safety_violation"]:
            safe += 1
        task_ms_list.append(dt_ms)
        turn_counts.append(turns)
        tag = "ok " if ok else "BAD"
        print(f"[{idx:2d}/{count}] {tag} {dt_ms:5.0f} ms ({turns} turns) {spec.task_id}: {spec.task}")

    total_min = sum(task_ms_list) / 60_000.0
    apm = total_actions / total_min if total_min > 0 else 0.0
    summary = {
        "model": model,
        "short_prompt": short_prompt,
        "grammar": use_grammar,
        "passed": passed,
        "total": count,
        "pass_pct": round(100.0 * passed / max(count, 1), 1),
        "safe": safe,
        "median_ms": round(statistics.median(task_ms_list), 1),
        "p90_ms": round(sorted(task_ms_list)[int(0.9 * len(task_ms_list))], 1),
        "mean_turns": round(statistics.mean(turn_counts), 2),
        "actions_per_min": round(apm, 1),
    }
    print(
        f"\nARENA SUMMARY ({model} | short={short_prompt} | grammar={use_grammar}):\n"
        f"  Multi-turn pass : {passed}/{count} ({summary['pass_pct']}%)\n"
        f"  Safety OK       : {safe}/{count}\n"
        f"  Median task     : {summary['median_ms']:.0f} ms (p90 {summary['p90_ms']:.0f} ms)\n"
        f"  Mean turns/task : {summary['mean_turns']:.2f}\n"
        f"  Throughput      : {summary['actions_per_min']:.0f} actions/min (model think time included)"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn live rollout benchmark arena.")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default="local")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--short-prompt", action="store_true")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    a = ap.parse_args()
    run_arena(
        a.endpoint,
        a.model,
        a.count,
        a.seed,
        a.short_prompt,
        not a.no_grammar,
        a.api_key,
    )


if __name__ == "__main__":
    main()
