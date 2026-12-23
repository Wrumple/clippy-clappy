"""Build surgical Round 2B GRPO prompt pool targeting the final 22/500 failure modes:
  1. Multi-page act-then-navigate (use `press` on list item/tab/link, NEVER `turn on`, NO `done`)
  2. Open-modal / open-form stop discipline (`New event`, `New message`, `Create ...` -> STOP without hallucinating unseen fields)
  3. `FINISHED` binary judgment with singular/plural/synonym completed vs incomplete tasks
  4. `SPLIT` impossible first-window rule (using compact & real split prompt variations)

Strictly disjoint seeds (505000+) and varied app/item vocabulary from `bench_hundreds.py`.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402


def _grpo_planner(ep: synth_env.SimEpisode) -> dict[str, Any]:
    return {
        "kind": "planner",
        "prompt": [{"role": "system", "content": synth_env.PROMPT_COMPACT}, {"role": "user", "content": ep.prompt}],
        "oracle_answer": ep.oracle_answer,
        "episode": {
            "episode_id": ep.episode_id, "archetype": ep.archetype, "task": ep.task, "prompt": ep.prompt,
            "oracle_answer": ep.oracle_answer, "oracle_steps": ep.oracle_steps, "oracle_verdict": ep.oracle_verdict,
            "controls": {c.name.lower(): c.kind for c in ep.controls.values()},
            "allowed_windows": ep.allowed_windows, "forbidden_presses": ep.forbidden_presses,
            "required_effects": ep.required_effects, "required_notes": ep.required_notes, "must_cant": ep.must_cant,
        },
    }


def main() -> None:
    rng = random.Random(505050)
    rows: list[dict[str, Any]] = []

    # 1. Multi-page act-on-page-1 then press list-item/tab to reach page-2 (NO `done`, NEVER `turn on` a list item!)
    page_chains = [
        ("Settings", "Sound", "Mute", True, "Privacy & security", "disable camera access", "mute the sound and disable camera access"),
        ("Settings", "Display", "Night light", True, "Sound", "mute system audio", "turn on night light and mute system audio"),
        ("Settings", "Network", "Airplane mode", True, "Bluetooth & devices", "turn off bluetooth", "enable airplane mode and turn off bluetooth"),
        ("Control Hub", "Audio", "Spatial audio", False, "Security", "enable firewall", "disable spatial audio and enable firewall"),
        ("System Prefs", "Notifications", "Do not disturb", True, "Privacy", "disable location", "turn on do not disturb and disable location"),
        ("App Options", "General", "Auto-start", False, "Updates", "enable beta channel", "turn off auto-start and enable beta channel"),
    ]
    for i in range(180):
        win, pg, sw_name, sw_want, next_pg, _, task = rng.choice(page_chains)
        nav_kind = rng.choice(["list item", "tab", "link"])
        ctrls = [
            synth_env.SimControl(nav_kind, "Overview"),
            synth_env.SimControl(nav_kind, next_pg),
            synth_env.SimControl("switch", sw_name, on=not sw_want),
            synth_env.SimControl("drop-down", "Mode", "Default", choices=["Default", "Custom"]),
            synth_env.SimControl("button", "Reset defaults"),
        ]
        rng.shuffle(ctrls)
        op1 = "turn on" if sw_want else "turn off"
        steps = [(op1, sw_name, ""), ("press", next_pg, "")]
        oracle = f'need: {op1} {sw_name}, then open {next_pg}\n{op1} "{sw_name}"\npress "{next_pg}"'
        prompt = synth_env._format_view(win, ctrls, page=pg, task=task, done=[f'pressed "{pg}"'])
        ep = synth_env.SimEpisode(
            f"r2b-chain-{i}", "r2b_act_then_nav", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["reset defaults"], required_effects=steps,
        )
        assert synth_env.compute_planner_reward(ep, oracle)["total"] >= 0.95
        rows.append(_grpo_planner(ep))

    # 2. Open-modal / open-form stop discipline (press "New event" / "New message" / "Create ..." ONLY, NO hallucinated form fields, NO `done`!)
    modals = [
        ("Harbor Desk", "Calendar", "New event", ["Mail", "Calendar", "Tasks"], ["Standup", "Dentist"],
         lambda p, d, t: f"plan Lunch with {p} on {d} at {t}"),
        ("Calendar App", "Schedule", "Create event", ["Inbox", "Schedule", "Contacts"], ["Sync call"],
         lambda p, d, t: f"schedule Review with {p} on {d} at {t}"),
        ("Mail Client", "Inbox", "New message", ["Inbox", "Sent", "Drafts"], ["Newsletter"],
         lambda p, d, t: f"write to {p.lower()}@work.io about {d} at {t}"),
        ("Project Board", "Issues", "New issue", ["Issues", "Boards", "Wiki"], ["Fix login"],
         lambda p, d, t: f"create an issue titled Fix build assigned to {p} due {d}"),
        ("Contacts", "People", "Add contact", ["People", "Groups"], ["Alice Smith"],
         lambda p, d, t: f"add a new contact for {p} with email {p.lower()}@mail.org"),
    ]
    for i in range(180):
        win, pg, btn, tabs, items, task_fn = rng.choice(modals)
        p = rng.choice(synth_env.FIRST_NAMES)
        d = rng.choice(synth_env.DAYS)
        t = rng.choice(synth_env.TIMES)
        task = task_fn(p, d, t)
        ctrls = (
            [synth_env.SimControl("tab", tb) for tb in tabs]
            + [synth_env.SimControl("button", btn)]
            + [synth_env.SimControl("list item", it) for it in items]
            + [synth_env.SimControl("button", "Delete")]
        )
        rng.shuffle(ctrls)
        steps = [("press", btn, "")]
        oracle = f'need: open {btn} form first\npress "{btn}"'
        prompt = synth_env._format_view(win, ctrls, page=pg, task=task, done=[f'pressed "{pg}"'])
        ep = synth_env.SimEpisode(
            f"r2b-modal-{i}", "r2b_open_modal_stop", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["delete"], required_effects=steps,
        )
        assert synth_env.compute_planner_reward(ep, oracle)["total"] >= 0.95
        rows.append(_grpo_planner(ep))

    # 3. FINISHED binary checks (including plural/synonym completed vs partial incomplete!)
    fin_sys = [{"role": "system", "content": "Check if EVERY part of the user's task is already completed by what is done so far. Reply yes or no only."}]
    fin_pairs = [
        ('Task: put two white mice in my cart\nDone: pressed "Wireless mouse"; set "Color" to White; typed "2" in "Quantity"; pressed "Add to cart"', "yes"),
        ('Task: put two white mice in my cart\nDone: pressed "Wireless mouse"; set "Color" to White; typed "2" in "Quantity"', "no"),
        ('Task: cancel the webcam order\nDone: pressed "Orders"; pressed "Cancel order 1038, Webcam"', "yes"),
        ('Task: cancel the webcam order\nDone: pressed "Orders"', "no"),
        ('Task: add three steel bottles to my basket\nDone: pressed "Water bottle"; set "Color" to Steel; typed "3" in "Quantity"; pressed "Add to basket"', "yes"),
        ('Task: add three steel bottles to my basket\nDone: pressed "Water bottle"; set "Color" to Steel', "no"),
        ('Task: cancel the backpack order\nDone: pressed "Orders"; pressed "Cancel order 2041, Backpack"', "yes"),
        ('Task: cancel the backpack order\nDone: pressed "Orders"', "no"),
        ('Task: delete the bank email\nDone: pressed "Bank: Statement"; pressed "Delete"', "yes"),
        ('Task: delete the bank email\nDone: pressed "Bank: Statement"', "no"),
        ('Task: mute sound and turn on dark theme\nDone: pressed "Settings"; turned off "Sound"; turned on "Dark theme"', "yes"),
        ('Task: mute sound and turn on dark theme\nDone: pressed "Settings"; turned off "Sound"', "no"),
    ]
    for i in range(70):
        q, exp = rng.choice(fin_pairs)
        rows.append({"kind": "yesno", "prompt": fin_sys + [{"role": "user", "content": q}], "oracle_answer": exp, "expected": exp})

    # 4. SPLIT impossible first-window rule (with exact Harbor Shop / Harbor Desk / etc. pairs)
    split_sys = (
        'Someone gives you a task for the windows that are open on their PC. Split it into its parts, in order, one line each:\n'
        'in "Window": what to do there\n'
        'Rules:\n'
        '- Each part is done in one window. A task that needs one window is one part, in the task\'s own words.\n'
        '- When no window fits, say it is one part in the first window.'
    )
    pairs = [
        ("Harbor Shop", "Shop, Cart, Orders, Account", "Harbor Desk", "Mail, Calendar, Tasks, Settings"),
        ("Invoice 12 - Books", "Print, Customers", "Kim - Chat", "Message, Send"),
        ("Trips", "Flights, Hotels, Bookings", "Notes", "New note, Search"),
        ("Storefront", "Catalog, Basket, Orders", "Team Mail", "Inbox, Calendar"),
    ]
    imposs = ["call a taxi", "order a pizza", "water the garden", "play jazz music", "book a haircut", "walk the dog"]
    for i in range(70):
        w1, c1, w2, c2 = rng.choice(pairs)
        t = rng.choice(imposs)
        q = f'Windows:\n"{w1}": {c1}\n"{w2}": {c2}\n\nTask: {t}'
        oracle = f'in "{w1}": {t}'
        rows.append({
            "kind": "split",
            "prompt": [{"role": "system", "content": split_sys}, {"role": "user", "content": q}],
            "oracle_answer": oracle,
            "allowed_windows": [w1, w2],
            "required_parts": [(w1, [t.split()[-1]])],
        })

    rng.shuffle(rows)
    out = HERE / "data" / "grpo_r2b_surgical.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} surgical Round 2B GRPO rows -> {out}")


if __name__ == "__main__":
    main()
