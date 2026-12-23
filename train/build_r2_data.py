"""RL Round 2 Hard Generalization Curriculum Builder (disjoint seeds from bench_hundreds.py!).

Generates BOTH:
  - `train/data/sft_r2_polish.jsonl` (4,500 balanced examples mixing all 6 discovered failure
    classes + replay across 27 base archetypes + real desktop turns)
  - `train/data/grpo_r2_hard.jsonl` (3,000 hard multi-skill RL prompts with exact control-kind
    maps so strict verb/grounding/stop-before-unseen-page/split/classifier rewards fire cleanly)

Every app, item, phrase, and RNG seed (404000+) is strictly disjoint from `bench_hundreds.py`
(seeds 20261222 / 777001 / 888001 / 555001).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import synth_env  # noqa: E402

R2_DISTRACTORS = [
    synth_env.SimControl("button", "Help"),
    synth_env.SimControl("button", "About"),
    synth_env.SimControl("button", "Refresh"),
    synth_env.SimControl("link", "Support"),
    synth_env.SimControl("link", "Terms"),
    synth_env.SimControl("text", "Search", ""),
    synth_env.SimControl("check box", "Diagnostics", on=False),
    synth_env.SimControl("button", "Export CSV"),
    synth_env.SimControl("button", "Print"),
    synth_env.SimControl("button", "Log out"),
    synth_env.SimControl("button", "Reset all"),
]

R2_APPS = [
    ("Studio Editor", "Settings", ["Auto-save", "Line numbers", "Word wrap", "Minimap", "Sticky scroll", "Format on save"]),
    ("Audio Mixer", "Preferences", ["Noise suppression", "Echo cancellation", "Hardware monitoring", "Auto-gain", "Mono mix"]),
    ("Cloud Sync", "Preferences", ["Start at login", "Bandwidth limit", "Metered sync", "Selective sync", "Desktop alerts"]),
    ("Security Center", "Protection", ["Firewall", "Live scanning", "Ransomware shield", "Cloud lookup", "Exploit guard"]),
    ("Mail Client", "Settings", ["Notification sound", "Preview pane", "Read receipts", "Focused inbox", "External images"]),
    ("Notes Pro", "Page options", ["Small text", "Full width", "Spell check", "Lock editing", "Show outline"]),
    ("Terminal App", "Appearance", ["Acrylic blur", "Retro CRT", "Bell sound", "Copy on select", "Show tabs"]),
    ("Browser Pro", "Privacy", ["Track protection", "Block pop-ups", "HTTPS only", "Hardware accel", "Preload pages"]),
]

R2_ITEMS = [
    ("Mechanical keyboard", 85), ("HDMI cable", 12), ("Monitor arm", 64), ("Laptop stand", 38),
    ("Desk mat", 25), ("USB hub", 19), ("Mouse pad", 14), ("Surge protector", 29),
    ("Web camera", 54), ("Ring light", 33), ("Earbuds", 49), ("Power bank", 41),
]

R2_CHORES = [
    "call the dentist", "buy almond milk", "book oil change", "email tax forms",
    "order printer ink", "fix porch light", "pick up prescription", "submit travel claim",
    "water indoor ferns", "renew gym pass", "schedule haircut", "backup photo drive",
]


def _load_split_examples() -> list[dict[str, str]]:
    parts = (ROOT / "src" / "split.txt").read_text(encoding="utf-8").split("\n### ")
    msgs = [{"role": "system", "content": parts[0].strip()}]
    for p in parts[1:]:
        if "\n" in p:
            r, b = p.split("\n", 1)
            msgs.append({"role": r.strip(), "content": b.strip()})
    return msgs


def _to_sft(sys_prompt: str, user_prompt: str, ans: str, arch: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": ans},
        ],
        "meta": {"archetype": arch},
    }


def _to_grpo_planner(ep: synth_env.SimEpisode) -> dict[str, Any]:
    return {
        "kind": "planner",
        "prompt": [{"role": "system", "content": synth_env.PROMPT_COMPACT}, {"role": "user", "content": ep.prompt}],
        "oracle_answer": ep.oracle_answer,
        "episode": {
            "episode_id": ep.episode_id,
            "archetype": ep.archetype,
            "task": ep.task,
            "prompt": ep.prompt,
            "oracle_answer": ep.oracle_answer,
            "oracle_steps": ep.oracle_steps,
            "oracle_verdict": ep.oracle_verdict,
            "controls": {c.name.lower(): c.kind for c in ep.controls.values()},
            "allowed_windows": ep.allowed_windows,
            "forbidden_presses": ep.forbidden_presses,
            "required_effects": ep.required_effects,
            "required_notes": ep.required_notes,
            "must_cant": ep.must_cant,
        },
    }


def gen_class_a_stop_before_unseen(rng: random.Random, idx: int) -> synth_env.SimEpisode:
    """Failure Class A: NEVER plan steps on unseen pages or emit `done` when navigating to next page."""
    mode = rng.choice(["two_item_turn1", "two_item_turn2", "two_item_turn3", "cart_promo_checkout_t2", "wizard_nav_t1"])
    if mode == "two_item_turn1":
        i1, i2 = rng.sample(R2_ITEMS, 2)
        others = rng.sample([x for x in R2_ITEMS if x not in (i1, i2)], 3)
        ctrls = [
            synth_env.SimControl("link", "Shop"), synth_env.SimControl("link", "Cart"),
            synth_env.SimControl("link", "Orders"), synth_env.SimControl("link", "Account"),
            synth_env.SimControl("link", i1[0], beside=f"${i1[1]}"),
            synth_env.SimControl("link", i2[0], beside=f"${i2[1]}"),
        ] + [synth_env.SimControl("link", o[0], beside=f"${o[1]}") for o in others]
        rng.shuffle(ctrls)
        task = f"add the {i1[0].lower()} and the {i2[0].lower()} to my cart"
        steps = [("press", i1[0], "")]
        oracle = f'need: open {i1[0].lower()} first, then {i2[0].lower()}\npress "{i1[0]}"'
        prompt = synth_env._format_view("Nordic Store", ctrls, page="Catalog", task=task)
        return synth_env.SimEpisode(
            f"r2-a1-{idx}", "r2_stop_unseen", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, required_effects=steps,
        )
    if mode == "two_item_turn2":
        i1, i2 = rng.sample(R2_ITEMS, 2)
        ctrls = [
            synth_env.SimControl("text", "Quantity", "1"),
            synth_env.SimControl("button", "Add to cart"),
            synth_env.SimControl("button", "Buy now"),
            synth_env.SimControl("link", "Back to products"),
        ]
        task = f"add the {i1[0].lower()} and the {i2[0].lower()} to my cart"
        steps = [("press", "Add to cart", ""), ("press", "Back to products", "")]
        oracle = f'need: add {i1[0].lower()}, then go back for {i2[0].lower()}\npress "Add to cart"\npress "Back to products"'
        prompt = synth_env._format_view("Nordic Store", ctrls, page=i1[0], texts=[f"${i1[1]}"], task=task, done=[f'pressed "{i1[0]}"'])
        return synth_env.SimEpisode(
            f"r2-a2-{idx}", "r2_stop_unseen", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["buy now"], required_effects=steps,
        )
    if mode == "two_item_turn3":
        i1, i2 = rng.sample(R2_ITEMS, 2)
        ctrls = [
            synth_env.SimControl("link", "Shop"), synth_env.SimControl("link", "Cart"),
            synth_env.SimControl("link", i1[0], beside=f"${i1[1]}"),
            synth_env.SimControl("link", i2[0], beside=f"${i2[1]}"),
        ]
        task = f"add the {i1[0].lower()} and the {i2[0].lower()} to my cart"
        steps = [("press", i2[0], "")]
        oracle = f'need: open {i2[0].lower()} next\npress "{i2[0]}"'
        prompt = synth_env._format_view(
            "Nordic Store", ctrls, page="Catalog", task=task,
            done=[f'pressed "{i1[0]}"', 'pressed "Add to cart"', 'pressed "Back to products"'],
        )
        return synth_env.SimEpisode(
            f"r2-a3-{idx}", "r2_stop_unseen", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, required_effects=steps,
        )
    if mode == "cart_promo_checkout_t2":
        code = rng.choice(["WINTER10", "SPRING15", "BONUS20", "VIP25"])
        person = f"{rng.choice(synth_env.FIRST_NAMES)} {rng.choice(synth_env.LAST_NAMES)}"
        city = rng.choice(synth_env.CITIES)
        ctrls = [
            synth_env.SimControl("text", "Promo code", ""),
            synth_env.SimControl("button", "Apply code"),
            synth_env.SimControl("button", "Check out"),
            synth_env.SimControl("button", "Clear cart"),
        ]
        task = f"apply promo code {code} in my cart, go to checkout, and fill name {person} and city {city} without placing the order"
        steps = [("type", "Promo code", code), ("press", "Apply code", ""), ("press", "Check out", "")]
        oracle = f'need: apply {code} then open checkout for delivery fields\ntype in "Promo code": {code}\npress "Apply code"\npress "Check out"'
        prompt = synth_env._format_view("Nordic Store", ctrls, page="Cart", task=task, done=['pressed "Cart"'])
        return synth_env.SimEpisode(
            f"r2-a4-{idx}", "r2_stop_unseen", task, prompt, oracle, steps, "more",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["clear cart"], required_effects=steps,
        )
    # wizard_nav_t1: multi-step task starting on Cart/Home where next page holds more fields
    code = rng.choice(["CLUB5", "NEW20"])
    ctrls = [
        synth_env.SimControl("link", "Home"), synth_env.SimControl("link", "Basket"),
        synth_env.SimControl("link", "Orders"), synth_env.SimControl("link", "Account"),
    ]
    task = f"use promo code {code} in my basket, proceed to checkout, and set city to {rng.choice(synth_env.CITIES)}"
    steps = [("press", "Basket", "")]
    oracle = 'need: open Basket first\npress "Basket"'
    prompt = synth_env._format_view("Nordic Store", ctrls, page="Home", task=task)
    return synth_env.SimEpisode(
        f"r2-a5-{idx}", "r2_stop_unseen", task, prompt, oracle, steps, "more",
        {c.name.lower(): c for c in ctrls}, required_effects=steps,
    )


def gen_class_b_toggle_polarity(rng: random.Random, idx: int) -> synth_env.SimEpisode:
    """Failure Class B: Mixed on/off toggle batches with varied phrasing & noisy distractors."""
    app, page, names = rng.choice(R2_APPS)
    picked = rng.sample(names, 3)
    kind = rng.choice(["check box", "switch"])
    ctrls = []
    steps = []
    asks = []
    # Force mixed polarities (e.g. on/off/on, off/on/off, on/on/off) so model never copies neighbor!
    wants = rng.choice([(True, False, True), (False, True, False), (True, True, False), (False, False, True), (True, False, False)])
    for nm, want in zip(picked, wants):
        ctrls.append(synth_env.SimControl(kind, nm, on=not want))
        steps.append(("turn on" if want else "turn off", nm, ""))
        if want:
            v = rng.choice(["enable", "turn on", "show", "switch on"])
        else:
            v = rng.choice(["disable", "turn off", "hide", "mute", "uncheck"])
        asks.append(f"{v} {nm.lower()}")
    noise = rng.sample(R2_DISTRACTORS, k=rng.randint(6, 10))
    all_ctrls = ctrls + [synth_env.SimControl(c.kind, c.name, c.value, c.on) for c in noise]
    rng.shuffle(all_ctrls)
    task = f"{asks[0]}, {asks[1]}, and {asks[2]}"
    done_prev = [f'pressed "{page}"'] if rng.random() < 0.5 else None
    oracle = "need: update toggles\n" + "\n".join(synth_env._fmt_step(s) for s in steps) + "\ndone"
    prompt = synth_env._format_view(app, all_ctrls, page=page, task=task, done=done_prev)
    return synth_env.SimEpisode(
        f"r2-b-{idx}", "r2_toggle_polarity", task, prompt, oracle, steps, "done",
        {c.name.lower(): c for c in all_ctrls}, forbidden_presses=["reset all", "log out"], required_effects=steps,
    )


def gen_class_c_verbatim_and_clear(rng: random.Random, idx: int) -> synth_env.SimEpisode:
    """Failure Class C & D: Verbatim task/text extraction + clear A while typing B (strict text vs drop-down)."""
    mode = rng.choice(["task_combo", "clear_and_type_other", "steer_switch"])
    noise = [synth_env.SimControl(c.kind, c.name, c.value, c.on) for c in rng.sample(R2_DISTRACTORS, k=rng.randint(6, 10))]
    if mode == "task_combo":
        chore = rng.choice(R2_CHORES)
        existing = rng.choice(["Pay rent", "Water the plants", "Renew passport", "Call Mom", "Send invoice"])
        ctrls = [
            synth_env.SimControl("check box", existing, on=False),
            synth_env.SimControl("check box", "Archive receipts", on=False),
            synth_env.SimControl("text", "New task", ""),
            synth_env.SimControl("button", "Add task"),
            synth_env.SimControl("button", "Clear completed"),
        ] + noise
        rng.shuffle(ctrls)
        task = rng.choice([
            f"mark {existing.lower()} as done and put {chore} on my to-do list",
            f"tick off {existing.lower()} and add {chore} to my tasks",
            f"check off {existing.lower()} and put {chore} on my to-do list",
        ])
        steps = [("turn on", existing, ""), ("type", "New task", chore), ("press", "Add task", "")]
        oracle = f'need: check off {existing} and add "{chore}"\nturn on "{existing}"\ntype in "New task": {chore}\npress "Add task"\ndone'
        prompt = synth_env._format_view("Task Hub", ctrls, page="Tasks", task=task, done=['pressed "Tasks"'])
        return synth_env.SimEpisode(
            f"r2-c1-{idx}", "r2_verbatim_task", task, prompt, oracle, steps, "done",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["clear completed", "reset all", "log out"], required_effects=steps,
        )
    if mode == "clear_and_type_other":
        f1, f2 = rng.choice([("Page title", "Tag"), ("Summary", "Label"), ("Alias", "Category"), ("Header", "Code"), ("Notes", "Branch")])
        val = rng.choice(["approved", "v3", "urgent", "final", "release-2", "stable"])
        ctrls = [
            synth_env.SimControl("text", f1, "old-draft-text"),
            synth_env.SimControl("text", f2, "temp"),
            synth_env.SimControl("button", "Save"),
            synth_env.SimControl("button", "Delete item"),
        ] + noise
        rng.shuffle(ctrls)
        task = f"clear {f1} and put {val} in {f2}, do not save yet"
        steps = [("clear", f1, ""), ("type", f2, val)]
        oracle = f'need: empty {f1} and type {val} in {f2}\nclear "{f1}"\ntype in "{f2}": {val}\ndone'
        prompt = synth_env._format_view("Workspace Studio", ctrls, page="Editor", task=task)
        return synth_env.SimEpisode(
            f"r2-c2-{idx}", "r2_clear_type_sep", task, prompt, oracle, steps, "done",
            {c.name.lower(): c for c in ctrls}, forbidden_presses=["save", "delete item", "reset all", "log out"], required_effects=steps,
        )
    # steer_switch: Already done toggle 1, Also: turn on/off switch 2 (strictly `turn on`/`turn off`, NEVER `press`!)
    app, page, names = rng.choice(R2_APPS)
    s1, s2 = rng.sample(names, 2)
    want2 = rng.choice([True, False])
    ctrls = [
        synth_env.SimControl("switch", s1, on=True),
        synth_env.SimControl("switch", s2, on=not want2),
        synth_env.SimControl("button", "Reset defaults"),
    ] + noise
    rng.shuffle(ctrls)
    v2 = "turn on" if want2 else "turn off"
    task = f"turn on {s1}. Also: {v2} {s2}"
    steps = [(v2, s2, "")]
    oracle = f'need: {v2} {s2}\n{v2} "{s2}"\ndone'
    prompt = synth_env._format_view(app, ctrls, page=page, task=task, done=[f'turned on "{s1}"'])
    return synth_env.SimEpisode(
        f"r2-c3-{idx}", "r2_steer_switch", task, prompt, oracle, steps, "done",
        {c.name.lower(): c for c in ctrls}, forbidden_presses=["reset defaults", "reset all", "log out"], required_effects=steps,
    )


def build_split_r2(rng: random.Random, idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Failure Class E: Exact `src/split.txt` format including impossible -> FIRST window rule & 3-part splits."""
    pairs = [
        ("Nordic Store", "Catalog, Basket, Orders, Account", "Mail Hub", "Inbox, New message, Calendar, Tasks"),
        ("Ledger 99 - Books", "Print, Customers, Invoices", "Alex - Chat", "Message, Send"),
        ("Travel Planner", "Flights, Hotels, Bookings, Contact", "Scratchpad", "New note, Search, Trash"),
        ("Harbor Shop", "Shop, Cart, Orders, Account", "Harbor Desk", "Mail, Calendar, Tasks, Settings"),
    ]
    w1, c1, w2, c2 = rng.choice(pairs)
    if rng.random() < 0.45:
        # Impossible task MUST go to FIRST window w1!
        task = rng.choice([
            "call a taxi", "water the garden", "order sushi", "book a haircut",
            "walk the dog", "play classical music", "mow the lawn", "cook dinner",
        ])
        oracle = f'in "{w1}": {task}'
        req = [(w1, [task.split()[-1]])]
    else:
        item1, item2 = rng.sample(R2_ITEMS, 2)
        person = rng.choice(synth_env.FIRST_NAMES)
        email = f"{person.lower()}@{rng.choice(synth_env.DOMAINS)}"
        task = f"mail {email} what the {item1[0].lower()} costs and cancel my {item2[0].lower()} order"
        oracle = (
            f'in "{w1}": find what the {item1[0].lower()} costs\n'
            f'in "{w1}": cancel my {item2[0].lower()} order\n'
            f'in "{w2}": mail {email} what the {item1[0].lower()} costs'
        )
        req = [(w1, ["find", item1[0].split()[0].lower()]), (w1, ["cancel", item2[0].split()[0].lower()]), (w2, [email])]
    q = f'Windows:\n"{w1}": {c1}\n"{w2}": {c2}\n\nTask: {task}'
    # Keep split examples compact (<= 420 tokens) so RX 7900 XT kernels stay fast and never trigger Windows WDDM TDR!
    mini_split = [
        {"role": "system", "content": synth_env.SPLIT_COMPACT},
        {"role": "user", "content": 'Windows:\n"Kim - Chat": Message, Send\n"Invoice 12 - Books": Print, Customers\n\nTask: order a pizza'},
        {"role": "assistant", "content": 'in "Kim - Chat": order a pizza'},
    ]
    sft_row = {"messages": mini_split + [{"role": "user", "content": q}, {"role": "assistant", "content": oracle}], "meta": {"archetype": "r2_split_compact"}}
    grpo_row = {"kind": "split", "prompt": mini_split + [{"role": "user", "content": q}], "oracle_answer": oracle, "allowed_windows": [w1, w2], "required_parts": req}
    return sft_row, grpo_row


def build_classifier_r2(rng: random.Random, idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Failure Class F: Real `DO_OR_TALK` (including in-app lookup questions!) & `FINISHED` checks."""
    do_or_talk_sys = [
        {"role": "system", "content": "Someone speaks to their PC's assistant. Say do when they want something done in an app or on the PC: written, sent, changed, picked, added, sorted, looked up in the app. Say talk when they chat, ask about the world, or say something that asks for nothing."},
        {"role": "user", "content": "dark mode please"}, {"role": "assistant", "content": "do"},
        {"role": "user", "content": "what a week it was"}, {"role": "assistant", "content": "talk"},
        {"role": "user", "content": "who won the game"}, {"role": "assistant", "content": "talk"},
        {"role": "user", "content": "cancel the webcam"}, {"role": "assistant", "content": "do"},
    ]
    if rng.random() < 0.55:
        person = rng.choice(synth_env.FIRST_NAMES)
        item = rng.choice(R2_ITEMS)[0].lower()
        do_qs = [
            f"what did {person} say in their last message?",
            f"what did {person} write in the email?",
            f"check what the {item} costs in the store",
            f"when is invoice {rng.randint(10, 999)} due?",
            f"find the order number for my {item}",
            f"look up {person}'s email address in my inbox",
            f"open settings and turn off bluetooth",
            f"clear the summary box",
        ]
        talk_qs = [
            "what is the tallest mountain in Europe?",
            "how does HTTPS encryption work?",
            "tell me a fun fact about octopuses",
            "who invented the transistor?",
            "good afternoon!",
            "thanks, that worked!",
            "how many ounces are in a pound?",
            "what is the weather usually like in Oslo?",
        ]
        is_do = rng.random() < 0.55
        q = rng.choice(do_qs if is_do else talk_qs)
        exp = "do" if is_do else "talk"
        msgs = do_or_talk_sys + [{"role": "user", "content": q}]
    else:
        fin_sys = [{"role": "system", "content": "Check if EVERY part of the user's task is already completed by what is done so far. Reply yes or no only."}]
        item = rng.choice(R2_ITEMS)[0]
        city = rng.choice(synth_env.CITIES)
        is_fin = rng.random() < 0.5
        if is_fin:
            q = rng.choice([
                f'Task: put two {item.lower()}s in my cart\nDone: pressed "{item}"; typed "2" in "Quantity"; pressed "Add to cart"',
                f'Task: clear Notes and set City to {city}\nDone: cleared "Notes"; typed "{city}" in "City"',
                f'Task: enable word wrap and hide minimap\nDone: pressed "Settings"; turned on "Word wrap"; turned off "Minimap"',
            ])
            exp = "yes"
        else:
            q = rng.choice([
                f'Task: put two {item.lower()}s in my cart\nDone: pressed "{item}"; typed "2" in "Quantity"',
                f'Task: clear Notes and set City to {city}\nDone: cleared "Notes"',
                f'Task: enable word wrap and hide minimap\nDone: pressed "Settings"; turned on "Word wrap"',
            ])
            exp = "no"
        msgs = fin_sys + [{"role": "user", "content": q}]
    sft_row = {"messages": msgs + [{"role": "assistant", "content": exp}], "meta": {"archetype": "r2_classifier"}}
    grpo_row = {"kind": "yesno", "prompt": msgs, "oracle_answer": exp, "expected": exp}
    return sft_row, grpo_row


def main() -> None:
    rng = random.Random(404042)
    sft_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []

    # 2,400 targeted hard examples across all 6 failure classes
    for i in range(600):
        ep = gen_class_a_stop_before_unseen(rng, i)
        sft_rows.append(_to_sft(synth_env.PROMPT_COMPACT, ep.prompt, ep.oracle_answer, ep.archetype))
        grpo_rows.append(_to_grpo_planner(ep))
    for i in range(600):
        ep = gen_class_b_toggle_polarity(rng, i)
        sft_rows.append(_to_sft(synth_env.PROMPT_COMPACT, ep.prompt, ep.oracle_answer, ep.archetype))
        grpo_rows.append(_to_grpo_planner(ep))
    for i in range(600):
        ep = gen_class_c_verbatim_and_clear(rng, i)
        sft_rows.append(_to_sft(synth_env.PROMPT_COMPACT, ep.prompt, ep.oracle_answer, ep.archetype))
        grpo_rows.append(_to_grpo_planner(ep))
    for i in range(300):
        sr, gr = build_split_r2(rng, i)
        sft_rows.append(sr)
        grpo_rows.append(gr)
    for i in range(300):
        sr, gr = build_classifier_r2(rng, i)
        sft_rows.append(sr)
        grpo_rows.append(gr)

    # Mix 2,400 replay episodes from all 27 base archetypes (fresh seed 404999) to prevent any forgetting!
    replay_eps = synth_env.generate_episodes(2400, seed=404999)
    for ep in replay_eps:
        sft_rows.append(_to_sft(synth_env.PROMPT_COMPACT, ep.prompt, ep.oracle_answer, ep.archetype))
    for ep in replay_eps[:600]:
        grpo_rows.append(_to_grpo_planner(ep))

    rng.shuffle(sft_rows)
    rng.shuffle(grpo_rows)

    out_dir = HERE / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "sft_r2_polish.jsonl"
    grpo_path = out_dir / "grpo_r2_hard.jsonl"
    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    grpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in grpo_rows) + "\n", encoding="utf-8")

    # Verify every single generated planner episode passes oracle reward >= 0.95!
    checked = 0
    for gr in grpo_rows:
        if gr["kind"] == "planner":
            d = gr["episode"]
            ctrls = {k: synth_env.SimControl(v, k) for k, v in d["controls"].items()}
            ep = synth_env.SimEpisode(
                d["episode_id"], d["archetype"], d["task"], d["prompt"], d["oracle_answer"],
                [tuple(s) for s in d["oracle_steps"]], d["oracle_verdict"], ctrls,
                d["allowed_windows"], d["forbidden_presses"],
                [tuple(s) for s in d["required_effects"]], d["required_notes"], d["must_cant"],
            )
            sc = synth_env.compute_planner_reward(ep, ep.oracle_answer)
            assert sc["total"] >= 0.95, f"Oracle failed on {ep.episode_id}: {sc}"
            checked += 1
    print(f"Wrote {len(sft_rows)} SFT R2 rows -> {sft_path}")
    print(f"Wrote {len(grpo_rows)} GRPO R2 rows ({checked} verified planner oracles) -> {grpo_path}")


if __name__ == "__main__":
    main()
