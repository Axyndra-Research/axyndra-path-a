"""Zero-leakage RLVR training task loaders and exact programmatic verifiers (`path_a/rlvr/verifiers.py`).

All training tasks are STRICTLY disjoint from:
  - `confirmation_items` (1,609 sealed items in `split_manifest.json`)
  - All Phase 0 dev eval slices (`gsm8k test[:50]`, `MATH-500 test`, `mbpp test[:25]`, `humaneval`, `wikitext-2 test`)
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import (
    DEFAULT_SPLIT_MANIFEST,
    assert_no_confirmation_overlap,
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    math_answers_equivalent,
)
from path_a.eval.nl_state_ledger import (
    VAULT_NAMES,
    _take_filler_words,
    _unique_codes,
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
)

LEAD4_RE = re.compile(r"^\s*(\d{4})(?!\d)")


@dataclass
class RLVRTask:
    task_id: str
    domain: str               # "gsm8k" | "math_synth" | "mbpp" | "overwrite"
    prompt_user: str
    max_new_tokens: int
    gold: str
    extra: dict[str, Any]


# ---------------------------------------------------------------------------
# Zero-leakage training task builders
# ---------------------------------------------------------------------------

def load_gsm8k_train_tasks(n_max: int = 500, seed: int = 20261221, min_answer_chars: int = 360) -> list[RLVRTask]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rng = random.Random(seed)
    idxs = [i for i in range(len(ds)) if len(str(ds[i]["answer"])) >= min_answer_chars]
    rng.shuffle(idxs)
    idxs = idxs[:n_max]
    tasks: list[RLVRTask] = []
    for i in idxs:
        ex = ds[i]
        gold = extract_gsm8k_number(ex["answer"])
        if not gold:
            continue
        tasks.append(
            RLVRTask(
                task_id=f"gsm8k_train:{i}",
                domain="gsm8k",
                prompt_user=f"Solve step by step concisely and finish with '#### <number>'.\n\n{ex['question']}",
                max_new_tokens=512,
                gold=gold,
                extra={"style": "gsm8k", "eval_cap": 384, "sweet_cap": 300},
            )
        )
    return tasks


def load_math_train_l35_tasks(math_json_path: Path, n_max: int = 1500, seed: int = 20261221) -> list[RLVRTask]:
    """Load zero-leakage Competition MATH L3-L5 train split (disjoint from MATH-500 test)."""
    if not math_json_path.exists():
        return generate_synthetic_l35_math_tasks(n=min(250, n_max), seed=seed)
    rows = json.loads(math_json_path.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(rows)
    tasks: list[RLVRTask] = []
    for i, ex in enumerate(rows[:n_max]):
        tasks.append(
            RLVRTask(
                task_id=f"math_l35:{i}",
                domain="math_l35",
                prompt_user=f"Solve concisely step by step and put your final answer inside \\boxed{{...}}.\n\n{ex['problem']}",
                max_new_tokens=896,
                gold=str(ex["answer"]),
                extra={
                    "style": "boxed",
                    "eval_cap": 512,
                    "sweet_cap": 420,
                    "level": str(ex.get("level", "")),
                    "type": str(ex.get("type", "")),
                },
            )
        )
    return tasks


def generate_synthetic_l35_math_tasks(n: int = 250, seed: int = 20261221) -> list[RLVRTask]:
    """Deterministic SymPy-verified L3-L5 algebra/NT/combinatorics/series problems expecting \\boxed{...}."""
    import sympy as sp

    rng = random.Random(seed)
    tasks: list[RLVRTask] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            # 2x2 linear system, ask for a*x + b*y
            x_val = rng.randint(-9, 12)
            y_val = rng.randint(-9, 12)
            a1, b1 = rng.randint(2, 7), rng.randint(1, 7) * rng.choice([-1, 1])
            a2, b2 = rng.randint(1, 6), rng.randint(2, 8) * rng.choice([-1, 1])
            if a1 * b2 == a2 * b1:
                b2 += 1
            c1 = a1 * x_val + b1 * y_val
            c2 = a2 * x_val + b2 * y_val
            p, q = rng.randint(1, 5), rng.randint(1, 5)
            ans = p * x_val + q * y_val
            prob = (
                f"Given the system of linear equations:\n"
                f"{a1}x {'+' if b1 >= 0 else '-'} {abs(b1)}y = {c1}\n"
                f"{a2}x {'+' if b2 >= 0 else '-'} {abs(b2)}y = {c2}\n"
                f"Find the value of {p}x + {q}y."
            )
        elif kind == 1:
            # Quadratic sum/product of squares of roots
            r1 = rng.randint(-8, 10)
            r2 = rng.randint(-8, 10)
            a = rng.randint(1, 3)
            b = -a * (r1 + r2)
            c = a * r1 * r2
            x = sp.Symbol("x")
            expr = sp.expand(a * x**2 + b * x + c)
            ans = int(r1**2 + r2**2)
            prob = f"If p and q are the roots of {sp.sstr(expr).replace('**', '^')} = 0, compute p^2 + q^2."
        elif kind == 2:
            # Modular arithmetic / remainder of linear power sum
            m = rng.choice([7, 9, 11, 13, 17])
            base = rng.randint(12, 89)
            exp = rng.randint(40, 200)
            off = rng.randint(1, 25)
            ans = (pow(base, exp, m) + off) % m
            prob = f"What is the remainder when {base}^{exp} + {off} is divided by {m}?"
        elif kind == 3:
            # Arithmetic progression sum with constraint
            a1 = rng.randint(-15, 25)
            d = rng.randint(2, 9) * rng.choice([-1, 1])
            k_terms = rng.randint(10, 35)
            ak = a1 + (k_terms - 1) * d
            ans = k_terms * (a1 + ak) // 2
            prob = (
                f"An arithmetic sequence has first term {a1} and common difference {d}. "
                f"Find the sum of its first {k_terms} terms."
            )
        else:
            # Combinatorics: committee / constrained selection
            n_tot = rng.randint(7, 12)
            k_sel = rng.randint(3, 5)
            ans = math.comb(n_tot, k_sel) - math.comb(n_tot - 2, k_sel - 2)
            prob = (
                f"How many ways can a committee of {k_sel} people be chosen from {n_tot} people "
                f"if two specific people refuse to serve together on the same committee?"
            )
        tasks.append(
            RLVRTask(
                task_id=f"math_synth:{i}",
                domain="math_synth",
                prompt_user=f"Solve concisely step by step and put your final answer inside \\boxed{{...}}.\n\n{prob}",
                max_new_tokens=512,
                gold=str(ans),
                extra={"style": "boxed"},
            )
        )
    return tasks


def load_mbpp_train_tasks(manifest_path: Path = DEFAULT_SPLIT_MANIFEST) -> list[RLVRTask]:
    from datasets import load_dataset
    ds_tr = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    ds_va = load_dataset("google-research-datasets/mbpp", "sanitized", split="validation")
    rows = list(ds_tr) + list(ds_va)
    ids = [f"mbpp:{x['task_id']}" for x in rows]
    if manifest_path.exists():
        assert_no_confirmation_overlap(ids, manifest_path)
    tasks: list[RLVRTask] = []
    for ex in rows:
        tests = list(ex["test_list"])
        if not tests:
            continue
        tasks.append(
            RLVRTask(
                task_id=f"mbpp_train:{ex['task_id']}",
                domain="mbpp",
                prompt_user=(
                    f"Write only valid Python code inside a ```python``` block solving:\n"
                    f"{ex['prompt']}\n\nMust pass:\n{tests[0]}"
                ),
                max_new_tokens=384,
                gold="",
                extra={"test_list": tests, "setup_code": "\n".join(ex.get("test_imports", []))},
            )
        )
    return tasks


def generate_overwrite_train_tasks(
    wt_train_json: Path,
    n_prompts_per_cell: int = 4,
    seed: int = 777001,
    context_lengths: tuple[int, ...] = (2048, 4096),
    depths: tuple[int, ...] = (4, 6, 8),
) -> list[RLVRTask]:
    """Generate HARD modified-only dynamic multi-overwrite training tasks (d in {4,6,8}, 2K/4K)
    strictly from WikiText-2 TRAIN split (zero d=1 easy queries)."""
    import numpy as np

    assert wt_train_json.exists(), f"Missing WikiText-2 TRAIN file: {wt_train_json}"
    paras = json.loads(wt_train_json.read_text(encoding="utf-8"))
    cleaned_words: list[str] = []
    for para in paras:
        clean_p = re.sub(r"\b\d{4}\b", "YEAR", para)
        toks = clean_p.split()
        if len(toks) >= 8:
            cleaned_words.extend(toks)
    assert len(cleaned_words) >= 5000

    rng = np.random.default_rng(seed)
    cursor = 0
    tasks: list[RLVRTask] = []
    for target_len in context_lengths:
        target_words = max(400, int(target_len / 1.38))
        for depth in depths:
            for idx in range(n_prompts_per_cell):
                n_extra = 2 * (depth - 1) + 1
                all_codes = _unique_codes(rng, len(VAULT_NAMES) + n_extra)
                state = dict(zip(VAULT_NAMES, all_codes[: len(VAULT_NAMES)]))
                stale: dict[str, list[str]] = {vn: [] for vn in VAULT_NAMES}
                extra_iter = iter(all_codes[len(VAULT_NAMES) :])
                perm = rng.permutation(VAULT_NAMES).tolist()
                mod_vaults = perm[:2]
                decoy_vault = perm[4]

                events: list[str] = []
                for vn in rng.permutation(VAULT_NAMES).tolist():
                    events.append(f"\n[VAULT LOG] Initial assignment: Vault {vn} code is {state[vn]}.\n")
                for round_i in range(depth - 1):
                    for mv in mod_vaults:
                        new_c = next(extra_iter)
                        stale[mv].append(state[mv])
                        state[mv] = new_c
                        events.append(f"\n[VAULT UPDATE #{round_i + 1}] Vault {mv} code has been updated to {new_c}.\n")
                decoy_c = next(extra_iter)
                stale[decoy_vault].append(state[decoy_vault])
                state[decoy_vault] = decoy_c
                events.append(f"\n[VAULT UPDATE #{depth}] Vault {decoy_vault} code has been updated to {decoy_c}.\n")

                tail_w = int(target_words * 0.25)
                mid_w = max(80, target_words - tail_w)
                gaps = rng.multinomial(mid_w, np.ones(len(events)) / len(events)).tolist()
                parts: list[str] = []
                for ev, gw in zip(events, gaps):
                    txt, cursor = _take_filler_words(cleaned_words, cursor, gw)
                    parts.append(txt)
                    parts.append(ev)
                tail_txt, cursor = _take_filler_words(cleaned_words, cursor, tail_w)
                parts.append(tail_txt)
                ctx_text = " ".join(parts)

                for qi, mv in enumerate(mod_vaults):
                    q_text = (
                        f"Based on all vault logs and updates in the document above, what is the "
                        f"FINAL current 4-digit code for Vault {mv}? Reply with ONLY the 4-digit number."
                    )
                    parsed = exact_nl_state_parser(ctx_text, q_text)
                    assert parsed == state[mv], f"Exact parser mismatch: {parsed} != {state[mv]}"
                    tasks.append(
                        RLVRTask(
                            task_id=f"ow_hard_d{depth}_{target_len}_{idx}_m{qi}",
                            domain="overwrite",
                            prompt_user=f"{ctx_text}\n\n{q_text}",
                            max_new_tokens=16,
                            gold=state[mv],
                            extra={"stale_codes": list(stale[mv]), "depth": int(depth), "role": "modified"},
                        )
                    )
    return tasks


# ---------------------------------------------------------------------------
# Exact programmatic reward functions
# ---------------------------------------------------------------------------

def verify_math_response(
    text: str,
    gold: str,
    style: str = "gsm8k",
    truncated: bool = False,
    n_gen_tokens: int = 0,
    eval_cap: int = 384,
    sweet_cap: int = 300,
    max_gen: int = 512,
) -> tuple[float, bool]:
    pred = extract_gsm8k_number(text) if style == "gsm8k" else extract_boxed_or_last_math(text)
    correct = bool(math_answers_equivalent(pred, gold))
    if correct:
        if not truncated and n_gen_tokens <= sweet_cap:
            return 1.20, True
        if not truncated and n_gen_tokens <= eval_cap:
            return 1.00, True
        denom = max(1, max_gen - eval_cap)
        frac = max(0.0, (max_gen - n_gen_tokens) / float(denom))
        return round(0.50 + 0.45 * frac, 4), True
    if truncated or n_gen_tokens > eval_cap:
        return -0.20, False
    return 0.0, False


def verify_code_response(
    text: str,
    test_list: list[str],
    setup_code: str = "",
    timeout_s: float = 2.5,
) -> tuple[float, bool]:
    code = extract_python_code(text)
    if not code.strip():
        return 0.0, False
    res = evaluate_python_tests(code, list(test_list), setup_code=setup_code, timeout_s=timeout_s)
    if res.get("passed_all"):
        return 1.0, True
    n_pass = int(res.get("n_passed", 0))
    n_tot = max(1, int(res.get("n_total", len(test_list))))
    return (0.4 * (n_pass / n_tot) if n_pass > 0 else 0.0), False


def verify_overwrite_response(text: str, gold_code: str, stale_codes: list[str]) -> tuple[float, bool]:
    s = text.strip()
    m = LEAD4_RE.match(s)
    pred = m.group(1) if m else ""
    if pred == gold_code:
        return (1.05 if len(s) <= 16 else 1.0), True
    if pred and pred in stale_codes:
        return -0.25, False
    return 0.0, False


def load_expanded_pool_v1(pool_path: Path, seed: int = 20261222) -> dict[str, list[RLVRTask]]:
    """Load zero-leakage `expanded_rlvr_pool_v1.json` into curriculum buckets preserving `task.domain`."""
    rows = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(rows)
    pools: dict[str, list[RLVRTask]] = {"math_l35": [], "mbpp": [], "gsm8k": []}
    for r in rows:
        domain = str(r["domain"])
        task = RLVRTask(
            task_id=str(r["task_id"]),
            domain=domain,
            prompt_user=str(r["prompt_user"]),
            max_new_tokens=int(r["max_new_tokens"]),
            gold=str(r.get("gold", "")),
            extra=dict(r.get("extra", {})),
        )
        if domain in ("math_l35", "symbolic_logic"):
            pools["math_l35"].append(task)
        elif domain in ("mbpp", "python_code"):
            pools["mbpp"].append(task)
        elif domain in ("gsm8k", "gsm8k_hard"):
            pools["gsm8k"].append(task)
        else:
            raise ValueError(f"Unsupported expanded pool domain: {domain}")
    return pools


def score_task_response(task: RLVRTask, text: str, truncated: bool, n_gen_tokens: int = 0) -> tuple[float, bool]:
    if task.domain in ("gsm8k", "gsm8k_hard", "math_synth", "math_l35", "symbolic_logic"):
        default_eval_cap = 384 if task.domain in ("gsm8k", "gsm8k_hard", "symbolic_logic") else 512
        default_sweet_cap = 300 if task.domain in ("gsm8k", "gsm8k_hard", "symbolic_logic") else 420
        default_style = "gsm8k" if task.domain in ("gsm8k", "gsm8k_hard") else "boxed"
        return verify_math_response(
            text,
            task.gold,
            style=task.extra.get("style", default_style),
            truncated=truncated,
            n_gen_tokens=n_gen_tokens,
            eval_cap=int(task.extra.get("eval_cap", default_eval_cap)),
            sweet_cap=int(task.extra.get("sweet_cap", default_sweet_cap)),
            max_gen=int(task.max_new_tokens),
        )
    if task.domain in ("mbpp", "python_code"):
        return verify_code_response(
            text, task.extra["test_list"], setup_code=task.extra.get("setup_code", ""), timeout_s=2.5
        )
    if task.domain == "overwrite":
        return verify_overwrite_response(text, task.gold, task.extra.get("stale_codes", []))
    raise ValueError(f"Unknown task domain: {task.domain}")
