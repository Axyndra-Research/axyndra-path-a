"""Unified Path A Dev-Only Evaluation Harness (`path_a/eval/harness.py`).

Enforces strict anti-leakage against `split_manifest.json`'s 1,609 sealed `confirmation_items`.
Loads ONLY dev splits from already-cached local HuggingFace datasets:
  - Math: GSM8K dev (`test[:50]`) + MATH-500 dev (`[:30]` L3-L5, disjoint from confirmation)
  - Coding: MBPP-Sanitized (`test[:25]`) + HumanEval (`test[:35]`) with isolated subprocess execution
  - Dynamic Overwrite State Tracking: ORION-E003 `nl_state_ledger` (`d in {1,2,4,6}`, `1K-8K` WikiText-2)
  - Retention Guard: 8 disjoint chat-templated probes (`KL(p_base || p_cand)`) + WikiText-2 PPL
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
    first_write_nl_control,
)

DEFAULT_SPLIT_MANIFEST = Path(
    r"c:\Users\chris\Desktop\Archives\axyndra-qgenesis\configs\q14\eval\split_manifest.json"
)

HELDOUT_CHAT_PROBES: list[tuple[str, str]] = [
    ("Explain what a hash collision is and one way hash tables resolve it.", "A hash collision occurs when two distinct keys map to the same hash table bucket. One common resolution method is separate chaining, where each bucket stores a linked list or dynamic array of colliding entries."),
    ("What causes the seasons on Earth?", "Earth's seasons are caused by the 23.5-degree axial tilt of the planet as it orbits the Sun, which changes the angle and duration of sunlight reaching each hemisphere throughout the year."),
    ("Write a concise SQL query to count users per country from a `users` table.", "SELECT country, COUNT(*) AS user_count FROM users GROUP BY country;"),
    ("Compare mitosis and meiosis briefly.", "Mitosis produces two genetically identical diploid daughter cells for growth and repair, whereas meiosis produces four genetically distinct haploid gametes for sexual reproduction."),
    ("Explain Big-O time complexity of binary search on a sorted array of n elements.", "Binary search runs in O(log n) worst-case time because each comparison eliminates half of the remaining search interval."),
    ("Give three tips for writing maintainable software.", "1. Keep functions small and single-purpose.\n2. Write clear automated tests for edge cases.\n3. Use descriptive names and consistent formatting."),
    ("What is the role of an operating system kernel?", "The kernel manages core hardware resources including CPU scheduling, memory allocation, device drivers, and process isolation between user-space programs."),
    ("Translate 'Good morning, how are you?' into Spanish and French.", "Spanish: Buenos días, ¿cómo estás?\nFrench: Bonjour, comment allez-vous ?"),
]


def load_sealed_confirmation_keys(manifest_path: Path = DEFAULT_SPLIT_MANIFEST) -> tuple[set[str], str]:
    """Read ONLY the item IDs/hashes of `confirmation_items` for anti-leakage assertion (NEVER contents!)."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys: set[str] = set()
    for item in data.get("confirmation_items", []):
        if isinstance(item, dict):
            for k in ("id", "item_id", "task_id", "uid", "question_id"):
                if k in item and item[k] is not None:
                    keys.add(str(item[k]))
            if "benchmark" in item and "source_id" in item:
                keys.add(f"{item['benchmark']}:{item['source_id']}")
        else:
            keys.add(str(item))
    return keys, str(data.get("manifest_sha256", ""))


def load_dev_manifest_ids(manifest_path: Path = DEFAULT_SPLIT_MANIFEST) -> dict[str, list[dict[str, Any]]]:
    """Return ONLY `dev_items` grouped by benchmark name (`confirmation_items` never returned!)."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_bm: dict[str, list[dict[str, Any]]] = {}
    for item in data.get("dev_items", []):
        bm = str(item.get("benchmark", item.get("dataset", "unknown")))
        by_bm.setdefault(bm, []).append(item)
    return by_bm


def assert_no_confirmation_overlap(ids: list[str], manifest_path: Path = DEFAULT_SPLIT_MANIFEST) -> None:
    sealed, mhash = load_sealed_confirmation_keys(manifest_path)
    overlap = sealed.intersection(str(x) for x in ids)
    if overlap:
        raise RuntimeError(
            f"ANTI-LEAKAGE VIOLATION: {len(overlap)} dev/train IDs overlap sealed confirmation manifest ({mhash[:12]}): "
            f"{sorted(overlap)[:5]}"
        )


def extract_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m_box = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m_box:
        raw = m_box[-1].replace(",", "").strip()
        m_n = re.search(r"-?\d+(?:\.\d+)?", raw)
        if m_n:
            return m_n.group(0)
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def extract_boxed_or_last_math(text: str) -> str:
    boxes = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    if boxes:
        return boxes[-1].strip()
    m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("$")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:64] if lines else ""


def math_answers_equivalent(pred: str, gold: str) -> bool:
    p = str(pred).strip().replace("$", "").replace(",", "").replace(" ", "")
    g = str(gold).strip().replace("$", "").replace(",", "").replace(" ", "")
    if not p or not g:
        return False
    if p == g:
        return True
    try:
        if abs(float(p) - float(g)) <= 1e-6:
            return True
    except ValueError:
        pass
    try:
        import sympy as sp
        ep = sp.simplify(sp.sympify(p.replace("^", "**").replace(r"\frac", "")))
        eg = sp.simplify(sp.sympify(g.replace("^", "**").replace(r"\frac", "")))
        return bool(sp.simplify(ep - eg) == 0)
    except Exception:
        return False


def format_chat_prompt(tokenizer: Any, user_msg: str) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def greedy_generate(model: Any, tokenizer: Any, prompt_text: str, max_new_tokens: int = 384) -> tuple[str, int, float]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])
    t0 = time.perf_counter()
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_ids = out[0, prompt_len:]
    n_gen = int(gen_ids.shape[0])
    return tokenizer.decode(gen_ids, skip_special_tokens=True), n_gen, dt


@torch.no_grad()
def eval_chat_retention(
    model: Any,
    tokenizer: Any,
    base_logits_cache: list[torch.Tensor] | None = None,
    probes: list[tuple[str, str]] = HELDOUT_CHAT_PROBES,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Compute answer-only NLL and exact token-level KL(p_base || p_cand) on disjoint chat probes."""
    device = next(model.parameters()).device
    model.eval()
    nlls: list[float] = []
    kls: list[float] = []
    captured: list[torch.Tensor] = []

    for idx, (u_msg, a_msg) in enumerate(probes):
        p_txt = format_chat_prompt(tokenizer, u_msg)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(a_msg, add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        lbl = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device=device)
        out = model(input_ids=full, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = lbl[:, 1:]
        mask = targets != -100
        sel = logits[mask]
        tgt = targets[mask]
        nlls.append(float(F.cross_entropy(sel, tgt).item()))
        log_p_cand = F.log_softmax(sel, dim=-1)
        if base_logits_cache is not None:
            ref = base_logits_cache[idx].to(device=device, dtype=torch.float32)
            p_base = F.softmax(ref, dim=-1)
            log_p_base = F.log_softmax(ref, dim=-1)
            kl = float((p_base * (log_p_base - log_p_cand)).sum(dim=-1).mean().item())
            kls.append(max(0.0, kl))
        else:
            captured.append(sel.detach().cpu().to(torch.float16))
            kls.append(0.0)

    return {
        "mean_nll": round(float(np.mean(nlls)), 5),
        "mean_kl_vs_base": round(float(np.mean(kls)), 6),
        "max_kl_vs_base": round(float(np.max(kls)), 6),
    }, (base_logits_cache if base_logits_cache is not None else captured)


@torch.no_grad()
def eval_wikitext_ppl(model: Any, tokenizer: Any, texts: list[str], seq_len: int = 256, n_chunks: int = 16) -> float:
    device = next(model.parameters()).device
    joined = "\n\n".join(t for t in texts if t.strip())
    ids = tokenizer(joined, add_special_tokens=False)["input_ids"]
    losses: list[float] = []
    for i in range(n_chunks):
        s = i * seq_len
        e = s + seq_len + 1
        if e > len(ids):
            break
        chunk = torch.tensor([ids[s:e]], dtype=torch.long, device=device)
        out = model(input_ids=chunk[:, :-1], use_cache=False)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), chunk[:, 1:].reshape(-1))
        losses.append(float(loss.item()))
    return round(float(np.exp(np.mean(losses))), 4) if losses else float("nan")
