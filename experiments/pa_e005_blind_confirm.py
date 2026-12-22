"""PA-E005: ONE-SHOT Blind Confirmation across 1,609 Sealed Items + 363 Held-Out External Items.

STRICT SCIENTIFIC GUARANTEES:
  - Verifies `manifest_sha256 == fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143`
    and exact `confirmation_items` counts: `1,269 gsm8k`, `220 mbpp`, `120 arc_agi_1` (`1,609` total).
  - Adds strictly held-out external suites (zero overlap with all dev slices):
      * `math500_confirm`: 150 L3–L5 problems disjoint from the 30 dev items in `PA-E000..PA-E004`
      * `humaneval_confirm`: remaining 129 items (`test[35:]`)
      * `overwrite_confirm`: 84 unseen `ORION-E003` queries (`1K/4K/8K`, `seed=20269999`, `d in {1,2,4,6}`)
  - Fast left-padded batched Pass-1 greedy generation (`do_sample=False`), followed by Tier B
    escalation ONLY on failing/truncated items (`visible_tests` ONLY for code repair!).
  - Asserts `0` `tx_memory` false positives across ALL `1,888` non-ledger blind prompts!
  - Reports exact Wilson 95% CIs and paired two-sided McNemar exact p-values vs `base_only`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import (
    DEFAULT_SPLIT_MANIFEST,
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    format_chat_prompt,
    load_sealed_confirmation_keys,
    math_answers_equivalent,
)
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
)
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.models.qwen4_hybrid import enable_qwen4_safe_fp8_backward
from path_a.rlvr.lora import (
    inject_lora,
    load_lora_checkpoint,
    lora_disabled,
    merge_lora_weights,
    unmerge_lora_weights,
)
from path_a.runtime.code_tool import solve_math_with_escalation, verify_and_repair_code
from path_a.runtime.transactional_memory import detect_and_resolve_state_query

EXPECTED_MANIFEST_SHA256 = "fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143"
LEAD4_RE = re.compile(r"^\s*(\d{4})(?!\d)")


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_mcnemar_exact(base_bits: list[int], cand_bits: list[int]) -> dict[str, Any]:
    assert len(base_bits) == len(cand_bits)
    b = sum(1 for x, y in zip(base_bits, cand_bits) if x == 1 and y == 0)  # base right, cand wrong
    c = sum(1 for x, y in zip(base_bits, cand_bits) if x == 0 and y == 1)  # base wrong, cand right
    if b + c == 0:
        return {"b_base_only": 0, "c_cand_only": 0, "p_two_sided": 1.0}
    pval = float(binomtest(c, b + c, p=0.5, alternative="two-sided").pvalue)
    return {"b_base_only": b, "c_cand_only": c, "p_two_sided": round(pval, 6) if pval >= 1e-6 else float(f"{pval:.3e}")}


def parse_arc_grid(text: str, out_shape: tuple[int, int] | None = None) -> list[list[int]]:
    """Extract a 2D integer grid of digits 0-9 from raw LLM output."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    # Collect contiguous blocks of digit rows (digits alone or space-separated single digits)
    digit_rows: list[list[int]] = []
    blocks: list[list[list[int]]] = []
    for ln in lines:
        if ln.startswith("```"):
            if digit_rows:
                blocks.append(digit_rows)
                digit_rows = []
            continue
        compact = re.sub(r"[\s,|]+", "", ln)
        if compact and compact.isdigit() and len(compact) <= 32:
            # Verify line didn't contain arbitrary prose words
            if re.fullmatch(r"[\d\s,|\[\]]+", ln):
                digit_rows.append([int(ch) for ch in compact])
                continue
        if digit_rows:
            blocks.append(digit_rows)
            digit_rows = []
    if digit_rows:
        blocks.append(digit_rows)
    if not blocks:
        return []
    if out_shape is not None:
        h, w = out_shape
        for blk in reversed(blocks):
            if len(blk) == h and all(len(r) == w for r in blk):
                return blk
    return blocks[-1]


def score_arc_grid(pred: list[list[int]], gold: list[list[int]]) -> tuple[int, float]:
    if not gold:
        return 0, 0.0
    exact = int(pred == gold)
    h, w = len(gold), len(gold[0])
    if len(pred) != h or any(len(r) != w for r in pred):
        return exact, 0.0
    match = sum(int(pred[r][c] == gold[r][c]) for r in range(h) for c in range(w))
    return exact, match / float(max(1, h * w))


def _extract_visible_humaneval_tests(prompt_code: str, entry_point: str) -> list[str]:
    import ast
    lines = prompt_code.splitlines()
    tests: list[str] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(">>>") and entry_point in s:
            expr = s[3:].strip()
            if i + 1 < len(lines):
                expected = lines[i + 1].strip()
                if expected and not expected.startswith((">>>", '"""', "'''")):
                    try:
                        ast.parse(f"assert ({expr}) == ({expected})")
                        tests.append(f"assert ({expr}) == ({expected})")
                    except SyntaxError:
                        continue
    return tests[:3]


@torch.no_grad()
def batched_greedy_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int,
) -> tuple[list[str], list[int], int]:
    """Fast left-padded batched greedy generation returning `(texts, gen_token_counts, total_gen_tokens)`."""
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"

    texts: list[str] = []
    lens: list[int] = []
    total_toks = 0
    try:
        for i in range(0, len(prompts), batch_size):
            batch_p = prompts[i : i + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            out_slice = gen[:, in_len:]
            for row in out_slice:
                eos_pos = (row == eos_id).nonzero(as_tuple=True)[0]
                if eos_pos.numel() > 0:
                    trimmed = row[: int(eos_pos[0].item())]
                else:
                    trimmed = row
                nt = int(trimmed.shape[0])
                lens.append(nt)
                total_toks += nt
                texts.append(tokenizer.decode(trimmed, skip_special_tokens=True))
            del enc, gen, out_slice
    finally:
        tokenizer.padding_side = orig_side
    return texts, lens, total_toks


@dataclass
class ArmSpec:
    name: str
    ckpt_path: str  # "" means base model (no LoRA)
    use_tx_memory: bool
    use_code_repair: bool
    use_math_esc: bool


def _build_arms(preset: str, ckpt_primary: str, ckpt_alt: str) -> list[ArmSpec]:
    if preset == "4b":
        return [
            ArmSpec("base_only", "", False, False, False),
            ArmSpec("tier_a_anchor", ckpt_primary, False, False, False),
            ArmSpec("full_stack_anchor", ckpt_primary, True, True, True),
            ArmSpec("full_stack_noanchor", ckpt_alt, True, True, True),
        ]
    if preset == "14b":
        return [
            ArmSpec("base_only", "", False, False, False),
            ArmSpec("tier_a_v2", ckpt_primary, False, False, False),
            ArmSpec("full_stack_v2", ckpt_primary, True, True, True),
        ]
    if preset == "35b":
        return [
            ArmSpec("base_only", "", False, False, False),
            ArmSpec("full_stack_base_35b", "", True, True, True),
        ]
    raise ValueError(f"Unknown preset: {preset}")


def _eval_suite_for_arm(
    arm: ArmSpec,
    model: Any,
    tokenizer: Any,
    gsm_items: list[dict[str, Any]],
    mbpp_items: list[dict[str, Any]],
    arc_items: list[dict[str, Any]],
    math_confirm: list[dict[str, Any]],
    he_confirm: list[dict[str, Any]],
    ow_sel: list[Any],
    *,
    batch_size: int,
    pass1_cache: dict[str, tuple[list[str], list[int], int]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    t0 = time.perf_counter()
    tot_tokens = 0
    tot_tools = 0
    tot_esc = 0
    fp_tx_hits = 0

    def _single_gen(prompt_text: str, max_new: int) -> tuple[str, int, float]:
        ts = time.perf_counter()
        txts, ls, _ = batched_greedy_generate(model, tokenizer, [prompt_text], max_new_tokens=max_new, batch_size=1)
        return txts[0], ls[0], time.perf_counter() - ts

    # ---- Check zero false positives on ALL 1,888 non-ledger prompts ----
    if arm.use_tx_memory:
        for it in gsm_items:
            if detect_and_resolve_state_query(it["prompt"]) is not None:
                fp_tx_hits += 1
        for it in mbpp_items:
            if detect_and_resolve_state_query(it["prompt"]) is not None:
                fp_tx_hits += 1
        for it in arc_items:
            if detect_and_resolve_state_query(it["prompt"]) is not None:
                fp_tx_hits += 1
        for ex in math_confirm:
            if detect_and_resolve_state_query(ex["problem"]) is not None:
                fp_tx_hits += 1
        for ex in he_confirm:
            if detect_and_resolve_state_query(ex["prompt"]) is not None:
                fp_tx_hits += 1
        if fp_tx_hits > 0:
            raise RuntimeError(f"TX_MEMORY FALSE POSITIVE VIOLATION in {arm.name}: {fp_tx_hits} non-ledger hits!")

    # ---- 1. GSM8K Confirm (1,269) ----
    if pass1_cache is not None and "gsm8k" in pass1_cache:
        gsm_txts, gsm_lens, gt = pass1_cache["gsm8k"]
        print(f"  [{arm.name}] GSM8K pass-1: reused cached outputs (tok={gt})", flush=True)
    else:
        gsm_prompts = [format_chat_prompt(tokenizer, it["prompt"]) for it in gsm_items]
        gsm_txts, gsm_lens, gt = batched_greedy_generate(model, tokenizer, gsm_prompts, max_new_tokens=384, batch_size=batch_size)
        if pass1_cache is not None:
            pass1_cache["gsm8k"] = (gsm_txts, gsm_lens, gt)
    tot_tokens += gt
    gsm_bits: list[int] = []
    gsm_esc = 0
    gsm_trunc = 0
    for it, txt, nt in zip(gsm_items, gsm_txts, gsm_lens):
        gold = str(it["reference"]["gold_number"])
        trunc = nt >= 384
        gsm_trunc += int(trunc)
        ans = extract_gsm8k_number(txt)
        if arm.use_math_esc and (trunc or not ans.strip()):
            m_res = solve_math_with_escalation(model, tokenizer, it["prompt"], format_hint="number", max_new_tokens=384, timeout_s=3.0, generate_fn=_single_gen)
            tot_tools += m_res["tool_calls"]; tot_tokens += m_res["extra_tokens"]; tot_esc += 1; gsm_esc += 1
            if torch.cuda.is_available() and gsm_esc % 25 == 0:
                torch.cuda.empty_cache()
            if m_res["ok"]:
                ans = m_res["answer"]
        gsm_bits.append(int(math_answers_equivalent(ans, gold)))
    print(f"  [{arm.name}] GSM8K: {sum(gsm_bits)}/{len(gsm_bits)} ({sum(gsm_bits)/len(gsm_bits):.4f}) trunc={gsm_trunc} esc={gsm_esc}", flush=True)

    # ---- 2. MBPP Confirm (220) — visible test_list[0] ONLY for repair; ALL tests for scoring ----
    if pass1_cache is not None and "mbpp" in pass1_cache:
        mbpp_txts, _, mt = pass1_cache["mbpp"]
        print(f"  [{arm.name}] MBPP pass-1: reused cached outputs (tok={mt})", flush=True)
    else:
        mbpp_prompts = [format_chat_prompt(tokenizer, it["prompt"]) for it in mbpp_items]
        mbpp_txts, mbpp_lens, mt = batched_greedy_generate(model, tokenizer, mbpp_prompts, max_new_tokens=384, batch_size=batch_size)
        if pass1_cache is not None:
            pass1_cache["mbpp"] = (mbpp_txts, mbpp_lens, mt)
    tot_tokens += mt
    mbpp_bits: list[int] = []
    mbpp_rep = 0
    for it, txt in zip(mbpp_items, mbpp_txts):
        all_tests = list(it["reference"]["test_list"])
        setup = "\n".join(it["reference"].get("test_imports", []))
        cand_txt = txt
        if arm.use_code_repair and all_tests:
            rep = verify_and_repair_code(
                model, tokenizer, it["prompt"], txt, all_tests[:1],
                setup_code=setup, max_new_tokens=384, max_repairs=1, timeout_s=3.0, generate_fn=_single_gen,
            )
            tot_tools += rep["tool_calls"]; tot_tokens += rep["extra_tokens"]
            if rep["repaired"]:
                cand_txt = rep["final_response"]; mbpp_rep += 1; tot_esc += 1
        res = evaluate_python_tests(extract_python_code(cand_txt), all_tests, setup_code=setup, timeout_s=3.0)
        mbpp_bits.append(int(res["passed_all"]))
    print(f"  [{arm.name}] MBPP: {sum(mbpp_bits)}/{len(mbpp_bits)} ({sum(mbpp_bits)/len(mbpp_bits):.4f}) rep={mbpp_rep}", flush=True)

    # ---- 3. ARC-AGI-1 Confirm (120) — pure zero-shot grid reasoning ----
    if pass1_cache is not None and "arc" in pass1_cache:
        arc_txts, _, at = pass1_cache["arc"]
        print(f"  [{arm.name}] ARC-AGI-1 pass-1: reused cached outputs (tok={at})", flush=True)
    else:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        arc_bs = 1
        arc_prompts = [format_chat_prompt(tokenizer, it["prompt"]) for it in arc_items]
        arc_txts, arc_lens, at = batched_greedy_generate(model, tokenizer, arc_prompts, max_new_tokens=384, batch_size=arc_bs)
        if pass1_cache is not None:
            pass1_cache["arc"] = (arc_txts, arc_lens, at)
    tot_tokens += at
    arc_bits: list[int] = []
    arc_cell_accs: list[float] = []
    for it, txt in zip(arc_items, arc_txts):
        gold_grid = it["reference"]["gold_grid"]
        osh = tuple(it.get("metadata", {}).get("out_shape", ()))
        shape_arg = (int(osh[0]), int(osh[1])) if len(osh) == 2 else None
        pred_grid = parse_arc_grid(txt, out_shape=shape_arg)
        ex_ok, c_acc = score_arc_grid(pred_grid, gold_grid)
        arc_bits.append(ex_ok)
        arc_cell_accs.append(c_acc)
    print(f"  [{arm.name}] ARC-AGI-1: {sum(arc_bits)}/{len(arc_bits)} ({sum(arc_bits)/len(arc_bits):.4f}) cell={sum(arc_cell_accs)/max(1,len(arc_cell_accs)):.4f}", flush=True)

    # ---- 4. MATH-500 Held-Out L3–L5 (150, strictly disjoint from 30 dev) ----
    m_user = [f"Solve carefully and give your final answer inside \\boxed{{...}}.\n\n{ex['problem']}" for ex in math_confirm]
    if pass1_cache is not None and "math" in pass1_cache:
        m_txts, m_lens, mgt = pass1_cache["math"]
        print(f"  [{arm.name}] MATH-500 pass-1: reused cached outputs (tok={mgt})", flush=True)
    else:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        m_prompts = [format_chat_prompt(tokenizer, u) for u in m_user]
        m_txts, m_lens, mgt = batched_greedy_generate(model, tokenizer, m_prompts, max_new_tokens=512, batch_size=max(2, batch_size // 2))
        if pass1_cache is not None:
            pass1_cache["math"] = (m_txts, m_lens, mgt)
    tot_tokens += mgt
    math_bits: list[int] = []
    math_esc = 0
    math_trunc = 0
    for u, ex, txt, nt in zip(m_user, math_confirm, m_txts, m_lens):
        trunc = nt >= 512
        math_trunc += int(trunc)
        ans = extract_boxed_or_last_math(txt)
        if arm.use_math_esc and (trunc or not ans.strip()):
            m_res = solve_math_with_escalation(model, tokenizer, u, format_hint="math", max_new_tokens=384, timeout_s=3.0, generate_fn=_single_gen)
            tot_tools += m_res["tool_calls"]; tot_tokens += m_res["extra_tokens"]; tot_esc += 1; math_esc += 1
            if torch.cuda.is_available() and math_esc % 25 == 0:
                torch.cuda.empty_cache()
            if m_res["ok"]:
                ans = m_res["answer"]
        math_bits.append(int(math_answers_equivalent(ans, str(ex["answer"]))))
    print(f"  [{arm.name}] MATH-500 confirm: {sum(math_bits)}/{len(math_bits)} ({sum(math_bits)/len(math_bits):.4f}) trunc={math_trunc} esc={math_esc}", flush=True)

    # ---- 5. HumanEval Held-Out (129, test[35:]) — public doctests ONLY for repair; hidden check() for scoring ----
    he_user = [f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}" for ex in he_confirm]
    if pass1_cache is not None and "he" in pass1_cache:
        he_txts, _, hgt = pass1_cache["he"]
        print(f"  [{arm.name}] HumanEval pass-1: reused cached outputs (tok={hgt})", flush=True)
    else:
        he_prompts = [format_chat_prompt(tokenizer, u) for u in he_user]
        he_txts, he_lens, hgt = batched_greedy_generate(model, tokenizer, he_prompts, max_new_tokens=384, batch_size=batch_size)
        if pass1_cache is not None:
            pass1_cache["he"] = (he_txts, he_lens, hgt)
    tot_tokens += hgt
    he_bits: list[int] = []
    he_rep = 0
    for u, ex, txt in zip(he_user, he_confirm, he_txts):
        vis = _extract_visible_humaneval_tests(ex["prompt"], ex["entry_point"])
        cand_txt = txt
        if arm.use_code_repair and vis:
            rep = verify_and_repair_code(
                model, tokenizer, u, txt, vis,
                max_new_tokens=384, max_repairs=1, timeout_s=3.0, generate_fn=_single_gen,
            )
            tot_tools += rep["tool_calls"]; tot_tokens += rep["extra_tokens"]
            if rep["repaired"]:
                cand_txt = rep["final_response"]; he_rep += 1; tot_esc += 1
        res = evaluate_python_tests(extract_python_code(cand_txt), [ex["test"] + f"\ncheck({ex['entry_point']})"], timeout_s=3.0)
        he_bits.append(int(res["passed_all"]))
    print(f"  [{arm.name}] HumanEval confirm: {sum(he_bits)}/{len(he_bits)} ({sum(he_bits)/len(he_bits):.4f}) rep={he_rep}", flush=True)

    # ---- 6. ORION-E003 Overwrite Confirm (84 unseen queries, 1K/4K/8K, seed=20269999) ----
    ow_bits: list[int] = []
    ow_tx = 0
    ow_by_depth: dict[str, list[int]] = {}
    ow_neural_jobs: list[tuple[int, Any, Any]] = []
    ow_placeholder: list[str] = [""] * sum(len(p.queries) for p in ow_sel)
    idx_cursor = 0
    ow_meta: list[tuple[Any, Any]] = []
    for pr in ow_sel:
        for q in pr.queries:
            assert classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"]
            ow_meta.append((pr, q))
            if arm.use_tx_memory:
                tx = detect_and_resolve_state_query(f"{pr.context_text}\n\n{q.question_text}", max_registers=16)
                if tx is not None:
                    ow_placeholder[idx_cursor] = tx["answer"]
                    ow_tx += 1; tot_tools += 1; tot_esc += 1
                else:
                    ow_neural_jobs.append((idx_cursor, pr, q))
            else:
                ow_neural_jobs.append((idx_cursor, pr, q))
            idx_cursor += 1
    # Run any non-tx queries one at a time (1K-8K prompts)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    for j in range(0, len(ow_neural_jobs), 1):
        chunk = ow_neural_jobs[j : j + 1]
        cps = [format_chat_prompt(tokenizer, f"{pr.context_text}\n\n{q.question_text}") for _, pr, q in chunk]
        cts, _, ogt = batched_greedy_generate(model, tokenizer, cps, max_new_tokens=12, batch_size=len(chunk))
        tot_tokens += ogt
        for (orig_i, _, _), txt in zip(chunk, cts):
            ow_placeholder[orig_i] = txt
    for (pr, q), txt in zip(ow_meta, ow_placeholder):
        m = LEAD4_RE.match(txt.strip())
        pred4 = m.group(1) if m else ""
        lok = int(pred4 == q.gold_code)
        ow_bits.append(lok)
        dk = str(q.overwrite_depth)
        ow_by_depth.setdefault(dk, [0, 0])
        ow_by_depth[dk][0] += lok
        ow_by_depth[dk][1] += 1
    print(f"  [{arm.name}] Overwrite confirm: {sum(ow_bits)}/{len(ow_bits)} ({sum(ow_bits)/len(ow_bits):.4f}) tx={ow_tx}", flush=True)

    def _pack(bits: list[int], **extra) -> dict[str, Any]:
        k, n = sum(bits), len(bits)
        d = {"ok": k, "n": n, "acc": round(k / max(1, n), 4), "wilson_95_ci": wilson_ci_95(k, n)}
        d.update(extra)
        return d

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "arm": arm.name,
        "ckpt": arm.ckpt_path,
        "elapsed_sec": elapsed,
        "total_tokens": tot_tokens,
        "total_tool_calls": tot_tools,
        "total_escalations": tot_esc,
        "tx_memory_false_positives": fp_tx_hits,
        "gsm8k": _pack(gsm_bits, trunc=gsm_trunc, escalated=gsm_esc),
        "mbpp": _pack(mbpp_bits, repaired=mbpp_rep),
        "arc_agi_1": _pack(arc_bits, mean_cell_acc=round(sum(arc_cell_accs) / max(1, len(arc_cell_accs)), 4)),
        "math500_confirm": _pack(math_bits, trunc=math_trunc, escalated=math_esc),
        "humaneval_confirm": _pack(he_bits, repaired=he_rep),
        "overwrite_confirm": _pack(ow_bits, tx_memory_hits=ow_tx, by_depth={k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(ow_by_depth.items())}),
        "peak_vram_gib": vram_snapshot(0)["peak_alloc_gib"] if torch.cuda.is_available() else 0.0,
    }
    bits_map = {
        "gsm8k": gsm_bits,
        "mbpp": mbpp_bits,
        "arc_agi_1": arc_bits,
        "math500_confirm": math_bits,
        "humaneval_confirm": he_bits,
        "overwrite_confirm": ow_bits,
    }
    return summary, bits_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--preset", choices=("4b", "14b", "35b"), required=True)
    ap.add_argument("--ckpt-primary", default="")
    ap.add_argument("--ckpt-alt", default="")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--is-qwen4-fp8", action="store_true")
    ap.add_argument("--merge-lora", action="store_true")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(20261222)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    if args.is_qwen4_fp8:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, 0)

    # 1. Verify sealed manifest integrity strictly BEFORE touching any model!
    manifest_p = Path(args.manifest)
    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    if man.get("manifest_sha256") != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError(f"MANIFEST SHA256 MISMATCH: {man.get('manifest_sha256')} != {EXPECTED_MANIFEST_SHA256}")
    ci = man["confirmation_items"]
    counts = Counter(x["benchmark"] for x in ci)
    if len(ci) != 1609 or counts["gsm8k"] != 1269 or counts["mbpp"] != 220 or counts["arc_agi_1"] != 120:
        raise RuntimeError(f"UNEXPECTED CONFIRMATION COUNTS: len={len(ci)} counts={dict(counts)}")
    gsm_items = [x for x in ci if x["benchmark"] == "gsm8k"]
    mbpp_items = [x for x in ci if x["benchmark"] == "mbpp"]
    arc_items = [x for x in ci if x["benchmark"] == "arc_agi_1"]
    print(f"[{args.run_id}] UNSEALED VERIFIED: {len(ci)} items ({dict(counts)}), sha={EXPECTED_MANIFEST_SHA256[:12]}", flush=True)

    # 2. Load strictly disjoint external confirmation suites
    math_all = load_dataset("HuggingFaceH4/MATH-500", split="test")
    skeys, _ = load_sealed_confirmation_keys(manifest_p)
    math_l35 = [x for x in math_all if int(x.get("level", 5)) >= 3 and str(x.get("unique_id", "")) not in skeys]
    # Exact same first 30 were dev across PA-E000..PA-E004; take strictly disjoint [30:180] = 150 items!
    math_confirm = math_l35[30:180]
    he_confirm = list(load_dataset("openai/openai_humaneval", split="test[35:]"))
    wt_paras = json.loads((REPO_ROOT / "data" / "wikitext2_test_paragraphs.json").read_text(encoding="utf-8"))
    ow_prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096, 8192], n_prompts_per_cell=4, seed=20269999
    )
    ow_sel = [
        p for p in ow_prompts
        if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
        or p.family.startswith("multi_overwrite")
    ]
    print(
        f"[{args.run_id}] External confirm suites: math500={len(math_confirm)} (disjoint from 30 dev), "
        f"humaneval={len(he_confirm)}, overwrite={sum(len(p.queries) for p in ow_sel)} (seed=20269999)",
        flush=True,
    )

    # 3. Load model ONCE
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.is_qwen4_fp8)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if args.is_qwen4_fp8:
        patched = enable_qwen4_safe_fp8_backward()
        print(f"[{args.run_id}] Qwen4 Blackwell safe_bmm_patch={patched}", flush=True)
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(
            args.model, dtype="auto", device_map={"": "cuda:0"}, trust_remote_code=True, use_kernels=False
        )
        suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
        skips = ("experts", "visual", "vision")
    else:
        load_kw: dict[str, Any] = {"device_map": {"": "cuda:0"}, "trust_remote_code": False}
        try:
            import triton  # noqa: F401
        except ImportError:
            load_kw["use_kernels"] = False
        if args.load_4bit:
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
            )
        else:
            load_kw["dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
        suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        skips = ("experts",)

    arms = _build_arms(args.preset, args.ckpt_primary, args.ckpt_alt)
    lora_mods: list[Any] = []
    lora_names: list[str] = []
    init_ckpt = next((a.ckpt_path for a in arms if a.ckpt_path), "")
    if init_ckpt:
        ck_peek = torch.load(Path(init_ckpt), map_location="cpu", weights_only=False)
        sample_e = next(iter(ck_peek["adapters"].values()))
        r, alpha = int(sample_e["r"]), float(sample_e["alpha"])
        del ck_peek
        lora_mods, lora_names = inject_lora(model, target_suffixes=suffixes, r=r, alpha=alpha, skip_substrings=skips)
    model.eval()
    reset_peak_vram(0)

    loaded_ckpt = ""
    is_merged = False
    arms_out: dict[str, Any] = {}
    all_bits: dict[str, dict[str, list[int]]] = {}
    pass1_by_ckpt: dict[str, dict[str, tuple[list[str], list[int], int]]] = {}
    for arm in arms:
        print(f"[{args.run_id}] === Running arm: {arm.name} ===", flush=True)
        p1_cache = pass1_by_ckpt.setdefault(arm.ckpt_path, {})
        if not arm.ckpt_path:
            if is_merged:
                unmerge_lora_weights(lora_mods)
                is_merged = False
            if lora_mods:
                with lora_disabled(lora_mods):
                    summary, bmap = _eval_suite_for_arm(
                        arm, model, tokenizer, gsm_items, mbpp_items, arc_items, math_confirm, he_confirm, ow_sel, batch_size=args.batch_size, pass1_cache=p1_cache
                    )
            else:
                summary, bmap = _eval_suite_for_arm(
                    arm, model, tokenizer, gsm_items, mbpp_items, arc_items, math_confirm, he_confirm, ow_sel, batch_size=args.batch_size, pass1_cache=p1_cache
                )
        else:
            if loaded_ckpt != arm.ckpt_path:
                if is_merged:
                    unmerge_lora_weights(lora_mods)
                    is_merged = False
                load_lora_checkpoint(arm.ckpt_path, lora_mods, lora_names)
                loaded_ckpt = arm.ckpt_path
            if args.merge_lora and not args.load_4bit and not args.is_qwen4_fp8 and not is_merged:
                n_m = merge_lora_weights(model, lora_mods)
                is_merged = n_m > 0
                print(f"  [{arm.name}] Merged {n_m}/{len(lora_mods)} dense LoRA layers for 0% overhead", flush=True)
            summary, bmap = _eval_suite_for_arm(
                arm, model, tokenizer, gsm_items, mbpp_items, arc_items, math_confirm, he_confirm, ow_sel, batch_size=args.batch_size, pass1_cache=p1_cache
            )
        arms_out[arm.name] = summary
        all_bits[arm.name] = bmap

    # Paired exact McNemar p-values vs base_only
    mcnemar: dict[str, dict[str, Any]] = {}
    if "base_only" in all_bits:
        for arm_name, bmap in all_bits.items():
            if arm_name == "base_only":
                continue
            mcnemar[arm_name] = {
                suite: paired_mcnemar_exact(all_bits["base_only"][suite], bmap[suite])
                for suite in bmap
            }

    out_obj = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "model": args.model,
        "preset": args.preset,
        "gpu": gpu_info,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "n_total_blind_items": len(ci) + len(math_confirm) + len(he_confirm) + sum(len(p.queries) for p in ow_sel),
        "arms": arms_out,
        "mcnemar_vs_base_only": mcnemar,
        "item_results": all_bits,
        "split_hygiene": "one_shot_blind_confirmation_zero_tuning",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
