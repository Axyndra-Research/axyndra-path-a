"""Expanded zero-leakage verifiable RLVR training pool builder (`path_a/rlvr/expanded_pools.py`).

Builds `data/expanded_rlvr_pool_v1.json` + `data/expanded_rlvr_pool_v1_manifest.json`
for scaled Path A v1.0 RLVR (`PA-E006`, 400–500+ updates) using strictly training splits
plus deterministic programmatic Python/math/logic synthesis, with a HARD decontamination
filter against:
  1. All 1,609 `confirmation_items` in `split_manifest.json`
  2. All `dev_items` in `split_manifest.json`
  3. All 500 items in `HuggingFaceH4/MATH-500` `test`
  4. All 164 items in `openai/openai_humaneval` `test`
  5. All items in `google-research-datasets/mbpp` (`full` + `sanitized`) `test`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST, extract_boxed_or_last_math, extract_gsm8k_number
from path_a.rlvr.verifiers import generate_synthetic_l35_math_tasks

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_POOL = REPO_ROOT / "data" / "expanded_rlvr_pool_v1.json"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "data" / "expanded_rlvr_pool_v1_manifest.json"


def normalize_text(text: str) -> str:
    """Canonical lowercase alphanumeric+space normalization for exact/near-duplicate blocking."""
    s = re.sub(r"\s+", " ", str(text).strip().lower())
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _parse_math_level(raw_level: Any) -> int:
    m = re.search(r"(\d)", str(raw_level))
    return int(m.group(1)) if m else 0


def build_decontamination_blocklists(
    manifest_path: Path = DEFAULT_SPLIT_MANIFEST,
) -> tuple[set[str], set[str]]:
    """Return `(blocked_ids, blocked_normalized_texts)` covering ALL sealed, dev, and external eval sets."""
    from datasets import load_dataset

    blocked_ids: set[str] = set()
    blocked_texts: set[str] = set()

    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for part in ("confirmation_items", "dev_items"):
            for it in man.get(part, []):
                if it.get("item_id"):
                    blocked_ids.add(str(it["item_id"]))
                if it.get("benchmark") and it.get("metadata", {}).get("task_id") is not None:
                    blocked_ids.add(f"{it['benchmark']}:{it['metadata']['task_id']}")
                prompt_txt = str(it.get("prompt", ""))
                n_p = normalize_text(prompt_txt)
                if len(n_p) >= 20:
                    blocked_texts.add(n_p)
                # For GSM8K/MBPP prompts, also block the raw question body if present
                for key in ("question", "problem"):
                    if key in it.get("metadata", {}):
                        nq = normalize_text(it["metadata"][key])
                        if len(nq) >= 20:
                            blocked_texts.add(nq)

    # MATH-500 test (all 500)
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for ex in m500:
        if ex.get("unique_id"):
            blocked_ids.add(str(ex["unique_id"]))
        np = normalize_text(ex["problem"])
        if len(np) >= 15:
            blocked_texts.add(np)

    # HumanEval test (all 164)
    he = load_dataset("openai/openai_humaneval", split="test")
    for ex in he:
        blocked_ids.add(str(ex.get("task_id", "")))
        ep = str(ex.get("entry_point", "")).strip()
        np = normalize_text(ex["prompt"])
        if len(np) >= 20:
            blocked_texts.add(np)
        if ep:
            blocked_ids.add(f"humaneval_ep:{ep}")

    # MBPP test (both full and sanitized)
    for cfg in ("full", "sanitized"):
        try:
            mb_test = load_dataset("google-research-datasets/mbpp", cfg, split="test")
        except Exception:
            continue
        for ex in mb_test:
            blocked_ids.add(f"mbpp:{ex['task_id']}")
            txt_field = ex.get("text") or ex.get("prompt") or ""
            nt = normalize_text(txt_field)
            if len(nt) >= 20:
                blocked_texts.add(nt)

    return blocked_ids, blocked_texts


def _generate_programmatic_python_tasks(n: int = 300, seed: int = 20261223) -> list[dict[str, Any]]:
    """Deterministic unit-tested Python algorithm/data-structure synthesis tasks."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(n):
        kind = i % 6
        if kind == 0:
            k = rng.randint(2, 6)
            fn = f"sum_multiples_mod_{i}"
            prompt = f"Write a Python function `{fn}(nums)` that returns the sum of integers in `nums` divisible by {k} and strictly positive."
            tests = [
                f"assert {fn}([]) == 0",
                f"assert {fn}([-{k}, 0, {k}, {2*k}, {k+1}]) == {3*k}",
                f"assert {fn}([{3*k}, {4*k}, -{2*k}, 1]) == {7*k}",
            ]
        elif kind == 1:
            sep = rng.choice(["-", "_", ":"])
            fn = f"normalize_slug_{i}"
            prompt = (
                f"Write a Python function `{fn}(s)` that strips leading/trailing whitespace, lowercases `s`, "
                f"splits on whitespace, and joins non-empty tokens with '{sep}'."
            )
            tests = [
                f"assert {fn}('  Hello   World  ') == 'hello{sep}world'",
                f"assert {fn}('') == ''",
                f"assert {fn}('A\\tB\\nC') == 'a{sep}b{sep}c'",
            ]
        elif kind == 2:
            w = rng.randint(2, 4)
            fn = f"window_max_sums_{i}"
            prompt = (
                f"Write a Python function `{fn}(nums)` returning the maximum sum of any contiguous subarray of length {w}. "
                f"Return `None` if `len(nums) < {w}`."
            )
            arr = [rng.randint(-9, 15) for _ in range(w + 4)]
            best = max(sum(arr[j : j + w]) for j in range(len(arr) - w + 1))
            tests = [
                f"assert {fn}({arr[:w-1]}) is None",
                f"assert {fn}({arr}) == {best}",
                f"assert {fn}({[2]*w}) == {2*w}",
            ]
        elif kind == 3:
            fn = f"invert_dict_lists_{i}"
            prompt = (
                f"Write a Python function `{fn}(mapping)` that maps each value in `mapping` to a sorted list of all keys having that value."
            )
            tests = [
                f"assert {fn}({{'b': 1, 'a': 1, 'c': 2}}) == {{1: ['a', 'b'], 2: ['c']}}",
                f"assert {fn}({{}}) == {{}}",
            ]
        elif kind == 4:
            lo = rng.randint(-10, 0)
            hi = rng.randint(5, 25)
            fn = f"clamp_and_square_{i}"
            prompt = (
                f"Write a Python function `{fn}(nums)` that clamps each number in `nums` to `[{lo}, {hi}]` "
                f"and returns the list of clamped values squared."
            )
            tests = [
                f"assert {fn}([{lo - 5}, 0, {hi + 5}]) == [{lo*lo}, 0, {hi*hi}]",
                f"assert {fn}([]) == []",
            ]
        else:
            fn = f"count_distinct_pairs_{i}"
            target = rng.randint(4, 15)
            prompt = (
                f"Write a Python function `{fn}(nums)` that returns the count of unordered pairs `(a, b)` of distinct values in `nums` "
                f"(each value considered once) such that `a + b == {target}`."
            )
            sample = [1, 2, target - 1, target - 2, target // 2, target // 2, 100]
            uniq = sorted(set(sample))
            cnt = sum(1 for ai in range(len(uniq)) for bi in range(ai + 1, len(uniq)) if uniq[ai] + uniq[bi] == target)
            tests = [
                f"assert {fn}({sample}) == {cnt}",
                f"assert {fn}([]) == 0",
            ]
        tasks.append({
            "task_id": f"synth_code:{i}",
            "domain": "python_code",
            "source": "programmatic_synth_code",
            "prompt_user": f"Write only valid Python code inside a ```python``` block.\n\n{prompt}\n\nExample check:\n{tests[0]}",
            "raw_problem": prompt,
            "max_new_tokens": 384,
            "gold": "",
            "extra": {"test_list": tests, "setup_code": ""},
        })
    return tasks


def _generate_symbolic_logic_tasks(n: int = 300, seed: int = 20261224) -> list[dict[str, Any]]:
    """Deterministic verified symbolic logic, base-conversion, set-cardinality, and boolean tasks expecting \\boxed{...}."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # Inclusion-exclusion 3 sets
            a, b, c = rng.randint(25, 60), rng.randint(25, 60), rng.randint(25, 60)
            ab, bc, ac = rng.randint(8, 20), rng.randint(8, 20), rng.randint(8, 20)
            abc = rng.randint(2, min(ab, bc, ac))
            ans = a + b + c - ab - bc - ac + abc
            prob = (
                f"In a survey, |A|={a}, |B|={b}, |C|={c}, |A∩B|={ab}, |B∩C|={bc}, |A∩C|={ac}, "
                f"and |A∩B∩C|={abc}. Compute |A∪B∪C|."
            )
        elif kind == 1:
            # Base conversion sum
            b1 = rng.choice([2, 3, 4, 5, 6, 8])
            b2 = rng.choice([3, 4, 5, 7, 8, 9])
            v1 = rng.randint(15, 120)
            v2 = rng.randint(15, 120)
            def _to_base(val: int, base: int) -> str:
                digits = []
                n0 = val
                while n0 > 0:
                    digits.append(str(n0 % base))
                    n0 //= base
                return "".join(reversed(digits)) or "0"
            ans = v1 + v2
            prob = f"Convert { _to_base(v1, b1) }_{b1} and { _to_base(v2, b2) }_{b2} to base 10 and find their sum."
        elif kind == 2:
            # Linear recurrence term
            c1 = rng.randint(1, 3)
            c2 = rng.randint(-2, 3)
            if c2 == 0:
                c2 = 1
            a0, a1 = rng.randint(1, 5), rng.randint(1, 6)
            k = rng.randint(5, 8)
            seq = [a0, a1]
            for _ in range(k - 1):
                seq.append(c1 * seq[-1] + c2 * seq[-2])
            ans = seq[k]
            prob = (
                f"A sequence satisfies a_0 = {a0}, a_1 = {a1}, and a_n = {c1}*a_(n-1) + ({c2})*a_(n-2) "
                f"for n >= 2. Compute a_{k}."
            )
        else:
            # Counting divisors of n
            primes = [2, 3, 5, 7, 11]
            chosen = rng.sample(primes, 3)
            exps = [rng.randint(1, 3) for _ in range(3)]
            val = 1
            ans = 1
            for p, e in zip(chosen, exps):
                val *= p**e
                ans *= (e + 1)
            prob = f"How many positive integer divisors does {val} have?"
        tasks.append({
            "task_id": f"symbolic_logic:{i}",
            "domain": "symbolic_logic",
            "source": "symbolic_logic_synth",
            "prompt_user": f"Solve concisely step by step and put your final answer inside \\boxed{{...}}.\n\n{prob}",
            "raw_problem": prob,
            "max_new_tokens": 512,
            "gold": str(ans),
            "extra": {"style": "boxed", "eval_cap": 384, "sweet_cap": 300},
        })
    return tasks


def build_expanded_rlvr_pool(
    *,
    manifest_path: Path = DEFAULT_SPLIT_MANIFEST,
    out_pool: Path = DEFAULT_OUT_POOL,
    out_manifest: Path = DEFAULT_OUT_MANIFEST,
    max_math_l35: int = 4500,
    max_gsm8k: int = 3500,
    n_synth_math: int = 400,
    n_synth_code: int = 300,
    n_symbolic_logic: int = 300,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Assemble, decontaminate, assert 0 overlaps, and persist expanded RLVR pool v1."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    rng = random.Random(seed)
    blocked_ids, blocked_texts = build_decontamination_blocklists(manifest_path)

    candidates: list[dict[str, Any]] = []

    # 1. Competition MATH L3-L5 train (DigitalLearningGmbH/MATH-lighteval)
    ds_math = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    math_rows = list(ds_math)
    rng.shuffle(math_rows)
    n_math = 0
    for idx, ex in enumerate(math_rows):
        if n_math >= max_math_l35:
            break
        lvl = _parse_math_level(ex.get("level", ""))
        if lvl < 3:
            continue
        ans = extract_boxed_or_last_math(str(ex.get("solution", "")))
        if not ans:
            continue
        prob = str(ex["problem"])
        candidates.append({
            "task_id": f"math_lighteval_train:{idx}",
            "domain": "math_l35",
            "source": "DigitalLearningGmbH/MATH-lighteval:train",
            "prompt_user": f"Solve concisely step by step and put your final answer inside \\boxed{{...}}.\n\n{prob}",
            "raw_problem": prob,
            "max_new_tokens": 896,
            "gold": ans,
            "extra": {"style": "boxed", "eval_cap": 512, "sweet_cap": 420, "level": lvl, "type": str(ex.get("type", ""))},
        })
        n_math += 1

    # 2. GSM8K train (longer multi-step reasoning preferred)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    gsm_idxs = [i for i in range(len(ds_gsm)) if len(str(ds_gsm[i]["answer"])) >= 280]
    rng.shuffle(gsm_idxs)
    for i in gsm_idxs[:max_gsm8k]:
        ex = ds_gsm[i]
        gold = extract_gsm8k_number(str(ex["answer"]))
        if not gold:
            continue
        q = str(ex["question"])
        candidates.append({
            "task_id": f"gsm8k_train:{i}",
            "domain": "gsm8k_hard",
            "source": "openai/gsm8k:train",
            "prompt_user": f"Solve step by step concisely and finish with '#### <number>'.\n\n{q}",
            "raw_problem": q,
            "max_new_tokens": 512,
            "gold": gold,
            "extra": {"style": "gsm8k", "eval_cap": 384, "sweet_cap": 300},
        })

    # 3. MBPP full/sanitized train + validation + prompt (strictly NO test!)
    seen_mbpp: set[int] = set()
    for cfg, splits in (("full", ("train", "validation", "prompt")), ("sanitized", ("train", "validation", "prompt"))):
        for sp in splits:
            ds_mb = load_dataset("google-research-datasets/mbpp", cfg, split=sp)
            for ex in ds_mb:
                tid = int(ex["task_id"])
                if tid in seen_mbpp:
                    continue
                seen_mbpp.add(tid)
                tests = list(ex.get("test_list", []))
                if not tests:
                    continue
                raw_p = str(ex.get("text") or ex.get("prompt") or "").strip()
                if not raw_p:
                    continue
                raw_setup = ex.get("test_setup_code")
                if raw_setup is None:
                    raw_setup = "\n".join(ex.get("test_imports", []))
                candidates.append({
                    "task_id": f"mbpp:{tid}",
                    "domain": "python_code",
                    "source": f"google-research-datasets/mbpp:{cfg}:{sp}",
                    "prompt_user": (
                        f"Write only valid Python code inside a ```python``` block solving:\n"
                        f"{raw_p}\n\nMust pass:\n{tests[0]}"
                    ),
                    "raw_problem": raw_p,
                    "max_new_tokens": 384,
                    "gold": "",
                    "extra": {"test_list": tests, "setup_code": str(raw_setup or "")},
                })

    # 4. Deterministic SymPy-verified math, Python code, and symbolic logic
    for mt in generate_synthetic_l35_math_tasks(n=n_synth_math, seed=seed + 1):
        body = mt.prompt_user.split("\n\n", 1)[-1]
        candidates.append({
            "task_id": mt.task_id,
            "domain": "math_l35",
            "source": "sympy_synth_l35",
            "prompt_user": mt.prompt_user,
            "raw_problem": body,
            "max_new_tokens": mt.max_new_tokens,
            "gold": mt.gold,
            "extra": dict(mt.extra),
        })
    candidates.extend(_generate_programmatic_python_tasks(n=n_synth_code, seed=seed + 2))
    candidates.extend(_generate_symbolic_logic_tasks(n=n_symbolic_logic, seed=seed + 3))

    # Hard decontamination + within-pool deduplication
    kept: list[dict[str, Any]] = []
    removed_id = 0
    removed_text = 0
    removed_dup = 0
    seen_norm: set[str] = set()
    for row in candidates:
        tid = str(row["task_id"])
        nr = normalize_text(row["raw_problem"])
        np = normalize_text(row["prompt_user"])
        if tid in blocked_ids:
            removed_id += 1
            continue
        if nr in blocked_texts or np in blocked_texts:
            removed_text += 1
            continue
        if nr in seen_norm:
            removed_dup += 1
            continue
        seen_norm.add(nr)
        kept.append(row)

    # Post-filter sanity assertion: EXACTLY 0 overlaps allowed
    overlap_after = 0
    for row in kept:
        if str(row["task_id"]) in blocked_ids:
            overlap_after += 1
        if normalize_text(row["raw_problem"]) in blocked_texts:
            overlap_after += 1
    if overlap_after != 0:
        raise RuntimeError(f"DECONTAMINATION FAILURE: {overlap_after} overlaps remained!")

    rng.shuffle(kept)
    out_pool.parent.mkdir(parents=True, exist_ok=True)
    pool_bytes = json.dumps(kept, ensure_ascii=False).encode("utf-8")
    out_pool.write_bytes(pool_bytes)

    domain_counts = dict(sorted(Counter(r["domain"] for r in kept).items()))
    source_counts = dict(sorted(Counter(r["source"] for r in kept).items()))
    manifest = {
        "pool_file": str(out_pool),
        "pool_sha256": hashlib.sha256(pool_bytes).hexdigest(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_candidates": len(candidates),
        "total_kept": len(kept),
        "removed_blocked_id": removed_id,
        "removed_blocked_text": removed_text,
        "removed_duplicate": removed_dup,
        "overlap_count_after_filter": overlap_after,
        "blocklist_ids": len(blocked_ids),
        "blocklist_texts": len(blocked_texts),
        "domain_counts": domain_counts,
        "source_counts": source_counts,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage expanded RLVR pool v1")
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out-pool", default=str(DEFAULT_OUT_POOL))
    ap.add_argument("--out-manifest", default=str(DEFAULT_OUT_MANIFEST))
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    man = build_expanded_rlvr_pool(
        manifest_path=Path(args.manifest),
        out_pool=Path(args.out_pool),
        out_manifest=Path(args.out_manifest),
        seed=args.seed,
    )
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
