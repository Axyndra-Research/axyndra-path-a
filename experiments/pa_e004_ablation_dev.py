"""PA-E004: Tier B Unified Runtime Leave-One-Out Dev Ablation (`experiments/pa_e004_ablation_dev.py`).

Strictly DEV splits ONLY (0 overlap with the 1,609 sealed `confirmation_items`):
  - GSM8K[:50]
  - MATH-500 dev L3–L5 (30 items)
  - MBPP-Sanitized test[:25] (repair uses **visible prompt tests ONLY**: `test_list[0]`; scoring checks all `test_list`)
  - HumanEval test[:35] (repair uses doctest/prompt asserts ONLY if present; scoring checks hidden `check()`)
  - Overwrite ledger d=1..6 (56 queries, WikiText-2 TEST prose)
  - Optional HotpotQA val[:50] RAG packing check (`--include-rag`) when cached locally

Modes:
  - `matrix="full_7"` (Qwen3-4B):
      base_only, tier_a_rlvr_only, full_stack,
      loo_no_rlvr, loo_no_txmem, loo_no_code_repair, loo_no_math_esc
  - `matrix="core_3"` (Qwen3-14B NF4 & Qwen4-35B-A3B-FP8):
      base_only, tier_a_rlvr_only, full_stack
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import (
    DEFAULT_SPLIT_MANIFEST,
    assert_no_confirmation_overlap,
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
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint
from path_a.runtime.engine import AxyndraInferEngine
from path_a.runtime.router import RuntimeConfig

LEAD4_RE = re.compile(r"^\s*(\d{4})(?!\d)")


def _build_arm_configs(matrix: str, rag_token_budget: int = 512) -> list[tuple[str, RuntimeConfig]]:
    if matrix == "core_3":
        return [
            ("base_only", RuntimeConfig(False, False, False, False, False, rag_token_budget=rag_token_budget)),
            ("tier_a_rlvr_only", RuntimeConfig(True, False, False, False, False, rag_token_budget=rag_token_budget)),
            ("full_stack", RuntimeConfig(True, True, True, True, True, rag_token_budget=rag_token_budget)),
        ]
    return [
        ("base_only", RuntimeConfig(False, False, False, False, False, rag_token_budget=rag_token_budget)),
        ("tier_a_rlvr_only", RuntimeConfig(True, False, False, False, False, rag_token_budget=rag_token_budget)),
        ("full_stack", RuntimeConfig(True, True, True, True, True, rag_token_budget=rag_token_budget)),
        ("loo_no_rlvr", RuntimeConfig(False, True, True, True, True, rag_token_budget=rag_token_budget)),
        ("loo_no_txmem", RuntimeConfig(True, False, True, True, True, rag_token_budget=rag_token_budget)),
        ("loo_no_code_repair", RuntimeConfig(True, True, True, False, True, rag_token_budget=rag_token_budget)),
        ("loo_no_math_esc", RuntimeConfig(True, True, True, True, False, rag_token_budget=rag_token_budget)),
    ]


def _extract_visible_mbpp_tests(ex: dict[str, Any]) -> list[str]:
    tl = list(ex.get("test_list", []))
    return tl[:1] if tl else []


def _extract_visible_humaneval_tests(prompt_code: str, entry_point: str) -> list[str]:
    """Parse doctest `>>> func(...)` lines from the PUBLIC prompt ONLY (never hidden `test`!)."""
    lines = prompt_code.splitlines()
    tests: list[str] = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(">>>") and entry_point in s:
            expr = s[3:].strip()
            if i + 1 < len(lines):
                expected = lines[i + 1].strip()
                if expected and not expected.startswith((">>>", '"""', "'''")):
                    # Guard against malformed prose lines by validating literal eval
                    try:
                        import ast
                        ast.parse(f"assert ({expr}) == ({expected})")
                        tests.append(f"assert ({expr}) == ({expected})")
                    except SyntaxError:
                        continue
    return tests[:3]


def _eval_arm(
    arm_name: str,
    engine: AxyndraInferEngine,
    gsm_ds: Any,
    math_dev: list[dict[str, Any]],
    mbpp_ds: Any,
    he_ds: Any,
    ow_sel: list[Any],
    *,
    hotpot_ds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tot_tools = 0
    tot_esc = 0
    tot_toks = 0

    # 1. GSM8K (50)
    gsm_ok = gsm_esc = 0
    for ex in gsm_ds:
        gold = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ex["answer"])
        gold_s = gold.group(1).replace(",", "").strip() if gold else ""
        r = engine.generate_answer(
            f"Solve step by step and finish with '#### <number>'.\n\n{ex['question']}",
            max_new_tokens=384,
            task_type="gsm8k",
        )
        gsm_ok += int(math_answers_equivalent(r.extracted_answer, gold_s))
        gsm_esc += int(r.escalated)
        tot_esc += int(r.escalated); tot_tools += r.tool_calls; tot_toks += r.tokens

    # 2. MATH-500 dev L3-L5 (30)
    math_ok = math_esc = 0
    for ex in math_dev:
        r = engine.generate_answer(
            f"Solve carefully and give your final answer inside \\boxed{{...}}.\n\n{ex['problem']}",
            max_new_tokens=512,
            task_type="math",
        )
        math_ok += int(math_answers_equivalent(r.extracted_answer, str(ex["answer"])))
        math_esc += int(r.escalated)
        tot_esc += int(r.escalated); tot_tools += r.tool_calls; tot_toks += r.tokens

    # 3. MBPP (25) — repair sees ONLY `test_list[0]`, scoring checks ALL `test_list`
    mbpp_ok = mbpp_rep = 0
    for ex in mbpp_ds:
        vis = _extract_visible_mbpp_tests(ex)
        setup = "\n".join(ex.get("test_imports", []))
        prompt = f"Write only valid Python code inside a ```python``` block solving:\n{ex['prompt']}\n\nMust pass:\n" + (vis[0] if vis else "")
        r = engine.generate_answer(
            prompt, max_new_tokens=384, task_type="code", visible_tests=vis, setup_code=setup
        )
        res = evaluate_python_tests(extract_python_code(r.text), list(ex["test_list"]), setup_code=setup, timeout_s=3.0)
        mbpp_ok += int(res["passed_all"])
        mbpp_rep += int(bool(r.code_repair_stats.get("repaired", False)))
        tot_esc += int(r.escalated); tot_tools += r.tool_calls; tot_toks += r.tokens

    # 4. HumanEval (35) — repair sees ONLY public doctests, scoring checks hidden `check()`
    he_ok = he_rep = 0
    for ex in he_ds:
        vis = _extract_visible_humaneval_tests(ex["prompt"], ex["entry_point"])
        prompt = f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}"
        r = engine.generate_answer(prompt, max_new_tokens=384, task_type="code", visible_tests=vis)
        res = evaluate_python_tests(extract_python_code(r.text), [ex["test"] + f"\ncheck({ex['entry_point']})"], timeout_s=3.0)
        he_ok += int(res["passed_all"])
        he_rep += int(bool(r.code_repair_stats.get("repaired", False)))
        tot_esc += int(r.escalated); tot_tools += r.tool_calls; tot_toks += r.tokens

    # 5. Overwrite Ledger (56q, d=1..6)
    ow_lead = ow_strict = ow_tot = ow_tx = 0
    ow_by_depth: dict[str, list[int]] = {}
    for pr in ow_sel:
        for q in pr.queries:
            assert classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"]
            r = engine.generate_answer(f"{pr.context_text}\n\n{q.question_text}", max_new_tokens=12, task_type="auto")
            s = r.extracted_answer.strip()
            m = LEAD4_RE.match(s)
            pred4 = m.group(1) if m else ""
            lok = int(pred4 == q.gold_code)
            ow_lead += lok
            ow_strict += int(classify_nl_prediction(s, q)["exact"])
            ow_tx += int(r.tx_memory_hit)
            ow_tot += 1
            dk = str(q.overwrite_depth)
            ow_by_depth.setdefault(dk, [0, 0])
            ow_by_depth[dk][0] += lok
            ow_by_depth[dk][1] += 1
            tot_esc += int(r.escalated); tot_tools += r.tool_calls; tot_toks += r.tokens

    rag_res: dict[str, Any] = {}
    if hotpot_ds:
        hp_ok = 0
        hp_toks = 0
        for ex in hotpot_ds:
            titles = ex["context"]["title"]
            sents_list = ex["context"]["sentences"]
            chunks = [{"id": t, "text": f"{t}: " + " ".join(ss)} for t, ss in zip(titles, sents_list)]
            r = engine.generate_answer(
                f"Answer concisely in a few words.\n{ex['question']}",
                max_new_tokens=64,
                task_type="rag",
                rag_chunks=chunks,
                rag_query=ex["question"],
                rag_prefer_bge=True,
            )
            gold = str(ex["answer"]).strip().lower()
            pred = r.text.strip().lower()
            hp_ok += int(gold in pred or pred in gold if len(pred) >= 2 else gold == pred)
            hp_toks += int(r.rag_stats.get("total_tokens", 0))
            tot_tools += r.tool_calls; tot_toks += r.tokens
        rag_res = {"ok": hp_ok, "n": len(hotpot_ds), "acc": round(hp_ok / len(hotpot_ds), 4), "avg_ctx_tokens": round(hp_toks / len(hotpot_ds), 1)}

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "arm": arm_name,
        "elapsed_sec": elapsed,
        "total_tokens": tot_toks,
        "total_tool_calls": tot_tools,
        "total_escalations": tot_esc,
        "gsm8k": {"ok": gsm_ok, "n": 50, "acc": round(gsm_ok / 50, 4), "escalated": gsm_esc},
        "math500_dev": {"ok": math_ok, "n": 30, "acc": round(math_ok / 30, 4), "escalated": math_esc},
        "mbpp": {"ok": mbpp_ok, "n": 25, "acc": round(mbpp_ok / 25, 4), "repaired": mbpp_rep},
        "humaneval": {"ok": he_ok, "n": 35, "acc": round(he_ok / 35, 4), "repaired": he_rep},
        "overwrite": {
            "lead4_ok": ow_lead,
            "strict_ok": ow_strict,
            "n": ow_tot,
            "acc": round(ow_lead / max(1, ow_tot), 4),
            "tx_memory_hits": ow_tx,
            "by_depth": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(ow_by_depth.items())},
        },
        "peak_vram_gib": vram_snapshot(0)["peak_alloc_gib"] if torch.cuda.is_available() else 0.0,
    }
    if rag_res:
        out["hotpot_rag_dev"] = rag_res
    print(
        f"[{arm_name}] GSM8K={gsm_ok}/50(esc={gsm_esc}) MATH={math_ok}/30(esc={math_esc}) "
        f"MBPP={mbpp_ok}/25(rep={mbpp_rep}) HE={he_ok}/35(rep={he_rep}) OW={ow_lead}/{ow_tot}(tx={ow_tx}) "
        + (f"RAG={rag_res['ok']}/{rag_res['n']} " if rag_res else "")
        + f"tools={tot_tools} toks={tot_toks} {elapsed}s",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--is-qwen4-fp8", action="store_true")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--matrix", choices=("full_7", "core_3"), default="core_3")
    ap.add_argument("--include-rag", action="store_true")
    ap.add_argument("--rag-token-budget", type=int, default=512)
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(20261221)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    if args.is_qwen4_fp8:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, 0)
        enable_qwen4_safe_fp8_backward()

    ck_peek = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    sample_entry = next(iter(ck_peek["adapters"].values()))
    r = int(sample_entry["r"])
    alpha = float(sample_entry["alpha"])
    del ck_peek

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.is_qwen4_fp8)
    if args.is_qwen4_fp8:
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

    lora_mods, lora_names = inject_lora(model, target_suffixes=suffixes, r=r, alpha=alpha, skip_substrings=skips)
    load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
    model.eval()
    reset_peak_vram(0)

    manifest_p = Path(args.manifest)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test[:50]")
    math_all = load_dataset("HuggingFaceH4/MATH-500", split="test")
    skeys = load_sealed_confirmation_keys(manifest_p)[0] if manifest_p.exists() else set()
    math_dev: list[dict[str, Any]] = []
    for x in (x for x in math_all if int(x.get("level", 5)) >= 3):
        uid = str(x.get("unique_id", ""))
        if uid in skeys or f"math500:{uid}" in skeys:
            continue
        math_dev.append(x)
        if len(math_dev) >= 30:
            break
    mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test[:25]")
    he_ds = load_dataset("openai/openai_humaneval", split="test[:35]")
    check_ids = (
        [f"gsm8k:{i}" for i in range(len(gsm_ds))]
        + [str(x.get("unique_id", "")) for x in math_dev]
        + [f"mbpp:{x['task_id']}" for x in mbpp_ds]
        + [str(x["task_id"]) for x in he_ds]
    )
    if manifest_p.exists():
        assert_no_confirmation_overlap(check_ids, manifest_p)

    wt_paras = json.loads((REPO_ROOT / "data" / "wikitext2_test_paragraphs.json").read_text(encoding="utf-8"))
    ow_prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=4, seed=20261221
    )
    ow_sel = [
        p for p in ow_prompts
        if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
        or p.family.startswith("multi_overwrite")
    ]

    hotpot_ds = None
    if args.include_rag:
        hp_json = REPO_ROOT / "data" / "hotpotqa_val50.json"
        if hp_json.exists():
            hotpot_ds = json.loads(hp_json.read_text(encoding="utf-8"))
            print(f"[{args.run_id}] Loaded {len(hotpot_ds)} HotpotQA rows from {hp_json}", flush=True)
        else:
            try:
                hotpot_ds = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:50]"))
                print(f"[{args.run_id}] Loaded HotpotQA val[:50] for RAG packing ablation", flush=True)
            except Exception as e:
                print(f"[{args.run_id}] HotpotQA unavailable offline ({e}); skipping RAG slice", flush=True)

    arms_out: dict[str, Any] = {}
    for arm_name, cfg in _build_arm_configs(args.matrix, args.rag_token_budget):
        engine = AxyndraInferEngine(model, tokenizer, lora_mods, cfg)
        arms_out[arm_name] = _eval_arm(
            arm_name, engine, gsm_ds, math_dev, mbpp_ds, he_ds, ow_sel, hotpot_ds=hotpot_ds
        )

    result = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "ckpt": str(args.ckpt),
        "matrix": args.matrix,
        "gpu": gpu_info,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "arms": arms_out,
        "split_hygiene": "strictly_disjoint_from_confirmation_items",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
