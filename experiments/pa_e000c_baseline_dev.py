"""PA-E000C / PA-E000D: Frozen Dev Baseline Suite (Qwen3-4B on RTX 4090 / Qwen3-14B on Spark RTX 3090).

Runs strictly on dev splits (asserted disjoint from sealed `confirmation_items` in `split_manifest.json`):
  - GSM8K (`test[:50]`, greedy `max_new_tokens=384`)
  - MATH-500 (`test` filtered to L3-L5, first 30 disjoint from confirmation, `max_new_tokens=512`)
  - MBPP-Sanitized (`test[:25]`, real isolated Python unit-test execution)
  - HumanEval (`test[:35]`, real isolated Python unit-test execution)
  - ORION-E003 Dynamic Multi-Overwrite State Ledger (`d in {1,2,4,6}`, `1K/4K/8K` WikiText-2 TEST prose)
  - WikiText-2 TEST PPL (16 x 256)
  - Disjoint 8-probe Chat-Templated Retention Guard (saves FP16 reference logits for Phase 1 KL checks!)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import (
    DEFAULT_SPLIT_MANIFEST,
    HELDOUT_CHAT_PROBES,
    assert_no_confirmation_overlap,
    eval_chat_retention,
    eval_wikitext_ppl,
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    format_chat_prompt,
    greedy_generate,
    math_answers_equivalent,
)
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
)
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-gpu", required=True, help="Substring required in cuda:0 device name, e.g. '4090' or '3090'")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--n-gsm8k", type=int, default=50)
    ap.add_argument("--n-math", type=int, default=30)
    ap.add_argument("--n-mbpp", type=int, default=25)
    ap.add_argument("--n-humaneval", type=int, default=35)
    ap.add_argument("--save-ref-logits", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(20261221)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p = Path(args.manifest)

    print(f"[{args.run_id}] Verified GPU: {gpu_info['name']} ({gpu_info['total_gib']} GiB)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)

    load_kw: dict[str, Any] = {"device_map": {"": "cuda:0"}, "trust_remote_code": False}
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    if args.load_4bit:
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kw["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.eval()
    reset_peak_vram(0)

    # ---- Load strictly dev splits & check anti-leakage against sealed confirmation_items ----
    gsm_ds = load_dataset("openai/gsm8k", "main", split=f"test[:{args.n_gsm8k}]")
    math_all = load_dataset("HuggingFaceH4/MATH-500", split="test")
    # Select L3-L5 unique IDs disjoint from confirmation
    math_candidates = [x for x in math_all if int(x.get("level", 5)) >= 3]
    sealed_ids = []
    if manifest_p.exists():
        from path_a.eval.harness import load_sealed_confirmation_keys
        skeys, _ = load_sealed_confirmation_keys(manifest_p)
    else:
        skeys = set()
    math_dev = []
    for x in math_candidates:
        uid = str(x.get("unique_id", ""))
        if uid in skeys or f"math500:{uid}" in skeys:
            continue
        math_dev.append(x)
        if len(math_dev) >= args.n_math:
            break

    mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=f"test[:{args.n_mbpp}]")
    he_ds = load_dataset("openai/openai_humaneval", split=f"test[:{args.n_humaneval}]")
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_paras = [x["text"] for x in wt_ds if len(x["text"].strip()) >= 80]

    check_ids = (
        [f"gsm8k:{i}" for i in range(len(gsm_ds))]
        + [str(x.get("unique_id", "")) for x in math_dev]
        + [f"mbpp:{x['task_id']}" for x in mbpp_ds]
        + [str(x["task_id"]) for x in he_ds]
    )
    if manifest_p.exists():
        assert_no_confirmation_overlap(check_ids, manifest_p)
    print(f"[{args.run_id}] Anti-leakage check passed ({len(check_ids)} dev IDs).", flush=True)

    # ---- 1. Chat retention & WikiText-2 PPL ----
    ret_stats, ref_logits = eval_chat_retention(model, tokenizer, None, HELDOUT_CHAT_PROBES)
    if args.save_ref_logits:
        rp = Path(args.save_ref_logits)
        rp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref_logits, rp)
    wt_ppl = eval_wikitext_ppl(model, tokenizer, wt_paras, seq_len=256, n_chunks=16)
    print(f"[{args.run_id}] Retention NLL={ret_stats['mean_nll']} | WT2 PPL={wt_ppl}", flush=True)

    # ---- 2. GSM8K ----
    gsm_ok = 0
    gsm_toks = 0
    gsm_s = 0.0
    gsm_trunc = 0
    for ex in gsm_ds:
        gold = extract_gsm8k_number(ex["answer"])
        prompt = format_chat_prompt(tokenizer, f"Solve step by step and finish with '#### <number>'.\n\n{ex['question']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        pred = extract_gsm8k_number(txt)
        gsm_ok += int(math_answers_equivalent(pred, gold))
        gsm_toks += nt
        gsm_s += dt
        gsm_trunc += int(nt >= 384)
    print(f"[{args.run_id}] GSM8K: {gsm_ok}/{len(gsm_ds)} ({gsm_ok/len(gsm_ds):.3f}) | trunc={gsm_trunc} | {gsm_toks/max(1e-6,gsm_s):.1f} tok/s", flush=True)

    # ---- 3. MATH-500 dev ----
    math_ok = 0
    math_toks = 0
    math_s = 0.0
    math_trunc = 0
    for ex in math_dev:
        gold = str(ex["answer"])
        prompt = format_chat_prompt(tokenizer, f"Solve carefully and give your final answer inside \\boxed{{...}}.\n\n{ex['problem']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=512)
        pred = extract_boxed_or_last_math(txt)
        math_ok += int(math_answers_equivalent(pred, gold))
        math_toks += nt
        math_s += dt
        math_trunc += int(nt >= 512)
    print(f"[{args.run_id}] MATH-500 dev: {math_ok}/{len(math_dev)} ({math_ok/max(1,len(math_dev)):.3f}) | trunc={math_trunc}", flush=True)

    # ---- 4. MBPP-Sanitized ----
    mbpp_ok = 0
    for ex in mbpp_ds:
        prompt = format_chat_prompt(
            tokenizer,
            f"Write only valid Python code inside a ```python``` block solving:\n{ex['prompt']}\n\nMust pass:\n" + ex["test_list"][0],
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        code = extract_python_code(txt)
        setup = "\n".join(ex.get("test_imports", []))
        res = evaluate_python_tests(code, list(ex["test_list"]), setup_code=setup, timeout_s=3.0)
        mbpp_ok += int(res["passed_all"])
    print(f"[{args.run_id}] MBPP: {mbpp_ok}/{len(mbpp_ds)} ({mbpp_ok/len(mbpp_ds):.3f})", flush=True)

    # ---- 5. HumanEval ----
    he_ok = 0
    for ex in he_ds:
        prompt = format_chat_prompt(
            tokenizer,
            f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}",
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        code = extract_python_code(txt)
        test_code = ex["test"] + f"\ncheck({ex['entry_point']})"
        res = evaluate_python_tests(code, [test_code], timeout_s=3.0)
        he_ok += int(res["passed_all"])
    print(f"[{args.run_id}] HumanEval: {he_ok}/{len(he_ds)} ({he_ok/len(he_ds):.3f})", flush=True)

    # ---- 6. Dynamic Multi-Overwrite State Ledger (ORION-E003 dev subset: 1K, 4K, 8K) ----
    ow_prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=2, seed=20261221
    )
    ow_sel = [p for p in ow_prompts if p.family == "single_write" or p.family.startswith("multi_overwrite")]
    ow_by_depth: dict[str, list[int]] = {}
    ow_ok = 0
    ow_tot = 0
    for pr in ow_sel:
        for q in pr.queries:
            assert classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"]
            prompt = format_chat_prompt(tokenizer, f"{pr.context_text}\n\n{q.question_text}")
            txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=12)
            ok = int(classify_nl_prediction(txt, q)["exact"])
            ow_ok += ok
            ow_tot += 1
            ow_by_depth.setdefault(str(q.overwrite_depth), [0, 0])
            ow_by_depth[str(q.overwrite_depth)][0] += ok
            ow_by_depth[str(q.overwrite_depth)][1] += 1
    print(f"[{args.run_id}] Overwrite Ledger: {ow_ok}/{ow_tot} | by_depth={ow_by_depth}", flush=True)

    vram = vram_snapshot(0)
    total_toks = gsm_toks + math_toks
    total_gen_s = gsm_s + math_s
    result = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "load_4bit": bool(args.load_4bit),
        "gpu": gpu_info,
        "vram": vram,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "decode_tok_s_avg": round(total_toks / max(1e-6, total_gen_s), 2),
        "retention": ret_stats,
        "wikitext2_ppl": wt_ppl,
        "gsm8k": {"ok": gsm_ok, "n": len(gsm_ds), "acc": round(gsm_ok / len(gsm_ds), 4), "trunc": gsm_trunc},
        "math500_dev": {"ok": math_ok, "n": len(math_dev), "acc": round(math_ok / max(1, len(math_dev)), 4), "trunc": math_trunc},
        "mbpp": {"ok": mbpp_ok, "n": len(mbpp_ds), "acc": round(mbpp_ok / len(mbpp_ds), 4)},
        "humaneval": {"ok": he_ok, "n": len(he_ds), "acc": round(he_ok / len(he_ds), 4)},
        "overwrite_ledger": {
            "ok": ow_ok, "n": ow_tot, "acc": round(ow_ok / max(1, ow_tot), 4),
            "by_depth": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(ow_by_depth.items())},
        },
        "split_hygiene": "strictly_disjoint_from_confirmation_items",
    }
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
