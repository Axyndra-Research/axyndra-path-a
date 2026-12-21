"""PA-E001 Dev Evaluation: Exact apples-to-apples comparison against PA-E000C/C2 (or PA-E000D/D2).

Loads base model + saved LoRA checkpoint, computes exact retention KL against frozen base logits
(`lora_disabled`), WikiText-2 TEST PPL, GSM8K(50), MATH-500 dev L3-L5(30), MBPP(25), HumanEval(35),
and the full 56-query dynamic multi-overwrite ledger (`d in {1, 2, 4, 6}`).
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
    HELDOUT_CHAT_PROBES,
    assert_no_confirmation_overlap,
    eval_chat_retention,
    eval_wikitext_ppl,
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    format_chat_prompt,
    greedy_generate,
    load_sealed_confirmation_keys,
    math_answers_equivalent,
)
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
    first_write_nl_control,
)
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, lora_disabled, lora_frobenius_norm

LEAD4_RE = re.compile(r"^\s*(\d{4})(?!\d)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ref-logits", default="")
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(20261221)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p = Path(args.manifest)

    ck_peek = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    sample_entry = next(iter(ck_peek["adapters"].values()))
    r = int(sample_entry["r"])
    alpha = float(sample_entry["alpha"])
    del ck_peek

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
    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        r=r,
        alpha=alpha,
        skip_substrings=("experts",),
    )
    meta = load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
    dw = lora_frobenius_norm(lora_mods)
    model.eval()
    reset_peak_vram(0)
    print(f"[{args.run_id}] Loaded LoRA ckpt={args.ckpt} (r={r}, alpha={alpha}, dw={dw:.4f})", flush=True)

    # Retention KL against frozen base logits (either external --ref-logits or live lora_disabled)
    if args.ref_logits and Path(args.ref_logits).exists():
        ref_logits = torch.load(Path(args.ref_logits), map_location="cpu", weights_only=False)
        ret_stats, _ = eval_chat_retention(model, tokenizer, ref_logits, HELDOUT_CHAT_PROBES)
    else:
        with lora_disabled(lora_mods):
            _, ref_logits = eval_chat_retention(model, tokenizer, None, HELDOUT_CHAT_PROBES)
        ret_stats, _ = eval_chat_retention(model, tokenizer, ref_logits, HELDOUT_CHAT_PROBES)

    wt_json = REPO_ROOT / "data" / "wikitext2_test_paragraphs.json"
    wt_paras = json.loads(wt_json.read_text(encoding="utf-8"))
    wt_ppl = eval_wikitext_ppl(model, tokenizer, wt_paras, seq_len=256, n_chunks=16)
    print(f"[{args.run_id}] Retention={ret_stats} | WT2 PPL={wt_ppl}", flush=True)

    # Load exact same dev splits as PA-E000C/D
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test[:50]")
    math_all = load_dataset("HuggingFaceH4/MATH-500", split="test")
    skeys = load_sealed_confirmation_keys(manifest_p)[0] if manifest_p.exists() else set()
    math_dev = []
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

    # GSM8K
    gsm_ok = gsm_toks = gsm_trunc = 0
    gsm_s = 0.0
    for ex in gsm_ds:
        gold = extract_gsm8k_number(ex["answer"])
        prompt = format_chat_prompt(tokenizer, f"Solve step by step and finish with '#### <number>'.\n\n{ex['question']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        gsm_ok += int(math_answers_equivalent(extract_gsm8k_number(txt), gold))
        gsm_toks += nt; gsm_s += dt; gsm_trunc += int(nt >= 384)
    print(f"[{args.run_id}] GSM8K: {gsm_ok}/50 ({gsm_ok/50:.3f}) trunc={gsm_trunc}", flush=True)

    # MATH-500 dev
    math_ok = math_toks = math_trunc = 0
    math_s = 0.0
    for ex in math_dev:
        prompt = format_chat_prompt(tokenizer, f"Solve carefully and give your final answer inside \\boxed{{...}}.\n\n{ex['problem']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=512)
        math_ok += int(math_answers_equivalent(extract_boxed_or_last_math(txt), str(ex["answer"])))
        math_toks += nt; math_s += dt; math_trunc += int(nt >= 512)
    print(f"[{args.run_id}] MATH-500 dev: {math_ok}/30 ({math_ok/30:.3f}) trunc={math_trunc}", flush=True)

    # MBPP
    mbpp_ok = 0
    for ex in mbpp_ds:
        prompt = format_chat_prompt(
            tokenizer, f"Write only valid Python code inside a ```python``` block solving:\n{ex['prompt']}\n\nMust pass:\n" + ex["test_list"][0]
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        res = evaluate_python_tests(extract_python_code(txt), list(ex["test_list"]), setup_code="\n".join(ex.get("test_imports", [])), timeout_s=3.0)
        mbpp_ok += int(res["passed_all"])
    print(f"[{args.run_id}] MBPP: {mbpp_ok}/25 ({mbpp_ok/25:.3f})", flush=True)

    # HumanEval
    he_ok = 0
    for ex in he_ds:
        prompt = format_chat_prompt(
            tokenizer, f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}"
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        res = evaluate_python_tests(extract_python_code(txt), [ex["test"] + f"\ncheck({ex['entry_point']})"], timeout_s=3.0)
        he_ok += int(res["passed_all"])
    print(f"[{args.run_id}] HumanEval: {he_ok}/35 ({he_ok/35:.3f})", flush=True)

    # Full 56-query dynamic overwrite ledger (exact same as PA-E000C2/D2)
    ow_prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=4, seed=20261221
    )
    ow_sel = [
        p for p in ow_prompts
        if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
        or p.family.startswith("multi_overwrite")
    ]
    ow_lead_ok = ow_strict_ok = ow_tot = 0
    ow_by_depth: dict[str, list[int]] = {}
    stale_mod = [0, 0]
    bleed_unaff = [0, 0]
    for pr in ow_sel:
        for q in pr.queries:
            assert classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"]
            prompt = format_chat_prompt(tokenizer, f"{pr.context_text}\n\n{q.question_text}")
            txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=12)
            s = txt.strip()
            m = LEAD4_RE.match(s)
            pred4 = m.group(1) if m else ""
            lok = int(pred4 == q.gold_code)
            sc = classify_nl_prediction(s, q)
            ow_lead_ok += lok
            ow_strict_ok += int(sc["exact"])
            ow_tot += 1
            dk = str(q.overwrite_depth)
            ow_by_depth.setdefault(dk, [0, 0])
            ow_by_depth[dk][0] += lok
            ow_by_depth[dk][1] += 1
            if q.role == "modified":
                stale_mod[0] += int(pred4 in q.stale_codes)
                stale_mod[1] += 1
            elif q.role == "unaffected":
                bleed_unaff[0] += int(pred4 in q.other_vault_codes)
                bleed_unaff[1] += 1

    print(f"[{args.run_id}] Overwrite (lead4): {ow_lead_ok}/{ow_tot} (strict={ow_strict_ok}/{ow_tot}) by_depth={ow_by_depth}", flush=True)
    result = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "ckpt": str(args.ckpt),
        "ckpt_meta": meta,
        "delta_w_frob": round(dw, 5),
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "decode_tok_s_avg": round((gsm_toks + math_toks) / max(1e-6, gsm_s + math_s), 2),
        "retention": ret_stats,
        "wikitext2_ppl": wt_ppl,
        "gsm8k": {"ok": gsm_ok, "n": 50, "acc": round(gsm_ok / 50, 4), "trunc": gsm_trunc},
        "math500_dev": {"ok": math_ok, "n": 30, "acc": round(math_ok / 30, 4), "trunc": math_trunc},
        "mbpp": {"ok": mbpp_ok, "n": 25, "acc": round(mbpp_ok / 25, 4)},
        "humaneval": {"ok": he_ok, "n": 35, "acc": round(he_ok / 35, 4)},
        "overwrite_ledger": {
            "lead4_ok": ow_lead_ok,
            "strict_ok": ow_strict_ok,
            "n": ow_tot,
            "acc": round(ow_lead_ok / max(1, ow_tot), 4),
            "by_depth": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(ow_by_depth.items())},
            "stale_intrusion_on_modified": f"{stale_mod[0]}/{stale_mod[1]}",
            "bleed_on_unaffected": f"{bleed_unaff[0]}/{bleed_unaff[1]}",
        },
        "split_hygiene": "strictly_disjoint_from_confirmation_items",
    }
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
