"""PA-E003: Single-Load `Qwen4-35B-A3B-FP8` Hybrid RLVR on Spark GB10.

Single model load performs all three phases cleanly without duplicating the 35B weights:
  1. Frozen base dev eval (`lora_disabled`) -> `PA-E003-BASE-35B-GB10.json`
  2. DAPO-style length-shaped GRPO + Anchor Top-64 KL (`beta_anchor=0.5`, `target_updates=40`)
     LoRA (`r=16, alpha=32`) strictly on attention + GDN projection layers
     (`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj`), skipping `experts, visual, vision`.
  3. Adapted dev eval -> `PA-E003-RLVR-35B-ANCHOR.json`

Hardware guardrails (Spark GB10 unified memory):
  - Calls `enable_qwen4_safe_fp8_backward()` before loading.
  - Enforces `--cuda-mem-frac 0.70` (no `expandable_segments:True`).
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
from transformers import AutoModelForMultimodalLM, AutoTokenizer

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
)
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.models.qwen4_hybrid import enable_qwen4_safe_fp8_backward
from path_a.rlvr.grpo import GRPOConfig, run_grpo_rlvr
from path_a.rlvr.lora import inject_lora, lora_disabled, lora_frobenius_norm
from path_a.rlvr.verifiers import (
    load_gsm8k_train_tasks,
    load_math_train_l35_tasks,
    load_mbpp_train_tasks,
)

LEAD4_RE = re.compile(r"^\s*(\d{4})(?!\d)")


def _run_dev_eval(
    model: Any,
    tokenizer: Any,
    ref_logits: list[torch.Tensor],
    wt_paras: list[str],
    gsm_ds: Any,
    math_dev: list[dict[str, Any]],
    mbpp_ds: Any,
    he_ds: Any,
    ow_sel: list[Any],
    *,
    run_id: str,
    model_name: str,
    gpu_info: dict[str, Any],
    dw: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    ret_stats, _ = eval_chat_retention(model, tokenizer, ref_logits, HELDOUT_CHAT_PROBES)
    wt_ppl = eval_wikitext_ppl(model, tokenizer, wt_paras, seq_len=256, n_chunks=16)
    print(f"[{run_id}] Retention={ret_stats} | WT2 PPL={wt_ppl}", flush=True)

    gsm_ok = gsm_toks = gsm_trunc = 0
    gsm_s = 0.0
    for ex in gsm_ds:
        gold = extract_gsm8k_number(ex["answer"])
        prompt = format_chat_prompt(tokenizer, f"Solve step by step and finish with '#### <number>'.\n\n{ex['question']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        gsm_ok += int(math_answers_equivalent(extract_gsm8k_number(txt), gold))
        gsm_toks += nt; gsm_s += dt; gsm_trunc += int(nt >= 384)
    print(f"[{run_id}] GSM8K: {gsm_ok}/50 ({gsm_ok/50:.3f}) trunc={gsm_trunc}", flush=True)

    math_ok = math_toks = math_trunc = 0
    math_s = 0.0
    for ex in math_dev:
        prompt = format_chat_prompt(tokenizer, f"Solve carefully and give your final answer inside \\boxed{{...}}.\n\n{ex['problem']}")
        txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=512)
        math_ok += int(math_answers_equivalent(extract_boxed_or_last_math(txt), str(ex["answer"])))
        math_toks += nt; math_s += dt; math_trunc += int(nt >= 512)
    print(f"[{run_id}] MATH-500 dev: {math_ok}/30 ({math_ok/30:.3f}) trunc={math_trunc}", flush=True)

    mbpp_ok = 0
    for ex in mbpp_ds:
        prompt = format_chat_prompt(
            tokenizer, f"Write only valid Python code inside a ```python``` block solving:\n{ex['prompt']}\n\nMust pass:\n" + ex["test_list"][0]
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        res = evaluate_python_tests(extract_python_code(txt), list(ex["test_list"]), setup_code="\n".join(ex.get("test_imports", [])), timeout_s=3.0)
        mbpp_ok += int(res["passed_all"])
    print(f"[{run_id}] MBPP: {mbpp_ok}/25 ({mbpp_ok/25:.3f})", flush=True)

    he_ok = 0
    for ex in he_ds:
        prompt = format_chat_prompt(
            tokenizer, f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}"
        )
        txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=384)
        res = evaluate_python_tests(extract_python_code(txt), [ex["test"] + f"\ncheck({ex['entry_point']})"], timeout_s=3.0)
        he_ok += int(res["passed_all"])
    print(f"[{run_id}] HumanEval: {he_ok}/35 ({he_ok/35:.3f})", flush=True)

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
    print(f"[{run_id}] Overwrite (lead4): {ow_lead_ok}/{ow_tot} (strict={ow_strict_ok}/{ow_tot}) by_depth={ow_by_depth}", flush=True)

    return {
        "run_id": run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model_name,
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
        "extra": dict(extra or {}),
        "split_hygiene": "strictly_disjoint_from_confirmation_items",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--expect-gpu", default="GB10")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--target-updates", type=int, default=40)
    ap.add_argument("--max-attempts", type=int, default=140)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--beta-anchor", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-heldout-kl", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out-dir", default="/work/checkpoints/pa_e003_35b_anchor")
    ap.add_argument("--base-out", default="/work/results/PA-E003-BASE-35B-GB10.json")
    ap.add_argument("--adapted-out", default="/work/results/PA-E003-RLVR-35B-ANCHOR.json")
    ap.add_argument("--skip-base-eval", action="store_true")
    args = ap.parse_args()

    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, 0)
    patched = enable_qwen4_safe_fp8_backward()
    print(f"[PA-E003] GPU={gpu_info['name']} ({gpu_info['total_gib']} GiB) mem_frac={args.cuda_mem_frac} safe_bmm_patch={patched}", flush=True)

    manifest_p = Path(args.manifest)
    wt_train_json = REPO_ROOT / "data" / "wikitext2_train_paragraphs.json"
    wt_test_json = REPO_ROOT / "data" / "wikitext2_test_paragraphs.json"
    math_json = REPO_ROOT / "data" / "math_train_l35.json"

    pools = {
        "gsm8k": load_gsm8k_train_tasks(n_max=500, seed=args.seed, min_answer_chars=360),
        "math_l35": load_math_train_l35_tasks(math_json, n_max=1500, seed=args.seed),
        "mbpp": load_mbpp_train_tasks(manifest_p),
    }
    print("[PA-E003] Training pools: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()), flush=True)

    wt_paras = json.loads(wt_test_json.read_text(encoding="utf-8"))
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

    ow_prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=4, seed=20261221
    )
    ow_sel = [
        p for p in ow_prompts
        if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
        or p.family.startswith("multi_overwrite")
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        dtype="auto",
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        use_kernels=False,
    )
    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"),
        r=args.r,
        alpha=args.alpha,
        skip_substrings=("experts", "visual", "vision"),
    )
    n_trainable = sum(p.numel() for m in lora_mods for p in (m.lora_A, m.lora_B))
    print(f"[PA-E003] Injected {len(lora_mods)} LoRA modules (r={args.r}, alpha={args.alpha}, params={n_trainable:,})", flush=True)
    if len(lora_mods) == 0:
        raise RuntimeError("No LoRA modules matched Qwen4-35B-A3B-FP8 target suffixes!")
    sample_names = lora_names[:6] + lora_names[-4:]
    print(f"[PA-E003] Sample LoRA targets: {sample_names}", flush=True)

    reset_peak_vram(0)
    with lora_disabled(lora_mods):
        _, ref_logits = eval_chat_retention(model, tokenizer, None, HELDOUT_CHAT_PROBES)

    # Phase (a): Single-load frozen base dev eval
    if not args.skip_base_eval:
        with lora_disabled(lora_mods):
            base_res = _run_dev_eval(
                model, tokenizer, ref_logits, wt_paras, gsm_ds, math_dev, mbpp_ds, he_ds, ow_sel,
                run_id="PA-E003-BASE-35B-GB10",
                model_name=args.model,
                gpu_info=gpu_info,
                dw=0.0,
                extra={"mode": "frozen_base_lora_disabled", "safe_bmm_patch": patched},
            )
        base_p = Path(args.base_out)
        base_p.parent.mkdir(parents=True, exist_ok=True)
        base_p.write_text(json.dumps(base_res, indent=2), encoding="utf-8")
        print(f"[PA-E003-BASE DONE] -> {base_p}", flush=True)

    # Phase (b): GRPO + Anchor Top-64 KL training
    cfg = GRPOConfig(
        target_updates=args.target_updates,
        max_attempts=args.max_attempts,
        group_size=args.group_size,
        temperature=args.temperature,
        lr=args.lr,
        beta_kl=args.beta_kl,
        beta_anchor=args.beta_anchor,
        eval_every_updates=args.eval_every,
        max_heldout_kl=args.max_heldout_kl,
        seed=args.seed,
    )
    summary = run_grpo_rlvr(
        model,
        tokenizer,
        lora_mods,
        lora_names,
        pools,
        Path(args.out_dir),
        cfg,
        run_id="PA-E003-RLVR-35B-ANCHOR",
        model_name=args.model,
    )
    print(f"[PA-E003 TRAIN DONE] {json.dumps({k: summary[k] for k in ('elapsed_sec', 'n_attempts', 'n_updated', 'non_skip_rate', 'final_delta_w_frob', 'stopped_early', 'peak_vram_gib')})}", flush=True)

    # Phase (c): Adapted dev eval
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    dw = lora_frobenius_norm(lora_mods)
    ad_res = _run_dev_eval(
        model, tokenizer, ref_logits, wt_paras, gsm_ds, math_dev, mbpp_ds, he_ds, ow_sel,
        run_id="PA-E003-RLVR-35B-ANCHOR",
        model_name=args.model,
        gpu_info=gpu_info,
        dw=dw,
        extra={"train_summary": {k: summary[k] for k in ("elapsed_sec", "n_attempts", "n_updated", "n_skipped", "non_skip_rate", "mean_k3_kl", "mean_anchor_kl", "final_delta_w_frob", "stopped_early", "stop_reason", "peak_vram_gib")}},
    )
    ad_p = Path(args.adapted_out)
    ad_p.parent.mkdir(parents=True, exist_ok=True)
    ad_p.write_text(json.dumps(ad_res, indent=2), encoding="utf-8")
    print(f"[PA-E003-ADAPTED DONE] -> {ad_p}", flush=True)


if __name__ == "__main__":
    main()
