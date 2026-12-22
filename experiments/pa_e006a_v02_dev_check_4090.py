"""PA-E006A: Local RTX 4090 Dev-Only Verification of Path A v0.2 Upgrades.

Strictly DEV splits ONLY (`0` `confirmation_items` touched!):
  1. `unwrap_merged_lora` zero-wrapper-overhead speed proof (`Qwen3-4B` BF16, follow-up to `PA-E005C`)
  2. Executable `ARC-AGI-1` program synthesis (`16` `dev_items` from `split_manifest.json`)
  3. `synthesize_self_tests` fallback on `HumanEval[:35]` dev slice
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.pa_e005_blind_confirm import parse_arc_grid, score_arc_grid
from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST, format_chat_prompt, greedy_generate
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, lora_disabled, merge_lora_weights, unwrap_merged_lora
from path_a.runtime.arc_solver import solve_arc_with_program_synthesis
from path_a.runtime.code_tool import synthesize_self_tests, verify_and_repair_code

SPEED_PROMPTS = [
    "Solve step by step and finish with '#### <number>'.\n\nA train travels 60 miles per hour for 2.5 hours, then 80 miles per hour for 1.5 hours. What total distance does it travel?",
    "Write a concise Python function to check whether a string is a palindrome ignoring case and spaces.",
    "Explain in three sentences how attention mechanisms let transformers capture long-range dependencies.",
]


def _bench_speed(model: Any, tokenizer: Any) -> dict[str, Any]:
    greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, SPEED_PROMPTS[0]), max_new_tokens=32)
    tot_t = 0
    tot_s = 0.0
    for _ in range(2):
        for p in SPEED_PROMPTS:
            _, nt, dt = greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, p), max_new_tokens=128)
            tot_t += nt; tot_s += dt
    return {"mean_tok_s": round(tot_t / max(1e-6, tot_s), 2), "total_tokens": tot_t, "total_sec": round(tot_s, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints" / "pa_e001_v3_anchor" / "lora_final.pt"))
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "PA-E006A-V02-DEV-CHECK-4090.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(20261222)
    gpu_info = assert_gpu_name("4090", 0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "trust_remote_code": False}
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    se = next(iter(ck["adapters"].values()))
    lora_mods, lora_names = inject_lora(model, r=int(se["r"]), alpha=float(se["alpha"]))
    load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
    model.eval()
    reset_peak_vram(0)

    # 1. Speed check: base vs merged+unwrapped bare nn.Linear
    with lora_disabled(lora_mods):
        base_sp = _bench_speed(model, tokenizer)
    n_merged = merge_lora_weights(model, lora_mods)
    n_unwrapped = unwrap_merged_lora(model)
    unwrapped_sp = _bench_speed(model, tokenizer)
    ratio = round(unwrapped_sp["mean_tok_s"] / max(1e-6, base_sp["mean_tok_s"]), 4)
    print(f"[PA-E006A SPEED] base={base_sp['mean_tok_s']} | merged+unwrapped({n_unwrapped})={unwrapped_sp['mean_tok_s']} tok/s | ratio={ratio}x", flush=True)

    # 2. ARC-AGI-1 DEV ONLY (`16` dev_items from split_manifest.json, 0 confirmation_items!)
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    arc_dev = [x for x in man["dev_items"] if x["benchmark"] == "arc_agi_1"]
    arc_raw_ok = arc_synth_ok = arc_synth_used = arc_train_all = 0
    arc_raw_cells, arc_synth_cells = [], []
    for it in arc_dev:
        gold = it["reference"]["gold_grid"]
        osh = tuple(it.get("metadata", {}).get("out_shape", ()))
        sh = (int(osh[0]), int(osh[1])) if len(osh) == 2 else None
        raw_txt, _, _ = greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, it["prompt"]), max_new_tokens=384)
        ok_r, ca_r = score_arc_grid(parse_arc_grid(raw_txt, out_shape=sh), gold)
        arc_raw_ok += ok_r; arc_raw_cells.append(ca_r)

        sres = solve_arc_with_program_synthesis(model, tokenizer, it["prompt"], max_attempts=3, max_new_tokens=512, timeout_s=2.5)
        arc_synth_used += int(sres["used_synthesis"])
        arc_train_all += int(sres["all_train_passed"])
        pred_g = sres["test_output"] if sres["used_synthesis"] else parse_arc_grid(raw_txt, out_shape=sh)
        ok_s, ca_s = score_arc_grid(pred_g, gold)
        arc_synth_ok += ok_s; arc_synth_cells.append(ca_s)
    print(
        f"[PA-E006A ARC DEV] n={len(arc_dev)} | raw={arc_raw_ok}/{len(arc_dev)} (cell={np.mean(arc_raw_cells):.3f}) "
        f"| prog_synth={arc_synth_ok}/{len(arc_dev)} (cell={np.mean(arc_synth_cells):.3f}, used={arc_synth_used}, all_train={arc_train_all})",
        flush=True,
    )

    # 3. HumanEval[:35] DEV with self_test_fallback (hidden check() ONLY for scoring!)
    he_dev = list(load_dataset("openai/openai_humaneval", split="test[:35]"))
    he_base_ok = he_st_ok = he_rep_n = he_st_used = 0
    for ex in he_dev:
        u = f"Complete the Python function below. Output ONLY the complete valid Python code inside a ```python``` block.\n\n{ex['prompt']}"
        txt, _, _ = greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, u), max_new_tokens=384)
        hidden = [ex["test"] + f"\ncheck({ex['entry_point']})"]
        r0 = evaluate_python_tests(extract_python_code(txt), hidden, timeout_s=3.0)
        he_base_ok += int(r0["passed_all"])

        st, _ = synthesize_self_tests(model, tokenizer, ex["prompt"], max_tests=4)
        if st:
            he_st_used += 1
            rep = verify_and_repair_code(model, tokenizer, u, txt, st, max_new_tokens=384, max_repairs=1, timeout_s=3.0)
            he_rep_n += int(rep["repaired"])
            r1 = evaluate_python_tests(extract_python_code(rep["final_response"]), hidden, timeout_s=3.0)
            he_st_ok += int(r1["passed_all"])
        else:
            he_st_ok += int(r0["passed_all"])
    print(f"[PA-E006A HE DEV] base={he_base_ok}/35 | self_test_repair={he_st_ok}/35 (st_used={he_st_used}, repaired={he_rep_n})", flush=True)

    res = {
        "run_id": "PA-E006A-V02-DEV-CHECK-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "speed": {"n_merged": n_merged, "n_unwrapped": n_unwrapped, "base": base_sp, "merged_unwrapped": unwrapped_sp, "ratio": ratio},
        "arc_agi_1_dev": {
            "n": len(arc_dev),
            "raw_ok": arc_raw_ok,
            "raw_cell_acc": round(float(np.mean(arc_raw_cells)), 4),
            "prog_synth_ok": arc_synth_ok,
            "prog_synth_cell_acc": round(float(np.mean(arc_synth_cells)), 4),
            "used_synthesis": arc_synth_used,
            "all_train_passed": arc_train_all,
        },
        "humaneval_dev_35": {
            "n": 35,
            "base_ok": he_base_ok,
            "self_test_repair_ok": he_st_ok,
            "self_tests_generated_count": he_st_used,
            "repaired_count": he_rep_n,
        },
        "split_hygiene": "strictly_dev_items_only_zero_confirmation_access",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[PA-E006A DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
