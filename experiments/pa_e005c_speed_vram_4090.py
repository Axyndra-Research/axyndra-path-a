"""PA-E005C: Merged-LoRA Zero-Overhead Speed & VRAM Verification (`Qwen3-4B`, Local RTX 4090)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.harness import format_chat_prompt, greedy_generate
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, lora_disabled, merge_lora_weights, unmerge_lora_weights

PROMPTS = [
    "Solve step by step and finish with '#### <number>'.\n\nA train travels 60 miles per hour for 2.5 hours, then 80 miles per hour for 1.5 hours. What total distance does it travel?",
    "Write a concise Python function to check whether a string is a palindrome ignoring case and spaces.",
    "Explain in three sentences how attention mechanisms let transformers capture long-range dependencies.",
]


def _bench(model: Any, tokenizer: Any, max_new: int = 128, repeats: int = 2) -> dict[str, Any]:
    # Warmup
    greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, PROMPTS[0]), max_new_tokens=32)
    tok_rates = []
    tot_tok = 0
    tot_s = 0.0
    for _ in range(repeats):
        for p in PROMPTS:
            _, nt, dt = greedy_generate(model, tokenizer, format_chat_prompt(tokenizer, p), max_new_tokens=max_new)
            tot_tok += nt
            tot_s += dt
            tok_rates.append(nt / max(1e-6, dt))
    return {
        "mean_tok_s": round(float(tot_tok / max(1e-6, tot_s)), 2),
        "median_tok_s": round(float(np.median(tok_rates)), 2),
        "total_tokens": tot_tok,
        "total_sec": round(tot_s, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints" / "pa_e001_v3_anchor" / "lora_final.pt"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "PA-E005C-SPEED-VRAM-4090.json"))
    args = ap.parse_args()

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

    # 1. Base (`lora_disabled`)
    with lora_disabled(lora_mods):
        base_s = _bench(model, tokenizer)
    print(f"[PA-E005C] base: {base_s}", flush=True)

    # 2. Unmerged `LoRALinear`
    unmerged_s = _bench(model, tokenizer)
    sample_p = format_chat_prompt(tokenizer, PROMPTS[0])
    unmerged_txt, _, _ = greedy_generate(model, tokenizer, sample_p, max_new_tokens=96)
    print(f"[PA-E005C] unmerged_lora: {unmerged_s}", flush=True)

    # 3. Merged dense weights (`0%` extra matmul overhead)
    n_merged = merge_lora_weights(model, lora_mods)
    merged_s = _bench(model, tokenizer)
    merged_txt, _, _ = greedy_generate(model, tokenizer, sample_p, max_new_tokens=96)
    print(f"[PA-E005C] merged_lora ({n_merged} layers): {merged_s} | exact_text_match={unmerged_txt == merged_txt}", flush=True)
    unmerge_lora_weights(lora_mods)

    res = {
        "run_id": "PA-E005C-SPEED-VRAM-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "ckpt": str(args.ckpt),
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "n_merged_layers": n_merged,
        "base": base_s,
        "unmerged_lora": unmerged_s,
        "merged_lora": merged_s,
        "merged_vs_base_ratio": round(merged_s["mean_tok_s"] / max(1e-6, base_s["mean_tok_s"]), 4),
        "merged_vs_unmerged_speedup": round(merged_s["mean_tok_s"] / max(1e-6, unmerged_s["mean_tok_s"]), 4),
        "greedy_text_match_unmerged_vs_merged": (unmerged_txt == merged_txt),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[PA-E005C DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
