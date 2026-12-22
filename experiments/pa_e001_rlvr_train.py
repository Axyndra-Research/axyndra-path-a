"""PA-E001-V2 / PA-E002: Phase 1 Tier A RLVR (DAPO-style Dynamic-Sampling GRPO + Anchor Top-K KL LoRA).

Supports BF16 (`Qwen3-4B`) and 4-bit NF4 (`Qwen3-14B`) backbones with exact `lora_disabled`
reference policy (0 extra VRAM) and strict zero-leakage training splits.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything
from path_a.rlvr.grpo import GRPOConfig, run_grpo_rlvr
from path_a.rlvr.lora import inject_lora
from path_a.rlvr.verifiers import (
    generate_overwrite_train_tasks,
    load_expanded_pool_v1,
    load_gsm8k_train_tasks,
    load_math_train_l35_tasks,
    load_mbpp_train_tasks,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--target-updates", type=int, default=80)
    ap.add_argument("--max-attempts", type=int, default=240)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--beta-anchor", type=float, default=0.5)
    ap.add_argument("--expanded-pool", default="")
    ap.add_argument("--entropy-normalize-anchor", action="store_true")
    ap.add_argument("--reference-entropy", type=float, default=3.8)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--max-heldout-kl", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    print(f"[{args.run_id}] GPU: {gpu_info['name']} ({gpu_info['total_gib']} GiB)", flush=True)

    wt_train_json = REPO_ROOT / "data" / "wikitext2_train_paragraphs.json"
    math_json = REPO_ROOT / "data" / "math_train_l35.json"
    if args.expanded_pool:
        pools = load_expanded_pool_v1(Path(args.expanded_pool), seed=args.seed)
    else:
        pools = {
            "gsm8k": load_gsm8k_train_tasks(n_max=500, seed=args.seed, min_answer_chars=360),
            "math_l35": load_math_train_l35_tasks(math_json, n_max=1500, seed=args.seed),
            "mbpp": load_mbpp_train_tasks(Path(args.manifest)),
        }
    if GRPOConfig.p_overwrite > 0.0:
        pools["overwrite"] = generate_overwrite_train_tasks(
            wt_train_json, n_prompts_per_cell=4, seed=777001, context_lengths=(2048, 4096), depths=(4, 6, 8)
        )
    print(
        f"[{args.run_id}] Zero-leakage hard training pools: "
        + ", ".join(f"{k}={len(v)}" for k, v in pools.items()),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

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
        r=args.r,
        alpha=args.alpha,
        skip_substrings=("experts",),
    )
    n_trainable = sum(p.numel() for m in lora_mods for p in (m.lora_A, m.lora_B))
    print(f"[{args.run_id}] Injected {len(lora_mods)} LoRA modules (r={args.r}, alpha={args.alpha}, params={n_trainable:,})", flush=True)

    reset_peak_vram(0)
    cfg = GRPOConfig(
        target_updates=args.target_updates,
        max_attempts=args.max_attempts,
        group_size=args.group_size,
        temperature=args.temperature,
        lr=args.lr,
        beta_kl=args.beta_kl,
        beta_anchor=args.beta_anchor,
        entropy_normalize_anchor=args.entropy_normalize_anchor,
        reference_entropy=args.reference_entropy,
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
        run_id=args.run_id,
        model_name=args.model,
    )
    print(
        f"[{args.run_id} DONE] "
        + json.dumps(
            {
                k: summary[k]
                for k in (
                    "elapsed_sec",
                    "n_attempts",
                    "n_updated",
                    "n_skipped",
                    "non_skip_rate",
                    "mean_reward_all",
                    "mean_acc_all",
                    "mean_k3_kl",
                    "mean_anchor_kl",
                    "final_delta_w_frob",
                    "stopped_early",
                    "peak_vram_gib",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
