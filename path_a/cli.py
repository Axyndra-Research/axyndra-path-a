"""Command-line interface for the unified Axyndra Path A runtime (`axyndra-infer`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, merge_lora_weights, unwrap_merged_lora
from path_a.runtime.engine import AxyndraInferEngine
from path_a.runtime.router import RuntimeConfig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="axyndra-infer", description="Axyndra Path A Unified Consumer-Hardware LLM Runtime")
    ap.add_argument("--model", default="Qwen/Qwen3-4B", help="HuggingFace model ID or local path")
    ap.add_argument("--ckpt", default="", help="Optional Tier A LoRA checkpoint (.pt)")
    ap.add_argument("--load-4bit", action="store_true", help="Load backbone in 4-bit NF4")
    ap.add_argument("--is-qwen4-fp8", action="store_true", help="Load Qwen4-35B-A3B-FP8 multimodal MoE/GDN")
    ap.add_argument("--merge-lora", action="store_true", help="Merge dense BF16/FP16 LoRA deltas for 0% latency overhead")
    ap.add_argument("--prompt", required=True, help="User prompt text")
    ap.add_argument("--task-type", default="auto", choices=("auto", "chat", "ledger", "gsm8k", "math", "code", "rag"))
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--kv-mode", default="auto", choices=("auto", "bf16", "fp8", "cdkv_v3"))
    ap.add_argument("--rag-budget", type=int, default=512)
    ap.add_argument("--rag-chunks-json", default="", help="Optional JSON file containing list of chunks")
    ap.add_argument("--no-tx-memory", action="store_true")
    ap.add_argument("--no-code-repair", action="store_true")
    ap.add_argument("--no-math-esc", action="store_true")
    ap.add_argument("--json", action="store_true", help="Print structured JSON telemetry")
    args = ap.parse_args(argv)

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

    lora_mods = []
    if args.ckpt:
        ck_peek = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        sample_e = next(iter(ck_peek["adapters"].values()))
        r, alpha = int(sample_e["r"]), float(sample_e["alpha"])
        del ck_peek
        lora_mods, lora_names = inject_lora(model, target_suffixes=suffixes, r=r, alpha=alpha, skip_substrings=skips)
        load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
        if args.merge_lora:
            n_merged = merge_lora_weights(model, lora_mods)
            n_unwrapped = unwrap_merged_lora(model)
            print(f"[axyndra-infer] Merged {n_merged}/{len(lora_mods)} dense LoRA layers (unwrapped {n_unwrapped})", file=sys.stderr)
    model.eval()

    rag_chunks = None
    if args.rag_chunks_json:
        rag_chunks = json.loads(Path(args.rag_chunks_json).read_text(encoding="utf-8"))

    cfg = RuntimeConfig(
        use_tier_a_rlvr=bool(args.ckpt),
        use_tx_memory=not args.no_tx_memory,
        use_rag_packer=bool(rag_chunks is not None),
        use_code_repair=not args.no_code_repair,
        use_math_escalation=not args.no_math_esc,
        kv_mode=args.kv_mode,
        rag_token_budget=args.rag_budget,
    )
    engine = AxyndraInferEngine(model, tokenizer, lora_mods if not args.merge_lora else [], cfg)
    res = engine.generate_answer(
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        task_type=args.task_type,
        rag_chunks=rag_chunks,
    )
    if args.json:
        print(json.dumps({
            "answer": res.extracted_answer,
            "text": res.text,
            "wall_s": res.wall_s,
            "tokens": res.tokens,
            "escalated": res.escalated,
            "escalation_reason": res.escalation_reason,
            "tool_calls": res.tool_calls,
            "kv_mode_used": res.kv_mode_used,
            "kv_recent_window": res.kv_recent_window,
            "tx_memory_hit": res.tx_memory_hit,
            "peak_vram_gib": res.peak_vram_gib,
        }, indent=2))
    else:
        print(res.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
