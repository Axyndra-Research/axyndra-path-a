"""Standalone HuggingFace merged-model exporter (`path_a/rlvr/export_hf.py`).

Injects a trained Path A LoRA checkpoint into a base HuggingFace CausalLM,
merges deltas directly into dense floating-point weights, unwraps every
`LoRALinear` wrapper back to a bare `nn.Linear` (eliminating Python dispatch
overhead for 1.00x base decode speed), asserts zero remaining wrappers, and
writes standalone `safetensors` + tokenizer + provenance metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from path_a.rlvr.lora import (
    LoRALinear,
    inject_lora,
    load_lora_checkpoint,
    merge_lora_weights,
    unwrap_merged_lora,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_and_unwrap_inplace(
    model: nn.Module,
    ckpt_path: str | Path,
    *,
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    skip_substrings: tuple[str, ...] = ("experts",),
    strict: bool = True,
) -> dict[str, Any]:
    """Inject LoRA from `ckpt_path`, merge into dense weights, unwrap, and verify 0 wrappers remain."""
    ck_p = Path(ckpt_path)
    if not ck_p.is_file():
        raise FileNotFoundError(f"LoRA checkpoint not found: {ck_p}")
    ckpt = torch.load(ck_p, map_location="cpu", weights_only=False)
    adapters = ckpt.get("adapters", {})
    if not adapters:
        raise ValueError(f"Checkpoint {ck_p} contains no adapters")
    sample = next(iter(adapters.values()))
    r = int(sample["r"])
    alpha = float(sample["alpha"])

    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=target_suffixes,
        r=r,
        alpha=alpha,
        skip_substrings=skip_substrings,
    )
    if not lora_mods:
        raise RuntimeError(f"No wrappable layers matched target_suffixes={target_suffixes}")
    ckpt_meta = load_lora_checkpoint(ck_p, lora_mods, lora_names)
    n_merged = merge_lora_weights(model, lora_mods, strict=strict)
    n_unwrapped = unwrap_merged_lora(model)

    remaining = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
    if remaining != 0:
        raise RuntimeError(f"Expected 0 remaining LoRALinear wrappers after unwrap, found {remaining}")

    return {
        "r": r,
        "alpha": alpha,
        "n_adapters": len(lora_mods),
        "n_merged": n_merged,
        "n_unwrapped": n_unwrapped,
        "remaining_wrappers": remaining,
        "ckpt_meta": ckpt_meta,
    }


def export_merged_hf_model(
    base_model: str,
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = False,
    device_map: str | dict[str, Any] = "cpu",
) -> dict[str, Any]:
    """Export a standalone merged+unwrapped HuggingFace safetensors model directory."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    ck_p = Path(ckpt_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=trust_remote_code)
    load_kw: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }
    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kw)
    model.eval()

    merge_stats = merge_and_unwrap_inplace(model, ck_p, strict=True)
    model.save_pretrained(out_p, safe_serialization=True)
    tokenizer.save_pretrained(out_p)

    # Record SHA256 of exported safetensors shards and source checkpoint
    shard_hashes: dict[str, str] = {}
    for sf in sorted(out_p.glob("*.safetensors")):
        shard_hashes[sf.name] = _sha256_file(sf)

    meta = {
        "base_model": base_model,
        "source_ckpt": str(ck_p),
        "source_ckpt_sha256": _sha256_file(ck_p),
        "dtype": str(dtype),
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "merge_stats": merge_stats,
        "safetensors_sha256": shard_hashes,
    }
    meta_path = out_p / "axyndra_export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = name.strip().lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype: {name!r} (choose from {sorted(table)})")
    return table[key]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m path_a.rlvr.export_hf",
        description="Merge and unwrap a Path A LoRA checkpoint into standalone HF safetensors",
    )
    ap.add_argument("--base-model", required=True, help="HF repo ID or local path")
    ap.add_argument("--ckpt", required=True, help="Path to lora_final.pt checkpoint")
    ap.add_argument("--out-dir", required=True, help="Destination directory for merged safetensors")
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16 | float16 | float32")
    ap.add_argument("--device-map", default="cpu", help="cpu or auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args(argv)

    meta = export_merged_hf_model(
        args.base_model,
        args.ckpt,
        args.out_dir,
        dtype=_parse_dtype(args.dtype),
        trust_remote_code=args.trust_remote_code,
        device_map=args.device_map,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
