"""PA-E006C: DEV-ONLY `ARC-AGI-1` Executable Program Synthesis Check on `Qwen3-14B` NF4 (RTX 4090).

STRICT SPLIT HYGIENE:
  - Evaluates ONLY `arc_agi_1` items from `dev_items` in `split_manifest.json` (`n=16`).
  - Zero access to `confirmation_items`!
  - Compares `raw_14b_zeroshot` (`max_new_tokens=512`) vs `arc_prog_synth_14b`
    (`max_new_tokens=1024`, `max_attempts=3`, strict public train-pair verification in `python -I`,
    safe fallback to raw grid if no candidate program passes `>= 1` exact train pair).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.pa_e005_blind_confirm import parse_arc_grid, score_arc_grid
from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST, format_chat_prompt
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint
from path_a.runtime.arc_solver import solve_arc_with_program_synthesis


@torch.no_grad()
def _single_generate(model: Any, tokenizer: Any, prompt_text: str, max_new_tokens: int) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    device = next(model.parameters()).device
    chat_p = format_chat_prompt(tokenizer, prompt_text)
    enc = tokenizer(chat_p, return_tensors="pt", add_special_tokens=False).to(device)
    in_len = int(enc["input_ids"].shape[1])
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    gen_ids = out[0, in_len:]
    eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
    if eos_pos.numel() > 0:
        gen_ids = gen_ids[: int(eos_pos[0].item())]
    txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return txt, int(gen_ids.shape[0]), time.perf_counter() - t0


def main() -> None:
    t_all = time.perf_counter()
    seed_everything(20261222)
    gpu_info = assert_gpu_name("4090", 0)

    man = json.loads(DEFAULT_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    # STRICTLY dev_items ONLY (never touch confirmation_items!)
    arc_dev = [x for x in man["dev_items"] if x["benchmark"] == "arc_agi_1"]
    assert len(arc_dev) > 0, "No arc_agi_1 items found in dev_items"
    print(f"[PA-E006C] Loaded {len(arc_dev)} arc_agi_1 DEV items (0 confirmation access)", flush=True)

    base_model = "Qwen/Qwen3-14B"
    ckpt = REPO_ROOT / "checkpoints" / "pa_e002_v2_14b_4090" / "lora_final.pt"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    load_kw: dict[str, Any] = {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        ),
        "device_map": {"": "cuda:0"},
        "trust_remote_code": False,
    }
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kw)
    ck_peek = torch.load(ckpt, map_location="cpu", weights_only=False)
    se = next(iter(ck_peek["adapters"].values()))
    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        r=int(se["r"]),
        alpha=float(se["alpha"]),
        skip_substrings=("experts",),
    )
    del ck_peek
    load_lora_checkpoint(ckpt, lora_mods, lora_names)
    model.eval()
    reset_peak_vram(0)

    def _gen(prompt_text: str, max_new: int) -> tuple[str, int, float]:
        return _single_generate(model, tok, prompt_text, max_new)

    raw_exact = 0
    raw_cells: list[float] = []
    raw_toks = 0
    synth_exact = 0
    synth_cells: list[float] = []
    synth_toks = 0
    used_synth = 0
    all_train_ok = 0
    per_item: list[dict[str, Any]] = []

    for idx, it in enumerate(arc_dev):
        gold = it["reference"]["gold_grid"]
        osh = tuple(it.get("metadata", {}).get("out_shape", ()))
        shape_arg = (int(osh[0]), int(osh[1])) if len(osh) == 2 else None

        raw_txt, r_nt, _ = _gen(it["prompt"], 512)
        raw_toks += r_nt
        raw_grid = parse_arc_grid(raw_txt, out_shape=shape_arg)
        r_ex, r_cell = score_arc_grid(raw_grid, gold)
        raw_exact += r_ex
        raw_cells.append(r_cell)

        # Executable program synthesis verified strictly on public train pairs
        s_res = solve_arc_with_program_synthesis(
            model,
            tok,
            it["prompt"],
            max_attempts=3,
            max_new_tokens=1024,
            timeout_s=3.0,
            generate_fn=_gen,
        )
        synth_toks += int(s_res.get("extra_tokens", 0))
        if s_res.get("used_synthesis") and s_res.get("test_output"):
            cand_grid = s_res["test_output"]
            used_synth += 1
            if s_res.get("all_train_passed"):
                all_train_ok += 1
        else:
            cand_grid = raw_grid

        s_ex, s_cell = score_arc_grid(cand_grid, gold)
        synth_exact += s_ex
        synth_cells.append(s_cell)
        per_item.append({
            "item_id": it.get("item_id", f"arc_dev_{idx}"),
            "n_train_pairs": int(s_res.get("n_train", 0)),
            "raw_exact": r_ex,
            "raw_cell": round(r_cell, 4),
            "synth_exact": s_ex,
            "synth_cell": round(s_cell, 4),
            "synth_used": bool(s_res.get("used_synthesis")),
            "train_passed": int(s_res.get("best_n_passed", 0)),
            "train_total": int(s_res.get("n_train", 0)),
            "attempts": int(s_res.get("attempts", 0)),
        })
        print(
            f"  [{idx+1}/{len(arc_dev)}] raw={r_ex} ({r_cell:.3f}) | synth={s_ex} ({s_cell:.3f}) "
            f"used={s_res.get('used_synthesis')} train={s_res.get('best_n_passed',0)}/{s_res.get('n_train',0)}",
            flush=True,
        )

    n = len(arc_dev)
    out_obj = {
        "run_id": "PA-E006C-ARC-14B-DEV-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": base_model,
        "ckpt": str(ckpt),
        "gpu": gpu_info,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "peak_vram_gib": vram_snapshot(0)["peak_alloc_gib"],
        "split_hygiene": "dev_items_only_zero_confirmation_access",
        "n_dev_items": n,
        "raw_14b_zeroshot": {
            "exact": raw_exact,
            "exact_rate": round(raw_exact / n, 4),
            "mean_cell_acc": round(sum(raw_cells) / n, 4),
            "total_tokens": raw_toks,
        },
        "arc_prog_synth_14b": {
            "exact": synth_exact,
            "exact_rate": round(synth_exact / n, 4),
            "mean_cell_acc": round(sum(synth_cells) / n, 4),
            "total_tokens": synth_toks,
            "used_synthesis": used_synth,
            "all_train_pairs_passed": all_train_ok,
        },
        "items": per_item,
    }
    out_p = REPO_ROOT / "results" / "PA-E006C-ARC-14B-DEV-4090.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[PA-E006C DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
