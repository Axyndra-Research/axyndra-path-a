"""PA-E005B: Held-Out Multi-Hop RAG Blind Confirmation (300 Unseen Items, RTX 4090).

Evaluates strictly unseen validation slices `[50:200]` (disjoint from `PA-E004B` `[0:50]`!):
  - `HotpotQA` (`hotpotqa/hotpot_qa`, `distractor`, `validation[50:200]`, 150 items)
  - `2WikiMultihopQA` (`framolfese/2WikiMultihopQA`, `validation[50:200]`, 150 items)

Using cached `BAAI/bge-small-en-v1.5` + **`axyndra-opt v0.4.0`** at `token_budget=512`,
reporting Wilson 95% CIs and paired exact McNemar p-values vs `raw_truncate` and `exact_milp`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.harness import format_chat_prompt, greedy_generate
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint, merge_lora_weights
from path_a.runtime.rag_packer import compute_query_and_chunk_embeddings, pack_context_chunks


def _norm(s: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in str(s)).split())


def _qa_match(pred: str, gold: str) -> int:
    p, g = _norm(pred), _norm(gold)
    if not g:
        return 0
    if g == p or g in p:
        return 1
    return int(len(p) >= 3 and p in g)


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _mcnemar(a: list[int], b: list[int]) -> dict[str, Any]:
    only_a = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    only_b = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    if only_a + only_b == 0:
        return {"only_ref": 0, "only_cand": 0, "p_two_sided": 1.0}
    pv = float(binomtest(only_b, only_a + only_b, p=0.5, alternative="two-sided").pvalue)
    return {"only_ref": only_a, "only_cand": only_b, "p_two_sided": round(pv, 6) if pv >= 1e-6 else float(f"{pv:.3e}")}


def _eval_dataset(ds_name: str, rows: list[dict[str, Any]], model: Any, tokenizer: Any, token_budget: int) -> dict[str, Any]:
    def _tok_len(s: str) -> int:
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    prepared = []
    emb_used = ""
    for ex in rows:
        chunks = [{"id": str(t), "text": f"{t}: " + " ".join(ss)} for t, ss in zip(ex["context"]["title"], ex["context"]["sentences"])]
        gold_t = sorted(set(str(t) for t in ex["supporting_facts"]["title"]))
        c_emb, c_scores, e_name = compute_query_and_chunk_embeddings(ex["question"], [c["text"] for c in chunks], prefer_bge=True)
        assert "bge-small" in e_name, f"Expected BGE-small, got {e_name}"
        emb_used = e_name
        prepared.append({"question": ex["question"], "answer": ex["answer"], "chunks": chunks, "gold_titles": gold_t, "c_emb": c_emb, "c_scores": c_scores})

    arms = [
        ("raw_truncate", None),
        ("exact_milp_no_debias", {"diversity_weight": 0.0, "anisotropy_debiasing": False}),
        ("debiased_qkp_exact_milp", {"diversity_weight": 0.5, "anisotropy_debiasing": True}),
    ]
    out: dict[str, Any] = {}
    qa_bits_all: dict[str, list[int]] = {}
    hop_bits_all: dict[str, list[int]] = {}
    for arm_name, cfg in arms:
        t0 = time.perf_counter()
        qa_bits: list[int] = []
        hop_bits: list[int] = []
        rec_sum = 0.0
        tok_sum = 0
        ms_sum = 0.0
        eng = ""
        for item in prepared:
            if cfg is None:
                tp = time.perf_counter()
                sel_ids, sel_texts, used = [], [], 0
                for c in item["chunks"]:
                    nt = _tok_len(c["text"])
                    if used + nt <= token_budget:
                        sel_ids.append(c["id"]); sel_texts.append(c["text"]); used += nt
                ms_sum += (time.perf_counter() - tp) * 1000.0
                ptxt = "\n\n".join(sel_texts)
                eng = "raw_truncate"
            else:
                packed = pack_context_chunks(
                    item["question"], item["chunks"], token_budget=token_budget,
                    diversity_weight=cfg["diversity_weight"], anisotropy_debiasing=cfg["anisotropy_debiasing"],
                    prefer_bge=True, token_counter=_tok_len, scores=item["c_scores"], embeddings=item["c_emb"],
                    device="cpu", seed=20261222,
                )
                sel_ids, ptxt, used = list(packed.selected_ids), packed.packed_text, int(packed.total_tokens)
                ms_sum += packed.wall_s * 1000.0
                eng = packed.engine
            gt = set(item["gold_titles"])
            hn = len(gt & set(sel_ids))
            rec_sum += hn / max(1, len(gt))
            hop_bits.append(int(hn == len(gt)))
            tok_sum += used
            prompt = format_chat_prompt(tokenizer, f"Using only the context below, answer the question concisely in a few words.\n\nContext:\n{ptxt}\n\nQuestion: {item['question']}")
            ans, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=48)
            qa_bits.append(_qa_match(ans, item["answer"]))

        n = len(prepared)
        qa_bits_all[arm_name] = qa_bits
        hop_bits_all[arm_name] = hop_bits
        out[arm_name] = {
            "n": n,
            "qa_ok": sum(qa_bits),
            "qa_acc": round(sum(qa_bits) / n, 4),
            "qa_wilson_95_ci": _wilson(sum(qa_bits), n),
            "gold_title_recall": round(rec_sum / n, 4),
            "all_gold_hops_hit": sum(hop_bits),
            "all_gold_hops_hit_rate": round(sum(hop_bits) / n, 4),
            "all_hops_wilson_95_ci": _wilson(sum(hop_bits), n),
            "avg_ctx_tokens": round(tok_sum / n, 1),
            "avg_pack_ms": round(ms_sum / n, 2),
            "embedder_used": emb_used,
            "engine": eng,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(f"[PA-E005B {ds_name} | {arm_name}] QA={sum(qa_bits)}/{n} ({out[arm_name]['qa_acc']:.3f}) recall={out[arm_name]['gold_title_recall']:.3f} all_hops={sum(hop_bits)}/{n} ({out[arm_name]['all_gold_hops_hit_rate']:.3f})", flush=True)

    out["mcnemar_qkp_vs_raw"] = {
        "qa": _mcnemar(qa_bits_all["raw_truncate"], qa_bits_all["debiased_qkp_exact_milp"]),
        "all_hops": _mcnemar(hop_bits_all["raw_truncate"], hop_bits_all["debiased_qkp_exact_milp"]),
    }
    out["mcnemar_qkp_vs_exact_milp"] = {
        "qa": _mcnemar(qa_bits_all["exact_milp_no_debias"], qa_bits_all["debiased_qkp_exact_milp"]),
        "all_hops": _mcnemar(hop_bits_all["exact_milp_no_debias"], hop_bits_all["debiased_qkp_exact_milp"]),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints" / "pa_e001_v3_anchor" / "lora_final.pt"))
    ap.add_argument("--token-budget", type=int, default=512)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "PA-E005B-CONFIRM-RAG-BGE-4090.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(20261222)
    gpu_info = assert_gpu_name("4090", 0)
    hp_rows = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[50:200]"))
    w2_rows = list(load_dataset("framolfese/2WikiMultihopQA", split="validation[50:200]"))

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
    merge_lora_weights(model, lora_mods)
    model.eval()
    reset_peak_vram(0)

    res = {
        "run_id": "PA-E005B-CONFIRM-RAG-BGE-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "ckpt": str(args.ckpt),
        "token_budget": args.token_budget,
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "datasets": {
            "hotpotqa_val_50_200": _eval_dataset("hotpotqa_val_50_200", hp_rows, model, tokenizer, args.token_budget),
            "2wikimultihopqa_val_50_200": _eval_dataset("2wikimultihopqa_val_50_200", w2_rows, model, tokenizer, args.token_budget),
        },
        "split_hygiene": "one_shot_blind_confirmation_disjoint_from_pa_e004b_val0_50",
    }
    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[PA-E005B DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
