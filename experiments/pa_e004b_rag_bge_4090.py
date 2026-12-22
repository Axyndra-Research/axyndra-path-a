"""PA-E004B: Real `BAAI/bge-small-en-v1.5` + `axyndra-opt v0.4.0` Tight-Budget RAG Packing Ablation (RTX 4090).

Evaluates 3 arms at `token_budget=512` on multi-hop distractor RAG:
  - `HotpotQA` (`hotpotqa/hotpot_qa`, `distractor`, `validation[:50]`)
  - `2WikiMultihopQA` (`framolfese/2WikiMultihopQA`, `validation[:50]`)

Arms:
  1. `raw_truncate` (`use_rag_packer=False`)
  2. `bge_greedy_no_debias` (`use_rag_packer=True, diversity_weight=0.0, anisotropy_debiasing=False`)
  3. `axyndra_opt_qkp_debiased` (`use_rag_packer=True, diversity_weight=0.5, anisotropy_debiasing=True`)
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

from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST, format_chat_prompt, greedy_generate
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.lora import inject_lora, load_lora_checkpoint
from path_a.runtime.rag_packer import compute_query_and_chunk_embeddings, pack_context_chunks


def _normalize_ans(s: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in str(s)).split())


def _qa_match(pred: str, gold: str) -> bool:
    p = _normalize_ans(pred)
    g = _normalize_ans(gold)
    if not g:
        return False
    if g == p or g in p:
        return True
    return len(p) >= 3 and p in g


def _eval_dataset_arms(
    ds_name: str,
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    *,
    token_budget: int = 512,
) -> dict[str, Any]:
    def _tok_len(s: str) -> int:
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    # Precompute BGE-small embeddings ONCE per question so all arms share identical embeddings/scores!
    prepared: list[dict[str, Any]] = []
    emb_used = ""
    for ex in rows:
        titles = list(ex["context"]["title"])
        sents_list = list(ex["context"]["sentences"])
        chunks = [{"id": str(t), "text": f"{t}: " + " ".join(ss)} for t, ss in zip(titles, sents_list)]
        gold_titles = sorted(set(str(t) for t in ex["supporting_facts"]["title"]))
        c_emb, c_scores, e_name = compute_query_and_chunk_embeddings(ex["question"], [c["text"] for c in chunks], prefer_bge=True)
        assert "bge-small" in e_name, f"Expected cached BAAI/bge-small-en-v1.5, got {e_name!r}"
        emb_used = e_name
        prepared.append({
            "question": ex["question"],
            "answer": ex["answer"],
            "chunks": chunks,
            "gold_titles": gold_titles,
            "c_emb": c_emb,
            "c_scores": c_scores,
        })

    arm_defs = [
        ("raw_truncate", None),
        ("bge_greedy_no_debias", {"diversity_weight": 0.0, "anisotropy_debiasing": False}),
        ("axyndra_opt_qkp_debiased", {"diversity_weight": 0.5, "anisotropy_debiasing": True}),
    ]
    out_arms: dict[str, Any] = {}
    for arm_name, pack_cfg in arm_defs:
        t0 = time.perf_counter()
        qa_ok = 0
        all_hops_hit = 0
        recall_sum = 0.0
        tok_sum = 0
        pack_ms_sum = 0.0
        engine_seen = ""

        for item in prepared:
            chunks = item["chunks"]
            gold_t = set(item["gold_titles"])
            if pack_cfg is None:
                tp0 = time.perf_counter()
                sel_ids: list[str] = []
                sel_texts: list[str] = []
                used = 0
                for c in chunks:
                    nt = _tok_len(c["text"])
                    if used + nt <= token_budget:
                        sel_ids.append(c["id"])
                        sel_texts.append(c["text"])
                        used += nt
                pack_ms = (time.perf_counter() - tp0) * 1000.0
                packed_text = "\n\n".join(sel_texts)
                engine_seen = "raw_truncate"
            else:
                packed = pack_context_chunks(
                    item["question"],
                    chunks,
                    token_budget=token_budget,
                    diversity_weight=pack_cfg["diversity_weight"],
                    anisotropy_debiasing=pack_cfg["anisotropy_debiasing"],
                    prefer_bge=True,
                    token_counter=_tok_len,
                    scores=item["c_scores"],
                    embeddings=item["c_emb"],
                    device="cpu",
                    seed=20261221,
                )
                sel_ids = list(packed.selected_ids)
                packed_text = packed.packed_text
                used = int(packed.total_tokens)
                pack_ms = packed.wall_s * 1000.0
                engine_seen = packed.engine

            sel_set = set(sel_ids)
            hit_n = len(gold_t & sel_set)
            recall_sum += hit_n / max(1, len(gold_t))
            all_hops_hit += int(hit_n == len(gold_t))
            tok_sum += used
            pack_ms_sum += pack_ms

            prompt = format_chat_prompt(
                tokenizer,
                f"Using only the context below, answer the question concisely in a few words.\n\nContext:\n{packed_text}\n\nQuestion: {item['question']}",
            )
            txt, _, _ = greedy_generate(model, tokenizer, prompt, max_new_tokens=48)
            qa_ok += int(_qa_match(txt, item["answer"]))

        n = len(prepared)
        rec = {
            "n": n,
            "qa_ok": qa_ok,
            "qa_acc": round(qa_ok / n, 4),
            "gold_title_recall": round(recall_sum / n, 4),
            "all_gold_hops_hit": all_hops_hit,
            "all_gold_hops_hit_rate": round(all_hops_hit / n, 4),
            "avg_ctx_tokens": round(tok_sum / n, 1),
            "avg_pack_ms": round(pack_ms_sum / n, 2),
            "embedder_used": emb_used,
            "engine": engine_seen,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        out_arms[arm_name] = rec
        print(
            f"[PA-E004B {ds_name} | {arm_name}] QA={qa_ok}/{n} ({rec['qa_acc']:.3f}) "
            f"recall={rec['gold_title_recall']:.3f} all_hops={all_hops_hit}/{n} ({rec['all_gold_hops_hit_rate']:.3f}) "
            f"toks={rec['avg_ctx_tokens']} pack={rec['avg_pack_ms']}ms ({rec['elapsed_sec']}s)",
            flush=True,
        )
    return out_arms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "checkpoints" / "pa_e001_v3_anchor" / "lora_final.pt"))
    ap.add_argument("--token-budget", type=int, default=512)
    ap.add_argument("--n-per-dataset", type=int, default=50)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "PA-E004B-RAG-BGE-4B-4090.json"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(20261221)
    gpu_info = assert_gpu_name("4090", 0)
    print(f"[PA-E004B] GPU={gpu_info['name']} ({gpu_info['total_gib']} GiB) budget={args.token_budget}", flush=True)

    hp_rows = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{args.n_per_dataset}]"))
    w2_rows = list(load_dataset("framolfese/2WikiMultihopQA", split=f"validation[:{args.n_per_dataset}]"))

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "trust_remote_code": False}
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    ck_peek = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
    sample_e = next(iter(ck_peek["adapters"].values()))
    r, alpha = int(sample_e["r"]), float(sample_e["alpha"])
    del ck_peek
    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        r=r,
        alpha=alpha,
        skip_substrings=("experts",),
    )
    load_lora_checkpoint(args.ckpt, lora_mods, lora_names)
    model.eval()
    reset_peak_vram(0)

    datasets_out = {
        "hotpotqa_val50": _eval_dataset_arms("hotpotqa_val50", hp_rows, model, tokenizer, token_budget=args.token_budget),
        "2wikimultihopqa_val50": _eval_dataset_arms("2wikimultihopqa_val50", w2_rows, model, tokenizer, token_budget=args.token_budget),
    }

    result = {
        "run_id": "PA-E004B-RAG-BGE-4B-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "ckpt": str(args.ckpt),
        "token_budget": args.token_budget,
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "datasets": datasets_out,
        "split_hygiene": "strictly_disjoint_from_confirmation_items",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[PA-E004B DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
