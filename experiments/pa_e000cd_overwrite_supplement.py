"""PA-E000C2 / PA-E000D2: Standalone Multi-Overwrite State Ledger Supplement (`d in {1, 2, 4, 6}`).

Fixes the `p.family == "multi_overwrite"` filter bug in the original PA-E000C/D sub-eval
(where families are named `multi_overwrite_d2`, `multi_overwrite_d4`, `multi_overwrite_d6`)
without overwriting the immutable original PA-E000C/D baseline JSONs.
"""
from __future__ import annotations

import argparse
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

from path_a.eval.harness import format_chat_prompt, greedy_generate
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
    first_write_nl_control,
)
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(20261221)
    gpu_info = assert_gpu_name(args.expect_gpu, 0)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    wt_json = REPO_ROOT / "data" / "wikitext2_test_paragraphs.json"
    assert wt_json.exists(), f"Missing {wt_json}"
    wt_paras = json.loads(wt_json.read_text(encoding="utf-8"))

    prompts, _ = build_frozen_nl_state_benchmark(
        wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=4, seed=20261221
    )
    selected = [
        p
        for p in prompts
        if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
        or p.family.startswith("multi_overwrite")
    ]
    assert len(selected) >= 16, f"Expected >=16 prompts, got {len(selected)}"

    exact_ctrl_ok = 0
    stale_ctrl_ok = 0
    tot_q = 0
    for pr in selected:
        for q in pr.queries:
            tot_q += 1
            exact_ctrl_ok += int(
                classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"]
            )
            stale_ctrl_ok += int(
                classify_nl_prediction(first_write_nl_control(pr.context_text, q.question_text), q)["exact"]
            )
    assert exact_ctrl_ok == tot_q, f"Exact parser failed: {exact_ctrl_ok}/{tot_q}"
    assert stale_ctrl_ok < tot_q, f"Stale control should fail overwrites: {stale_ctrl_ok}/{tot_q}"
    print(
        f"[{args.run_id}] {len(selected)} prompts, {tot_q} queries | "
        f"exact_ctrl={exact_ctrl_ok}/{tot_q} stale_ctrl={stale_ctrl_ok}/{tot_q}",
        flush=True,
    )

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
    model.eval()
    reset_peak_vram(0)

    overall_ok = 0
    by_depth: dict[str, list[int]] = {}
    by_len: dict[str, list[int]] = {}
    stale_mod = [0, 0]
    bleed_unaff = [0, 0]
    records: list[dict[str, Any]] = []

    for pi, pr in enumerate(selected):
        q_recs = []
        for q in pr.queries:
            prompt = format_chat_prompt(tokenizer, f"{pr.context_text}\n\n{q.question_text}")
            txt, nt, dt = greedy_generate(model, tokenizer, prompt, max_new_tokens=12)
            sc = classify_nl_prediction(txt, q)
            ok = int(sc["exact"])
            overall_ok += ok
            dk = str(q.overwrite_depth)
            by_depth.setdefault(dk, [0, 0])
            by_depth[dk][0] += ok
            by_depth[dk][1] += 1
            lk = str(pr.target_len_tokens)
            by_len.setdefault(lk, [0, 0])
            by_len[lk][0] += ok
            by_len[lk][1] += 1
            if q.role == "modified":
                stale_mod[0] += int(sc["stale_intrusion"])
                stale_mod[1] += 1
            elif q.role == "unaffected":
                bleed_unaff[0] += int(sc["cross_key_bleed"])
                bleed_unaff[1] += 1
            q_recs.append(
                {
                    "query_id": q.query_id,
                    "role": q.role,
                    "depth": q.overwrite_depth,
                    "len": pr.target_len_tokens,
                    "pred": txt.strip()[:24],
                    "gold": q.gold_code,
                    "ok": bool(ok),
                    "stale_intrusion": bool(sc["stale_intrusion"]),
                    "cross_key_bleed": bool(sc["cross_key_bleed"]),
                    "stale_index": sc["stale_index"],
                    "gen_toks": nt,
                    "dt_s": round(dt, 3),
                }
            )
        records.append({"prompt_id": pr.prompt_id, "family": pr.family, "len": pr.target_len_tokens, "queries": q_recs})
        if (pi + 1) % 4 == 0 or pi + 1 == len(selected):
            print(f"  [{pi+1}/{len(selected)}] ok={overall_ok}/{sum(v[1] for v in by_depth.values())}", flush=True)

    result = {
        "run_id": args.run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "load_4bit": bool(args.load_4bit),
        "gpu": gpu_info,
        "vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_prompts": len(selected),
        "n_queries": tot_q,
        "exact_ctrl": f"{exact_ctrl_ok}/{tot_q}",
        "stale_ctrl": f"{stale_ctrl_ok}/{tot_q}",
        "overall": f"{overall_ok}/{tot_q}",
        "overall_acc": round(overall_ok / max(1, tot_q), 4),
        "by_depth": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(by_depth.items())},
        "by_len": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(by_len.items())},
        "stale_intrusion_on_modified": f"{stale_mod[0]}/{stale_mod[1]}",
        "bleed_on_unaffected": f"{bleed_unaff[0]}/{bleed_unaff[1]}",
        "records": records,
    }
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] {result['overall']} | by_depth={result['by_depth']} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
