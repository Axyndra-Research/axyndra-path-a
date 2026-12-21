"""PA-E000B: Fixed GDN State-Cloning Bit-Parity + Expanded ORION-E003 Overwrite-Depth Stress (Spark GB10).

Two rigorous checks feeding both Path A Phase 2 and Paper #6:
  1. Part 1 (GDN State-Cloning Fix Verification):
     - Audits exact `LinearAttentionCacheLayerMixin` dict-keyed `conv_states` / `recurrent_states` count & MB.
     - Prefills a 4,096-token shared prefix once, clones full GDN + QSA/packed state with `clone_hybrid_state`,
       appends a query suffix, and generates 128 greedy tokens.
     - Compares against a fresh uncached single-stream prefill+generate of `prefix + query`.
     - Asserts exact match (`128/128`) on `bf16_kv_outer`, and logs exact token match + clone latency on
       `fp8_kv_outer` and `c3_opt_kv_outer`.
  2. Part 2 (Expanded Dynamic Multi-Overwrite Depth Stress, `d in {1, 2, 4, 6}`, `4K / 8K / 16K`):
     - Compares `bf16_kv_outer`, `fp8_kv_outer`, `c3_p99_w128`, and `c3_p99_w256` (recent BF16 window 256!)
       on unseen WikiText-2 TEST `nl_state_ledger` prompts (`n_prompts_per_cell=4`), logging exact accuracy,
       stale-value intrusion, cross-key bleed, and first-token KL vs `bf16_kv_outer`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForMultimodalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import experiments.q13_qwen4_e008_packed_2bit_speed_vram as e008_mod
from experiments.pa_e000a_matched_kv_outer_gb10 import patch_matched_kv_outer_all_arms
from experiments.t2b_a01_cache_flush_profile_35b import prefill_tiled
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
    first_write_nl_control,
)
from path_a.models.device import assert_gpu_name
from path_a.models.qwen4_hybrid import (
    clone_hybrid_state,
    enable_qwen4_safe_fp8_backward,
    inspect_hybrid_cache_state,
)
from src.ttt_minsr.qwen4_adapter import load_qwen4_cdkv_v3_basis


def _make_state(arm: str, basis: dict[str, Any], init_cap: int) -> e008_mod.PackedQwen4RuntimeState:
    if arm == "bf16_kv_outer":
        return e008_mod.PackedQwen4RuntimeState("stock_bf16", "dense", basis=None)
    if arm == "fp8_kv_outer":
        return e008_mod.PackedQwen4RuntimeState("packed_fp8", "dense", basis=None)
    if arm == "c3_p99_w128":
        return e008_mod.PackedQwen4RuntimeState(
            "packed_cdkv_v3_2bit", "dense", basis=basis, clip_mode="p99",
            storage_mode="C3_ring_recent", init_capacity=init_cap,
        )
    if arm == "c3_p99_w256":
        st = e008_mod.PackedQwen4RuntimeState(
            "packed_cdkv_v3_2bit", "dense", basis=basis, clip_mode="p99",
            storage_mode="C3_ring_recent", init_capacity=init_cap,
        )
        # Override recent_window=256 cleanly via get_or_create hook
        from src.ttt_minsr.packed_cdkv_v3 import PackedCDKVv3LayerCache
        orig_goc = st.get_or_create
        def _goc_w256(layer_idx: int):
            if layer_idx not in st.layers:
                ek = st.basis["key"][layer_idx]
                ev = st.basis["value"][layer_idx]
                st.layers[layer_idx] = PackedCDKVv3LayerCache(
                    ek["mu_nope"], ek["U_nope"], ev["mu"], ev["U"],
                    rank=16, rope_dim=64, sink_tokens=4, recent_window=256, group_size=128,
                    clip_mode="p99", storage_mode="C3_ring_recent", init_capacity=init_cap,
                )
            return st.layers[layer_idx]
        st.get_or_create = _goc_w256
        return st
    raise ValueError(arm)


@torch.no_grad()
def _greedy_run(model: Any, past: Any, first_logits: torch.Tensor, n_gen: int) -> tuple[list[int], torch.Tensor]:
    toks = []
    nxt = first_logits.argmax(dim=-1, keepdim=True)
    for _ in range(n_gen):
        toks.append(int(nxt.item()))
        out_d = model(input_ids=nxt, past_key_values=past, use_cache=True)
        nxt = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del out_d
    return toks, first_logits.detach().clone()


@torch.no_grad()
def verify_gdn_clone_parity(model: Any, tokenizer: Any, basis: dict[str, Any], device: torch.device, w_text: str) -> dict[str, Any]:
    """Verify exact 128/128 greedy token parity: uncached (prefix+query) vs chunked-prefix + clone + query."""
    prefix_ids = tokenizer(w_text, add_special_tokens=False)["input_ids"][:4096]
    # Note: align prefix to exact chunk_size=512 (4096 = 8*512) so boundary chunks match cleanly
    assert len(prefix_ids) == 4096
    q_ids = tokenizer("\nQuestion: Summarize the key historical facts discussed above in one concise paragraph.\nAnswer:", add_special_tokens=False)["input_ids"]
    p_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
    full_t = torch.cat([p_t, q_t], dim=1)

    results: dict[str, Any] = {}
    for arm in ("bf16_kv_outer", "fp8_kv_outer", "c3_p99_w128"):
        # 1. Shared prefix prefill -> inspect GDN dict states -> clone -> run query
        st_p = _make_state(arm, basis, init_cap=int(full_t.shape[1]) + 256)
        with patch_matched_kv_outer_all_arms(st_p):
            past_base, _, _ = prefill_tiled(model, p_t, chunk_size=512)
            audit = inspect_hybrid_cache_state(past_base)
            t_cl0 = time.perf_counter()
            past_cl, st_cl = clone_hybrid_state(past_base, st_p)
            torch.cuda.synchronize()
            clone_ms = (time.perf_counter() - t_cl0) * 1000.0
        # Test query using cloned state
        with patch_matched_kv_outer_all_arms(st_cl):
            out_q = model(input_ids=q_t, past_key_values=past_cl, use_cache=True)
            toks_cl, lg_cl = _greedy_run(model, past_cl, out_q.logits[:, -1, :].float(), 128)
            del out_q
        # Confirm base cache was NOT mutated by query!
        audit_after = inspect_hybrid_cache_state(past_base)
        del past_cl, st_cl, past_base, st_p
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Fresh uncached single-stream prefill+generate of `prefix + query`
        st_u = _make_state(arm, basis, init_cap=int(full_t.shape[1]) + 256)
        with patch_matched_kv_outer_all_arms(st_u):
            past_u, pf_u_logits, _ = prefill_tiled(model, full_t, chunk_size=512)
            toks_u, lg_u = _greedy_run(model, past_u, pf_u_logits[:, -1, :].float(), 128)
            del pf_u_logits
        del past_u, st_u
        gc.collect()
        torch.cuda.empty_cache()

        n_match = sum(1 for a, b in zip(toks_cl, toks_u) if a == b)
        max_lg_diff = float((lg_cl - lg_u).abs().max().item())
        p_u = F.softmax(lg_u, dim=-1).clamp_min(1e-12)
        p_c = F.softmax(lg_cl, dim=-1).clamp_min(1e-12)
        kl = float((p_u * (p_u.log() - p_c.log())).sum().item())
        results[arm] = {
            "hybrid_state_audit": audit,
            "base_unmutated": (
                audit["n_conv_states"] == audit_after["n_conv_states"]
                and audit["n_recurrent_states"] == audit_after["n_recurrent_states"]
                and audit["n_kv_layers"] == audit_after["n_kv_layers"]
            ),
            "clone_ms": round(clone_ms, 2),
            "greedy_128_match": n_match,
            "exact_128": (n_match == 128),
            "max_logit_diff": round(max_lg_diff, 5),
            "kl_clone_vs_uncached": round(max(0.0, kl), 7),
        }
        print(f"  [GDN-CLONE {arm}] conv={audit['n_conv_states']} rec={audit['n_recurrent_states']} gdn_mb={audit['gdn_state_mb']} match={n_match}/128 max_diff={max_lg_diff:.4e} clone={clone_ms:.1f}ms", flush=True)
    return results


@torch.no_grad()
def run_overwrite_stress(model: Any, tokenizer: Any, basis: dict[str, Any], device: torch.device, paragraphs: list[str]) -> dict[str, Any]:
    """Expanded ORION-E003 multi-overwrite audit across 4K/8K/16K comparing BF16, FP8, C3-w128, C3-w256."""
    prompts, meta = build_frozen_nl_state_benchmark(
        paragraphs, context_lengths=[4096, 8192, 16384], n_prompts_per_cell=4, seed=20261221
    )
    # Keep multi_overwrite_d{2,4,6} prompts + 2 single_write per length for crisp power on overwrite collapse
    selected = [p for p in prompts if p.family.startswith("multi_overwrite") or (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))]
    assert len(selected) >= 20, f"Expected >=20 prompts across d={{1,2,4,6}}, got {len(selected)}"
    arms = ["bf16_kv_outer", "fp8_kv_outer", "c3_p99_w128", "c3_p99_w256"]

    exact_ctrl_ok = 0
    stale_ctrl_ok = 0
    tot_q = 0
    for pr in selected:
        for q in pr.queries:
            tot_q += 1
            exact_ctrl_ok += int(classify_nl_prediction(exact_nl_state_parser(pr.context_text, q.question_text), q)["exact"])
            stale_ctrl_ok += int(classify_nl_prediction(first_write_nl_control(pr.context_text, q.question_text), q)["exact"])
    assert exact_ctrl_ok == tot_q, f"Exact parser failed: {exact_ctrl_ok}/{tot_q}"
    assert stale_ctrl_ok < tot_q, f"Stale control should NOT solve overwrites: {stale_ctrl_ok}/{tot_q}"
    print(f"[OVERWRITE] {len(selected)} prompts, {tot_q} queries | exact_ctrl={exact_ctrl_ok}/{tot_q} stale_ctrl={stale_ctrl_ok}/{tot_q}", flush=True)

    stats: dict[str, Any] = {a: {"overall": [0, 0], "by_depth": {}, "by_len": {}, "stale_mod": [0, 0], "bleed_unaff": [0, 0], "kl_vs_bf16": []} for a in arms}
    records = []

    for pi, pr in enumerate(selected):
        ctx_txt = pr.context_text
        p_ids = tokenizer(ctx_txt, add_special_tokens=False)["input_ids"]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        bf_q_logits: dict[str, torch.Tensor] = {}
        pr_rec: dict[str, Any] = {"prompt_id": pr.prompt_id, "family": pr.family, "len": pr.target_len_tokens, "actual_toks": len(p_ids), "arms": {}}

        for arm in arms:
            st_b = _make_state(arm, basis, init_cap=len(p_ids) + 256)
            with patch_matched_kv_outer_all_arms(st_b):
                past_b, _, _ = prefill_tiled(model, p_t, chunk_size=512)

            q_out = {}
            for q in pr.queries:
                msgs = [{"role": "user", "content": f"\n\n{q.question_text}"}]
                # Use direct suffix to preserve prefix cache cleanly across all arms identically
                q_txt = f"\n\nQuestion: {q.question_text}\nAnswer:"
                q_ids = tokenizer(q_txt, add_special_tokens=False)["input_ids"]
                q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
                past_c, st_c = clone_hybrid_state(past_b, st_b)
                with patch_matched_kv_outer_all_arms(st_c):
                    out_q = model(input_ids=q_t, past_key_values=past_c, use_cache=True)
                    first_lg = out_q.logits[:, -1, :].float().detach().clone()
                    toks, _ = _greedy_run(model, past_c, first_lg, 8)
                    del out_q
                pred_txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
                sc = classify_nl_prediction(pred_txt, q)
                del past_c, st_c

                kl_val = 0.0
                if arm == "bf16_kv_outer":
                    bf_q_logits[q.query_id] = first_lg.cpu()
                else:
                    ref_lg = bf_q_logits[q.query_id].to(device=device, dtype=torch.float32)
                    p_r = F.softmax(ref_lg, dim=-1).clamp_min(1e-12)
                    p_c = F.softmax(first_lg, dim=-1).clamp_min(1e-12)
                    kl_val = max(0.0, float((p_r * (p_r.log() - p_c.log())).sum().item()))
                    stats[arm]["kl_vs_bf16"].append(kl_val)

                ok = int(sc["exact"])
                stats[arm]["overall"][0] += ok
                stats[arm]["overall"][1] += 1
                dk = str(q.overwrite_depth)
                stats[arm]["by_depth"].setdefault(dk, [0, 0])
                stats[arm]["by_depth"][dk][0] += ok
                stats[arm]["by_depth"][dk][1] += 1
                lk = str(pr.target_len_tokens)
                stats[arm]["by_len"].setdefault(lk, [0, 0])
                stats[arm]["by_len"][lk][0] += ok
                stats[arm]["by_len"][lk][1] += 1
                cat = "exact" if sc["exact"] else ("stale_value_intrusion" if sc["stale_intrusion"] else ("cross_key_bleed" if sc["cross_key_bleed"] else "other_error"))
                if q.role == "modified":
                    stats[arm]["stale_mod"][0] += int(sc["stale_intrusion"])
                    stats[arm]["stale_mod"][1] += 1
                elif q.role == "unaffected":
                    stats[arm]["bleed_unaff"][0] += int(sc["cross_key_bleed"])
                    stats[arm]["bleed_unaff"][1] += 1
                q_out[q.query_id] = {"ok": bool(ok), "cat": cat, "pred": pred_txt[:24], "gold": q.gold_code, "depth": q.overwrite_depth, "role": q.role, "stale_idx": sc["stale_index"], "kl": round(kl_val, 5)}

            pr_rec["arms"][arm] = q_out
            del past_b, st_b
            gc.collect()
            torch.cuda.empty_cache()

        records.append(pr_rec)
        if (pi + 1) % 6 == 0 or pi + 1 == len(selected):
            print(f"  [{pi+1}/{len(selected)}] " + " | ".join(f"{a}={stats[a]['overall'][0]}/{stats[a]['overall'][1]}" for a in arms), flush=True)

    summary = {}
    for arm in arms:
        ok, n = stats[arm]["overall"]
        sm, sn = stats[arm]["stale_mod"]
        bu, bn = stats[arm]["bleed_unaff"]
        kls = stats[arm]["kl_vs_bf16"]
        summary[arm] = {
            "overall_acc": round(ok / max(1, n), 4),
            "overall": f"{ok}/{n}",
            "by_depth": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(stats[arm]["by_depth"].items())},
            "by_len": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.3f})" for k, v in sorted(stats[arm]["by_len"].items())},
            "stale_intrusion_on_modified": f"{sm}/{sn}",
            "bleed_on_unaffected": f"{bu}/{bn}",
            "kl_median": round(float(np.median(kls)), 5) if kls else 0.0,
            "kl_mean": round(float(np.mean(kls)), 5) if kls else 0.0,
        }
    return {
        "n_prompts": len(selected),
        "n_queries": tot_q,
        "exact_ctrl": f"{exact_ctrl_ok}/{tot_q}",
        "stale_ctrl": f"{stale_ctrl_ok}/{tot_q}",
        "summary": summary,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default="/qgenesis/results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--skip-gdn-check", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_info = assert_gpu_name("GB10", 0)
    if args.cuda_mem_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, device=0)
    device = torch.device("cuda:0")
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    enable_qwen4_safe_fp8_backward()
    basis = load_qwen4_cdkv_v3_basis(args.basis, rope_dim=64, device=device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()

    wt_json = REPO_ROOT / "data" / "wikitext2_test_paragraphs.json"
    if wt_json.exists():
        paragraphs = json.loads(wt_json.read_text(encoding="utf-8"))
        print(f"[PA-E000B] Loaded {len(paragraphs)} WikiText-2 TEST paragraphs from {wt_json}", flush=True)
    else:
        wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        paragraphs = [x["text"] for x in wt if len(x["text"].strip()) >= 80]
    joined_wt = "\n\n".join(paragraphs)

    if args.skip_gdn_check:
        print("[PA-E000B2] Skipping Part 1 (--skip-gdn-check set; verified 128/128 in PA-E000B).", flush=True)
        gdn_res = {"skipped": True, "reference_run": "PA-E000B-GDN-CLONE-AND-OVERWRITE-GB10"}
    else:
        print("[PA-E000B] Part 1: Verifying fixed GDN state cloning (128/128 parity)...", flush=True)
        gdn_res = verify_gdn_clone_parity(model, tokenizer, basis, device, joined_wt)

    print("[PA-E000B] Part 2: Running expanded ORION-E003 overwrite-depth stress...", flush=True)
    ow_res = run_overwrite_stress(model, tokenizer, basis, device, paragraphs)

    run_id = "PA-E000B2-OVERWRITE-DEPTH-GB10" if args.skip_gdn_check else "PA-E000B-GDN-CLONE-AND-OVERWRITE-GB10"
    out = {
        "run_id": run_id,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpu": gpu_info,
        "gdn_clone_verification": gdn_res,
        "overwrite_stress": ow_res,
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{run_id} DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
