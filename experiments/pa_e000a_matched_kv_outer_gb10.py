"""PA-E000A: Matched KV-Outer Prefill & Cold Decode Crossover (Spark GB10).

Apples-to-apples control fixing T2B-A13b's caveat: ALL THREE arms (`bf16_oracle`, `fp8_e4m3`,
`C3_opt_kv_outer`) execute the EXACT same KV-outer online-softmax tiled prefill loop
(`outer kv_tile=2048, inner q_tile=256`).
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForMultimodalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Mount /qgenesis read-only for existing packed CUDA/Triton kernels & basis loader
import experiments.q13_qwen4_e008_packed_2bit_speed_vram as e008_mod
import experiments.t2b_a13b_prefill_opt_bench_35b as a13b_mod
from experiments.t2b_a01_cache_flush_profile_35b import make_fixed_synthetic_ids, prefill_tiled
from path_a.models.device import assert_gpu_name
from path_a.models.qwen4_hybrid import enable_qwen4_safe_fp8_backward
from path_a.runtime.kv_outer_prefill import tiled_prefill_kv_outer
from src.ttt_minsr.packed_cdkv_v3 import PackedCDKVv3LayerCache
from src.ttt_minsr.qwen4_adapter import load_qwen4_cdkv_v3_basis


@contextmanager
def patch_matched_kv_outer_all_arms(state: e008_mod.PackedQwen4RuntimeState, kv_tile: int = 2048, q_tile: int = 256):
    """Patch `Qwen4MoeTextAttention.forward` so BF16, FP8, and C3 ALL share `tiled_prefill_kv_outer`."""
    from transformers import cache_utils
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

    orig_forward = q4_mod.Qwen4MoeTextAttention.forward
    orig_get_seq_len = cache_utils.DynamicLayer.get_seq_length
    orig_deq = PackedCDKVv3LayerCache.dequantize_slice
    PackedCDKVv3LayerCache._orig_dequantize_slice = orig_deq
    PackedCDKVv3LayerCache.dequantize_slice = a13b_mod.dequantize_slice_fast

    def _packed_get_seq_length(self) -> int:
        p_len = getattr(self, "_qgenesis_packed_seq_len", None)
        if p_len is not None:
            return int(p_len)
        return orig_get_seq_len(self)

    def _matched_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ):
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q_len = hidden_states.shape[1]

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = q4_mod.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if state.mode == "stock_bf16":
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
            if q_len == 1:
                attn_output = e008_mod.fused_bf16_decode_attention(query_states, key_states, value_states, scaling=self.scaling)
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            else:
                attn_output = tiled_prefill_kv_outer(
                    query_states,
                    int(key_states.shape[2]),
                    int(key_states.shape[1]),
                    lambda ks, ke: (key_states[:, :, ks:ke, :], value_states[:, :, ks:ke, :]),
                    self.scaling,
                    None,
                    q_tile=q_tile,
                    kv_tile=kv_tile,
                )
                attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return self.o_proj(attn_output), None

        l_cache = state.get_or_create(self.layer_idx)
        l_cache.append(key_states, value_states)
        t_cur = l_cache.t_total
        if cache is not None:
            while len(cache.layers) <= self.layer_idx:
                cache.layers.append(cache_utils.DynamicLayer())
            cache.layers[self.layer_idx]._qgenesis_packed_seq_len = t_cur

        h_kv = int(key_states.shape[1])
        if q_len == 1:
            if state.mode == "packed_fp8":
                attn_output = e008_mod.fused_fp8_decode_attention(query_states, l_cache, scaling=self.scaling)
            else:
                attn_output = e008_mod.fused_cdkv_v3_decode_attention(query_states, l_cache, scaling=self.scaling)
            attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        else:
            attn_output = tiled_prefill_kv_outer(
                query_states,
                int(t_cur),
                h_kv,
                lambda ks, ke: l_cache.dequantize_slice(ks, ke, dtype=torch.bfloat16),
                self.scaling,
                None,
                q_tile=q_tile,
                kv_tile=kv_tile,
            )
            attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()

        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output), None

    q4_mod.Qwen4MoeTextAttention.forward = _matched_attn_forward
    cache_utils.DynamicLayer.get_seq_length = _packed_get_seq_length
    try:
        yield
    finally:
        q4_mod.Qwen4MoeTextAttention.forward = orig_forward
        cache_utils.DynamicLayer.get_seq_length = orig_get_seq_len
        PackedCDKVv3LayerCache.dequantize_slice = orig_deq


@torch.no_grad()
def run_arm_milestones(
    model: Any,
    basis: dict[str, Any],
    ids: torch.Tensor,
    arm: str,
    milestones: list[int],
    chunk_size: int = 512,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    seq_len = int(ids.shape[1])
    max_gen = max(milestones)
    if arm == "bf16_kv_outer":
        state = e008_mod.PackedQwen4RuntimeState("stock_bf16", "dense", basis=None)
    elif arm == "fp8_kv_outer":
        state = e008_mod.PackedQwen4RuntimeState("packed_fp8", "dense", basis=None)
    elif arm == "c3_opt_kv_outer":
        state = e008_mod.PackedQwen4RuntimeState(
            "packed_cdkv_v3_2bit", "dense", basis=basis, clip_mode="p99",
            storage_mode="C3_ring_recent", init_capacity=seq_len + max_gen + 64,
        )
    else:
        raise ValueError(arm)

    with patch_matched_kv_outer_all_arms(state, kv_tile=2048, q_tile=256):
        past, pf_logits, prefill_s = prefill_tiled(model, ids, chunk_size=chunk_size)
        last_lg = pf_logits[:, -1, :].float().detach().clone()
        nxt = pf_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del pf_logits

        ms_set = set(milestones)
        ms_times: dict[str, float] = {}
        gen_head: list[int] = []
        t_dec0 = time.perf_counter()
        for step in range(1, max_gen + 1):
            if step <= 32:
                gen_head.append(int(nxt.item()))
            out_d = model(input_ids=nxt, past_key_values=past, use_cache=True)
            nxt = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del out_d
            if step in ms_set:
                torch.cuda.synchronize()
                dec_s = time.perf_counter() - t_dec0
                ms_times[str(step)] = round(prefill_s + dec_s, 3)

        torch.cuda.synchronize()
        dec_total_s = time.perf_counter() - t_dec0
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        if arm == "bf16_kv_outer":
            kv_bytes = sum(
                int(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size())
                for l in past.layers if getattr(l, "keys", None) is not None
            )
            kv_mb = round(kv_bytes / (1024 ** 2), 3)
        else:
            kv_mb = round(sum(lc.memory_bytes() for lc in state.layers.values()) / (1024 ** 2), 3)

    del past, state
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "input_tokens": seq_len,
        "chunk_size": chunk_size,
        "prefill_s": round(prefill_s, 3),
        "decode_total_s": round(dec_total_s, 3),
        "decode_tok_s": round(max_gen / max(1e-6, dec_total_s), 2),
        "total_s_by_gen": ms_times,
        "kv_mb": kv_mb,
        "peak_alloc_gib": peak_gib,
        "gen_head_32": gen_head,
        "last_logits": last_lg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--basis", default="/qgenesis/results/tensorfold_qwen4_cdkv_v3/qwen4_35b_cdkv_v3_basis.safetensors")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.70)
    ap.add_argument("--reps-64k", type=int, default=3)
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
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype="auto", device_map={"": device}, trust_remote_code=True, use_kernels=False
    )
    model.eval()

    # Warmup
    ids_w = make_fixed_synthetic_ids(151936, 2048, seed=1, device=device)
    for arm in ("bf16_kv_outer", "fp8_kv_outer", "c3_opt_kv_outer"):
        r = run_arm_milestones(model, basis, ids_w, arm, [16], chunk_size=512)
        del r["last_logits"]

    arms = ["bf16_kv_outer", "fp8_kv_outer", "c3_opt_kv_outer"]
    ids_64k = make_fixed_synthetic_ids(151936, 65536, seed=20261221, device=device)
    ms_64k = [128, 512, 2048, 4096]
    reps_64k = []
    rng = random.Random(20261221)
    for rep in range(args.reps_64k):
        order = list(arms)
        rng.shuffle(order)
        print(f"[PA-E000A 64K rep {rep+1}/{args.reps_64k}] order={order}", flush=True)
        rec: dict[str, Any] = {"repeat": rep, "order": order, "arms": {}}
        lg_map = {}
        for arm in order:
            r = run_arm_milestones(model, basis, ids_64k, arm, ms_64k, chunk_size=512)
            lg_map[arm] = r.pop("last_logits")
            rec["arms"][arm] = r
            print(f"  {arm:16s} pf={r['prefill_s']:.2f}s tok/s={r['decode_tok_s']:.2f} tot={r['total_s_by_gen']} kv={r['kv_mb']:.1f}MB peak={r['peak_alloc_gib']:.2f}G", flush=True)
        p_bf = F.softmax(lg_map["bf16_kv_outer"], dim=-1).clamp_min(1e-12)
        for arm in ("fp8_kv_outer", "c3_opt_kv_outer"):
            pa = F.softmax(lg_map[arm], dim=-1).clamp_min(1e-12)
            rec["arms"][arm]["kl_vs_bf16"] = round(float((p_bf * (p_bf.log() - pa.log())).sum().item()), 6)
        del lg_map
        reps_64k.append(rec)

    summary_64k = {}
    for arm in arms:
        summary_64k[arm] = {
            "prefill_s_med": round(float(np.median([r["arms"][arm]["prefill_s"] for r in reps_64k])), 3),
            "prefill_s_all": [r["arms"][arm]["prefill_s"] for r in reps_64k],
            "decode_tok_s_med": round(float(np.median([r["arms"][arm]["decode_tok_s"] for r in reps_64k])), 2),
            "total_s_med_by_gen": {
                str(m): round(float(np.median([r["arms"][arm]["total_s_by_gen"][str(m)] for r in reps_64k])), 3)
                for m in ms_64k
            },
            "kv_mb_med": round(float(np.median([r["arms"][arm]["kv_mb"] for r in reps_64k])), 3),
            "peak_gib_max": max(r["arms"][arm]["peak_alloc_gib"] for r in reps_64k),
            "kl_vs_bf16_med": (
                0.0 if arm == "bf16_kv_outer"
                else round(float(np.median([r["arms"][arm]["kl_vs_bf16"] for r in reps_64k])), 6)
            ),
        }

    # 128K 1x verification
    ids_128k = make_fixed_synthetic_ids(151936, 131072, seed=20261222, device=device)
    ms_128k = [128, 2048, 4096]
    print("[PA-E000A 128K 1x]", flush=True)
    res_128k: dict[str, Any] = {}
    lg_128 = {}
    for arm in arms:
        r = run_arm_milestones(model, basis, ids_128k, arm, ms_128k, chunk_size=512)
        lg_128[arm] = r.pop("last_logits")
        res_128k[arm] = r
        print(f"  128K {arm:16s} pf={r['prefill_s']:.2f}s tok/s={r['decode_tok_s']:.2f} tot={r['total_s_by_gen']} kv={r['kv_mb']:.1f}MB peak={r['peak_alloc_gib']:.2f}G", flush=True)
    p_bf128 = F.softmax(lg_128["bf16_kv_outer"], dim=-1).clamp_min(1e-12)
    for arm in ("fp8_kv_outer", "c3_opt_kv_outer"):
        pa = F.softmax(lg_128[arm], dim=-1).clamp_min(1e-12)
        res_128k[arm]["kl_vs_bf16"] = round(float((p_bf128 * (p_bf128.log() - pa.log())).sum().item()), 6)

    out = {
        "run_id": "PA-E000A-MATCHED-KV-OUTER-GB10",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gpu": gpu_info,
        "summary_64k_3x": summary_64k,
        "reps_64k": reps_64k,
        "res_128k_1x": res_128k,
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[PA-E000A DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
