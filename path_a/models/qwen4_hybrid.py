"""Qwen4-35B-A3B Hybrid Sparse-MoE & Gated-DeltaNet Cache Utilities (Path A).

Fixes the `inspect_hybrid_cache_state` and `clone_hybrid_state` blind spot discovered in T2B-A11
and ORION-E003: in `transformers 5.27+/5.28`, `LinearAttentionCacheLayerMixin` stores per-layer
GDN tensors in `dict[int, Tensor | None]` attributes (`conv_states` and `recurrent_states`)
plus `cumulative_length_linear`, NOT in lists or singular `conv_state`/`recurrent_state` fields.
Also properly clones `DynamicCompressedLayer` (`compressed_states`, `compression_tails`, `keys`,
`values`) and supports `PackedQwen4RuntimeState` with shared read-only basis refs.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch


def _iter_tensor_containers(obj: Any):
    """Yield `(state_idx_or_key, tensor)` pairs from dicts, lists, or bare tensors."""
    if torch.is_tensor(obj):
        yield (None, obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if torch.is_tensor(v):
                yield (k, v)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if torch.is_tensor(v):
                yield (i, v)


def inspect_hybrid_cache_state(past: Any) -> dict[str, Any]:
    """Accurately audit ALL GDN linear-attention tensors and QSA attention KV states in Qwen4 caches."""
    if past is None:
        return {
            "cache_class": "None",
            "n_layers_total": 0,
            "n_conv_states": 0,
            "n_recurrent_states": 0,
            "n_kv_layers": 0,
            "n_compressed_streams": 0,
            "gdn_state_mb": 0.0,
            "qsa_indexer_mb": 0.0,
            "has_linear_recurrent_state": False,
        }

    n_conv = 0
    n_rec = 0
    n_kv = 0
    n_comp = 0
    gdn_bytes = 0
    idx_bytes = 0
    n_total = 0

    for attr in ("conv_states", "recurrent_states"):
        for _, t in _iter_tensor_containers(getattr(past, attr, None)):
            if attr == "conv_states":
                n_conv += 1
            else:
                n_rec += 1
            gdn_bytes += int(t.numel() * t.element_size())

    layers = getattr(past, "layers", None)
    if layers is not None:
        n_total = len(layers)
        for lay in layers:
            for attr in ("conv_states", "conv_state"):
                for _, t in _iter_tensor_containers(getattr(lay, attr, None)):
                    n_conv += 1
                    gdn_bytes += int(t.numel() * t.element_size())
            for attr in ("recurrent_states", "recurrent_state"):
                for _, t in _iter_tensor_containers(getattr(lay, attr, None)):
                    n_rec += 1
                    gdn_bytes += int(t.numel() * t.element_size())
            for attr in ("compressed_states", "compression_tails"):
                for _, t in _iter_tensor_containers(getattr(lay, attr, None)):
                    n_comp += 1
                    idx_bytes += int(t.numel() * t.element_size())
            k = getattr(lay, "keys", None)
            if (torch.is_tensor(k) and k.numel() > 0) or getattr(lay, "_qgenesis_packed_seq_len", 0) > 0:
                n_kv += 1

    return {
        "cache_class": type(past).__name__,
        "n_layers_total": n_total,
        "n_conv_states": n_conv,
        "n_recurrent_states": n_rec,
        "n_kv_layers": n_kv,
        "n_compressed_streams": n_comp,
        "gdn_state_mb": round(gdn_bytes / (1024 ** 2), 4),
        "qsa_indexer_mb": round(idx_bytes / (1024 ** 2), 4),
        "has_linear_recurrent_state": (n_conv > 0 or n_rec > 0),
    }


def _clone_value(val: Any) -> Any:
    if torch.is_tensor(val):
        return val.detach().clone()
    if isinstance(val, dict):
        return {k: _clone_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_clone_value(v) for v in val)
    return copy.deepcopy(val)


def clone_hf_hybrid_cache(past: Any) -> Any:
    """Explicit, tensor-safe deep clone of HF `DynamicCache` including all dict-keyed GDN states
    (`conv_states`, `recurrent_states`, `cumulative_length_linear`) and QSA compressed streams.

    Avoids `copy.deepcopy` pitfalls with `torch._dynamo.mark_static_address` tensors.
    """
    if past is None:
        return None
    cls = type(past)
    new_cache = cls.__new__(cls)
    for k, v in past.__dict__.items():
        if k == "layers":
            new_layers = []
            for lay in v:
                lcls = type(lay)
                new_lay = lcls.__new__(lcls)
                for lk, lv in lay.__dict__.items():
                    new_lay.__dict__[lk] = _clone_value(lv)
                new_layers.append(new_lay)
            new_cache.__dict__["layers"] = new_layers
        else:
            new_cache.__dict__[k] = _clone_value(v)
    return new_cache


def clone_packed_layer_cache(lc: Any) -> Any:
    """Clone a packed KV layer cache (`PackedCDKVv3LayerCache` or `PackedFP8LayerCache`) without duplicating read-only basis."""
    basis_attrs = {"mu_k_nope", "U_k_nope", "mu_v", "U_v"}
    lcls = type(lc)
    new_lc = lcls.__new__(lcls)
    for k, v in lc.__dict__.items():
        if k in basis_attrs:
            new_lc.__dict__[k] = v  # read-only shared basis reference
        else:
            new_lc.__dict__[k] = _clone_value(v)
    return new_lc


def clone_hybrid_state(past: Any, state: Any | None = None) -> tuple[Any, Any]:
    """Deep-clone BOTH HF hybrid cache (all 30 GDN dicts + 10 QSA compressed streams) and packed runtime state."""
    past_c = clone_hf_hybrid_cache(past)
    if state is None:
        return past_c, None
    scls = type(state)
    state_c = scls.__new__(scls)
    for k, v in state.__dict__.items():
        if k == "layers":
            state_c.__dict__["layers"] = {li: clone_packed_layer_cache(lc) for li, lc in v.items()}
        elif k == "basis":
            state_c.__dict__["basis"] = v  # read-only shared basis
        else:
            state_c.__dict__[k] = _clone_value(v)
    return past_c, state_c


def enable_qwen4_safe_fp8_backward() -> bool:
    """Patch `Qwen4MoeTextQSAIndexer.forward` to avoid Blackwell `sm_121` strideb=0 cuBLAS fault."""
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod
        if getattr(q4_mod.Qwen4MoeTextQSAIndexer, "_qgenesis_bmm_patched", False):
            return True

        def _safe_indexer_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            with torch.no_grad():
                batch_size, seq_length, _ = hidden_states.shape
                hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
                group_size = self.compress_ratio
                tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None
                cos, sin = position_embeddings
                qk = self.index_qk_proj(hidden_states)
                q, k = torch.split(
                    qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
                )
                q = q4_mod.apply_rotary_pos_emb(self.q_layernorm(q.reshape(*hidden_shape)), cos=cos, sin=sin, unsqueeze_dim=2)
                k = k.reshape(*hidden_shape).squeeze(2)
                rope_dim = cos.shape[-1]
                states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
                groups, tail = q4_mod.prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail, **kwargs)
                keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
                k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
                k = q4_mod.apply_rotary_pos_emb(k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2).squeeze(2)
                if cache is not None:
                    k = cache.update_compressed_states(k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups)
                q_2d = q.float().reshape(batch_size, seq_length * self.index_n_heads, self.index_head_dim).contiguous()
                k_t = k.float().transpose(-1, -2).contiguous()
                scores = torch.bmm(q_2d, k_t).reshape(batch_size, seq_length, self.index_n_heads, -1)
                scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
                return q4_mod.select_compression_indices(scores, attention_mask, self.token_budget, group_size=group_size, **kwargs)

        q4_mod.Qwen4MoeTextQSAIndexer.forward = _safe_indexer_forward
        q4_mod.Qwen4MoeTextQSAIndexer._qgenesis_bmm_patched = True
        return True
    except Exception:
        return False
