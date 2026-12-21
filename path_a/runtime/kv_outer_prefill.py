"""Matched KV-Outer Tiled Prefill Attention across BF16, FP8, and CD-KV v3 (Path A).

Closes the control caveat from T2B-A13b: runs the EXACT same KV-outer online-softmax tiled
prefill loop order (`outer kv_tile, inner q_tile`) for ALL THREE arms (`bf16_oracle`,
`fp8_e4m3`, and `c3_fast_p99`) so cold prefill comparisons are 100% apples-to-apples!
"""
from __future__ import annotations

from typing import Any, Callable

import torch


@torch.no_grad()
def tiled_prefill_kv_outer(
    q: torch.Tensor,
    total_kv_len: int,
    h_kv: int,
    get_kv_slice: Callable[[int, int], tuple[torch.Tensor, torch.Tensor]],
    scaling: float,
    attention_mask: torch.Tensor | None = None,
    *,
    q_tile: int = 256,
    kv_tile: int = 2048,
) -> torch.Tensor:
    """Identical KV-outer online-softmax tiled causal/masked attention for any KV storage backend.

    `get_kv_slice(ks, ke)` must return `(k_tile, v_tile)` of shape `(B, H_kv, ke - ks, D)`.
    """
    orig_dtype = q.dtype
    B, H_q, Q_len, D = q.shape
    G = H_q // h_kv
    q_start_pos = total_kv_len - Q_len

    m_all = torch.full((B, H_q, Q_len), -1e20, device=q.device, dtype=torch.float32)
    l_all = torch.zeros((B, H_q, Q_len), device=q.device, dtype=torch.float32)
    acc_all = torch.zeros((B, H_q, Q_len, D), device=q.device, dtype=torch.float32)
    q_f32 = q.float()
    q_pos_all = torch.arange(q_start_pos, q_start_pos + Q_len, device=q.device)[:, None]

    for ks in range(0, total_kv_len, kv_tile):
        ke = min(total_kv_len, ks + kv_tile)
        if attention_mask is None and ks >= q_start_pos + Q_len:
            break
        k_tile, v_tile = get_kv_slice(ks, ke)
        if G == 1:
            k_rep = k_tile.float()
            v_rep = v_tile.float()
        else:
            k_rep = k_tile.repeat_interleave(G, dim=1).float()
            v_rep = v_tile.repeat_interleave(G, dim=1).float()
        k_rep_t = k_rep.transpose(-1, -2)
        k_pos = torch.arange(ks, ke, device=q.device)[None, :] if attention_mask is None else None

        for qs in range(0, Q_len, q_tile):
            qe = min(Q_len, qs + q_tile)
            if attention_mask is None and ks >= q_start_pos + qe:
                continue
            q_blk = q_f32[:, :, qs:qe, :]
            scores = torch.matmul(q_blk, k_rep_t) * scaling
            if attention_mask is not None:
                m_slice = attention_mask[:, :, qs:qe, ks:ke]
                if m_slice.dtype == torch.bool:
                    scores = scores.masked_fill(~m_slice, -1e20)
                else:
                    scores = scores + m_slice.float()
            elif ke > q_start_pos + qs:
                causal_ok = k_pos <= q_pos_all[qs:qe]
                scores = scores.masked_fill(~causal_ok[None, None, :, :], -1e20)

            m_blk = scores.amax(dim=-1)
            m_prev = m_all[:, :, qs:qe]
            m_new = torch.maximum(m_prev, m_blk)
            alpha = torch.exp(m_prev - m_new)
            p = torch.exp(scores - m_new.unsqueeze(-1))
            l_all[:, :, qs:qe] = l_all[:, :, qs:qe] * alpha + p.sum(dim=-1)
            acc_all[:, :, qs:qe, :] = acc_all[:, :, qs:qe, :] * alpha.unsqueeze(-1) + torch.matmul(p, v_rep)
            m_all[:, :, qs:qe] = m_new
            del scores, p

        del k_tile, v_tile, k_rep, v_rep, k_rep_t

    return (acc_all / l_all.clamp_min(1e-20).unsqueeze(-1)).to(orig_dtype)
