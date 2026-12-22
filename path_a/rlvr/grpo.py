"""DAPO-style Dynamic-Sampling GRPO + Anchor Top-K KL LoRA trainer (`path_a/rlvr/grpo.py`).

Upgraded for Stage 2 Iteration 2 (`PA-E001-V2`):
  - Dynamic sampling counts `target_updates` as ACTUAL non-zero-variance gradient updates!
  - `G=8`, `temperature=1.0`, `lr=3e-5`, sub-batched rollout generation (`4+4` when `prompt_len >= 1536`)
    to stay comfortably under 18 GiB VRAM even on 4,096-token overwrite prompts.
  - Balanced hard curriculum: 40% MATH L3-L5, 30% MBPP train+val, 20% Overwrite d in {4,6,8}, 10% hard GSM8K.
  - Exact reference policy pi_ref obtained with `lora_disabled(lora_mods)` (0 extra VRAM).
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from path_a.eval.harness import HELDOUT_CHAT_PROBES, eval_chat_retention, format_chat_prompt
from path_a.rlvr.anchor_kl import (
    CachedTopKAnchor,
    TRAIN_CHAT_ANCHORS,
    compute_anchor_topk_kl,
    precompute_anchor_topk,
)
from path_a.rlvr.lora import (
    LoRALinear,
    lora_disabled,
    lora_frobenius_norm,
    save_lora_checkpoint,
    trainable_lora_params,
)
from path_a.rlvr.verifiers import RLVRTask, score_task_response


@dataclass
class GRPOConfig:
    target_updates: int = 80
    max_attempts: int = 240
    group_size: int = 8
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    temperature: float = 1.0
    top_p: float = 0.95
    beta_kl: float = 0.04
    beta_anchor: float = 0.5
    entropy_normalize_anchor: bool = False
    reference_entropy: float = 3.8
    n_anchors_per_step: int = 2
    anchor_topk: int = 64
    max_grad_norm: float = 1.0
    eval_every_updates: int = 20
    max_heldout_kl: float = 0.03
    seed: int = 20261221
    # Curriculum weights (sum to 1.0; overwrite handled by Phase 2 exact 16-register memory)
    p_math_l35: float = 0.60
    p_mbpp: float = 0.30
    p_overwrite: float = 0.00
    p_gsm8k: float = 0.10


def _token_logprobs_for_seq(
    model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
    resp_len: int,
) -> torch.Tensor:
    out = model(input_ids=full_ids, use_cache=False)
    start = prompt_len - 1
    end = start + resp_len
    logits = out.logits[0, start:end, :].float()
    targets = full_ids[0, prompt_len : prompt_len + resp_len]
    log_p = F.log_softmax(logits, dim=-1)
    return torch.gather(log_p, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def _sample_curriculum_task(
    rng: random.Random,
    pools: dict[str, list[RLVRTask]],
    cfg: GRPOConfig,
) -> RLVRTask:
    u = rng.random()
    c1 = cfg.p_math_l35
    c2 = c1 + cfg.p_mbpp
    c3 = c2 + cfg.p_overwrite
    if u < c1:
        pool = pools["math_l35"]
    elif u < c2:
        pool = pools["mbpp"]
    elif u < c3 and pools.get("overwrite"):
        pool = pools["overwrite"]
    else:
        pool = pools["gsm8k"]
    return pool[rng.randrange(len(pool))]


def run_grpo_rlvr(
    model: Any,
    tokenizer: Any,
    lora_mods: list[LoRALinear],
    lora_names: list[str],
    pools: dict[str, list[RLVRTask]],
    out_dir: Path,
    cfg: GRPOConfig,
    *,
    run_id: str,
    model_name: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    device = next(model.parameters()).device
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # Precompute frozen base reference logits ONCE (0 extra GPU model)
    with lora_disabled(lora_mods):
        heldout_base_stats, heldout_ref_logits = eval_chat_retention(model, tokenizer, None, HELDOUT_CHAT_PROBES)
        cached_anchors: list[CachedTopKAnchor] = []
        if cfg.beta_anchor > 0.0:
            cached_anchors = precompute_anchor_topk(model, tokenizer, TRAIN_CHAT_ANCHORS, k=cfg.anchor_topk)

    params = trainable_lora_params(lora_mods)
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup_updates = max(1, int(cfg.target_updates * cfg.warmup_ratio))

    def _lr_for_update(upd_idx: int) -> float:
        if upd_idx < warmup_updates:
            return cfg.lr * float(upd_idx + 1) / float(warmup_updates)
        prog = float(upd_idx - warmup_updates) / float(max(1, cfg.target_updates - warmup_updates))
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    t0 = time.perf_counter()
    n_updated = 0
    n_skipped = 0
    anchor_cursor = 0
    best_score = -1e9
    best_kl = 0.0
    stopped_early = False
    stop_reason = ""
    reward_hist: list[float] = []
    acc_hist: list[float] = []
    trunc_hist: list[float] = []
    kl_hist: list[float] = []
    anchor_kl_hist: list[float] = []
    dom_attempts: dict[str, int] = {}
    dom_updates: dict[str, int] = {}
    retention_checks: list[dict[str, Any]] = [{"update": 0, **heldout_base_stats, "delta_w_frob": 0.0}]
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    for attempt in range(cfg.max_attempts):
        if n_updated >= cfg.target_updates:
            break
        task = _sample_curriculum_task(rng, pools, cfg)
        dom_attempts[task.domain] = dom_attempts.get(task.domain, 0) + 1
        prompt_text = format_chat_prompt(tokenizer, task.prompt_user)
        p_ids_list = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        prompt_len = len(p_ids_list)
        base_p = torch.tensor([p_ids_list], dtype=torch.long, device=device)

        # ---- 1. VRAM-safe sub-batched on-policy rollout generation ----
        model.eval()
        raw_resps: list[torch.Tensor] = []
        sub_bs = 4 if prompt_len >= 1536 else cfg.group_size
        with torch.no_grad():
            rem = cfg.group_size
            while rem > 0:
                b = min(sub_bs, rem)
                p_ids = base_p.expand(b, -1)
                p_mask = torch.ones_like(p_ids)
                gen = model.generate(
                    input_ids=p_ids,
                    attention_mask=p_mask,
                    max_new_tokens=task.max_new_tokens,
                    do_sample=True,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
                for gi in range(b):
                    raw_resps.append(gen[gi, prompt_len:].detach())
                del gen
                rem -= b

        resp_tensors: list[torch.Tensor] = []
        rewards: list[float] = []
        accs: list[float] = []
        truncs: list[float] = []
        for raw_resp in raw_resps:
            eos_pos = (raw_resp == eos_id).nonzero(as_tuple=True)[0]
            if eos_pos.numel() > 0:
                trimmed = raw_resp[: int(eos_pos[0].item()) + 1]
                truncated = False
            else:
                trimmed = raw_resp
                truncated = int(raw_resp.shape[0]) >= task.max_new_tokens
            if trimmed.numel() == 0:
                trimmed = torch.tensor([eos_id], dtype=torch.long, device=device)
                truncated = False
            txt = tokenizer.decode(trimmed, skip_special_tokens=True)
            r, ok = score_task_response(task, txt, truncated, n_gen_tokens=int(trimmed.shape[0]))
            resp_tensors.append(trimmed.detach())
            rewards.append(float(r))
            accs.append(float(ok))
            truncs.append(float(truncated))

        r_arr = np.asarray(rewards, dtype=np.float32)
        r_std = float(r_arr.std())
        r_mean = float(r_arr.mean())
        reward_hist.append(r_mean)
        acc_hist.append(float(np.mean(accs)))
        trunc_hist.append(float(np.mean(truncs)))

        step_rec: dict[str, Any] = {
            "attempt": attempt + 1,
            "n_updated": n_updated,
            "domain": task.domain,
            "task_id": task.task_id,
            "prompt_len": prompt_len,
            "reward_mean": round(r_mean, 4),
            "reward_std": round(r_std, 4),
            "acc_mean": round(float(np.mean(accs)), 4),
            "trunc_rate": round(float(np.mean(truncs)), 4),
            "skipped": False,
        }

        if r_std < 1e-4:
            n_skipped += 1
            step_rec["skipped"] = True
            step_rec["non_skip_rate"] = round(n_updated / max(1, attempt + 1), 4)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(step_rec) + "\n")
            if (attempt + 1) % 15 == 0:
                print(
                    f"[{run_id}] att {attempt+1}/{cfg.max_attempts} upd={n_updated}/{cfg.target_updates} "
                    f"skip={n_skipped} ({100*n_updated/max(1,attempt+1):.0f}% active) last={task.domain}:{r_mean:.2f}",
                    flush=True,
                )
            continue

        advs = np.clip((r_arr - r_mean) / (r_std + 1e-6), -3.0, 3.0)

        # ---- 2. Exact frozen reference log-probs (0 extra VRAM via lora_disabled) ----
        full_seqs: list[torch.Tensor] = []
        ref_logps: list[torch.Tensor] = []
        with torch.no_grad(), lora_disabled(lora_mods):
            for gi in range(cfg.group_size):
                seq = torch.cat([base_p, resp_tensors[gi].unsqueeze(0)], dim=1)
                full_seqs.append(seq)
                ref_logps.append(_token_logprobs_for_seq(model, seq, prompt_len, int(resp_tensors[gi].shape[0])).detach())

        # ---- 3. Microbatched GRPO + k3 rollout KL + Anchor Top-K KL update ----
        lr_cur = _lr_for_update(n_updated)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur
        optimizer.zero_grad(set_to_none=True)
        model.train()

        pg_loss_val = 0.0
        kl_loss_val = 0.0
        inv_g = 1.0 / float(cfg.group_size)
        for gi in range(cfg.group_size):
            seq = full_seqs[gi]
            r_len = int(resp_tensors[gi].shape[0])
            logp_new = _token_logprobs_for_seq(model, seq, prompt_len, r_len)
            logp_ref = ref_logps[gi]
            diff = torch.clamp(logp_ref - logp_new, min=-15.0, max=15.0)
            k3_kl = (torch.exp(diff) - diff - 1.0).clamp_min(0.0).mean()
            pg_i = -(float(advs[gi]) * logp_new.mean())
            loss_i = (pg_i + cfg.beta_kl * k3_kl) * inv_g
            loss_i.backward()
            pg_loss_val += float(pg_i.item()) * inv_g
            kl_loss_val += float(k3_kl.item()) * inv_g

        anchor_kl_val = 0.0
        if cfg.beta_anchor > 0.0 and cached_anchors:
            anc_idxs = [(anchor_cursor + j) % len(cached_anchors) for j in range(cfg.n_anchors_per_step)]
            anchor_cursor = (anchor_cursor + cfg.n_anchors_per_step) % len(cached_anchors)
            anc_kl = compute_anchor_topk_kl(
                model, cached_anchors, anc_idxs,
                entropy_normalize=cfg.entropy_normalize_anchor,
                reference_entropy=cfg.reference_entropy,
            )
            (cfg.beta_anchor * anc_kl).backward()
            anchor_kl_val = float(anc_kl.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        n_updated += 1
        dom_updates[task.domain] = dom_updates.get(task.domain, 0) + 1
        kl_hist.append(kl_loss_val)
        anchor_kl_hist.append(anchor_kl_val)
        dw = lora_frobenius_norm(lora_mods)

        step_rec.update(
            {
                "n_updated": n_updated,
                "non_skip_rate": round(n_updated / max(1, attempt + 1), 4),
                "lr": round(lr_cur, 8),
                "pg_loss": round(pg_loss_val, 5),
                "k3_kl": round(kl_loss_val, 6),
                "anchor_kl": round(anchor_kl_val, 6),
                "grad_norm": round(grad_norm, 5),
                "delta_w_frob": round(dw, 5),
            }
        )
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(step_rec) + "\n")

        if n_updated % 5 == 0 or n_updated == 1:
            print(
                f"[{run_id}] upd {n_updated}/{cfg.target_updates} (att {attempt+1}, {100*n_updated/max(1,attempt+1):.0f}% act) "
                f"{task.domain} r={r_mean:.3f} std={r_std:.3f} k3={kl_loss_val:.4f} anc={anchor_kl_val:.4f} dw={dw:.4f}",
                flush=True,
            )

        # ---- 4. Periodic held-out chat retention guard (indexed by n_updated!) ----
        if n_updated % cfg.eval_every_updates == 0 or n_updated == cfg.target_updates:
            model.eval()
            ret, _ = eval_chat_retention(model, tokenizer, heldout_ref_logits, HELDOUT_CHAT_PROBES)
            ret_entry = {"update": n_updated, "attempt": attempt + 1, **ret, "delta_w_frob": round(dw, 5)}
            retention_checks.append(ret_entry)
            print(
                f"  [RETENTION @ upd {n_updated}] NLL={ret['mean_nll']} mean_kl={ret['mean_kl_vs_base']} "
                f"max_kl={ret['max_kl_vs_base']} dw={dw:.4f}",
                flush=True,
            )
            save_lora_checkpoint(
                out_dir / f"lora_upd{n_updated}.pt",
                lora_mods,
                lora_names,
                meta={"run_id": run_id, "update": n_updated, "retention": ret, "delta_w_frob": dw, "config": asdict(cfg)},
            )
            if ret["mean_kl_vs_base"] > cfg.max_heldout_kl:
                stopped_early = True
                stop_reason = f"heldout_mean_kl {ret['mean_kl_vs_base']:.5f} > {cfg.max_heldout_kl}"
                print(f"  [EARLY STOP] {stop_reason}", flush=True)
                break
            recent_r = float(np.mean(reward_hist[-min(30, len(reward_hist)) :]))
            if recent_r >= best_score:
                best_score = recent_r
                best_kl = float(ret["mean_kl_vs_base"])
                save_lora_checkpoint(
                    out_dir / "lora_best.pt",
                    lora_mods,
                    lora_names,
                    meta={"run_id": run_id, "update": n_updated, "retention": ret, "recent_r": recent_r, "config": asdict(cfg)},
                )

    final_dw = lora_frobenius_norm(lora_mods)
    final_ckpt = save_lora_checkpoint(
        out_dir / "lora_final.pt",
        lora_mods,
        lora_names,
        meta={
            "run_id": run_id,
            "model": model_name,
            "n_updated": n_updated,
            "n_skipped": n_skipped,
            "n_attempts": len(reward_hist),
            "delta_w_frob": final_dw,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "config": asdict(cfg),
        },
    )
    summary = {
        "run_id": run_id,
        "model": model_name,
        "config": asdict(cfg),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_attempts": len(reward_hist),
        "n_updated": n_updated,
        "n_skipped": n_skipped,
        "non_skip_rate": round(n_updated / max(1, len(reward_hist)), 4),
        "dom_attempts": dom_attempts,
        "dom_updates": dom_updates,
        "mean_reward_all": round(float(np.mean(reward_hist)), 4) if reward_hist else 0.0,
        "mean_acc_all": round(float(np.mean(acc_hist)), 4) if acc_hist else 0.0,
        "mean_trunc_all": round(float(np.mean(trunc_hist)), 4) if trunc_hist else 0.0,
        "mean_k3_kl": round(float(np.mean(kl_hist)), 6) if kl_hist else 0.0,
        "mean_anchor_kl": round(float(np.mean(anchor_kl_hist)), 6) if anchor_kl_hist else 0.0,
        "final_delta_w_frob": round(final_dw, 5),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "best_kl": round(best_kl, 6),
        "retention_checks": retention_checks,
        "final_checkpoint": str(final_ckpt),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
