"""Minimal, zero-dependency LoRA adapter supporting BF16, bitsandbytes NF4, and FP8 models.

Key design guarantees for Phase 1 RLVR:
  - FP32 master adapter weights (`lora_A`, `lora_B`) cast to input dtype in forward.
  - Exact zero-init `lora_B = 0` so step-0 perturbation is identically `0.0`.
  - `lora_disabled(lora_mods)` context manager recovers exact frozen reference policy pi_ref
    with **0.0 GiB extra VRAM**.
  - Exact O(r^2 d) Frobenius norm `lora_frobenius_norm(lora_mods)` via trace((B^T B)(A A^T)).
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Module, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_features = int(getattr(base_layer, "in_features"))
        out_features = int(getattr(base_layer, "out_features"))
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.r))
        self.enabled = True

        # Infer device safely for BF16, NF4 (Linear4bit), and FP8 base weights
        w = getattr(base_layer, "weight", None)
        dev = w.device if torch.is_tensor(w) else torch.device("cpu")

        self.lora_A = nn.Parameter(torch.empty((self.r, in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        x_f = x.to(dtype=torch.float32)
        delta = (x_f @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + (delta * self.scaling).to(dtype=base_out.dtype)


def _is_wrappable_linear(mod: nn.Module) -> bool:
    if isinstance(mod, LoRALinear):
        return False
    if isinstance(mod, nn.Linear):
        return True
    # Compatible with bitsandbytes Linear4bit / Linear8bitLt without importing bitsandbytes
    cls_name = type(mod).__name__
    if cls_name in ("Linear4bit", "Linear8bitLt", "FP8Linear") and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        return True
    return False


def inject_lora(
    model: nn.Module,
    target_suffixes: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    *,
    r: int = 16,
    alpha: float = 32.0,
    skip_substrings: Iterable[str] = ("experts",),
) -> tuple[list[LoRALinear], list[str]]:
    """Freeze all base parameters and wrap matching linear layers with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad_(False)

    suffixes = tuple(target_suffixes)
    skips = tuple(skip_substrings)
    wrapped: list[LoRALinear] = []
    names: list[str] = []

    def _rec(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if any(s in full_name for s in skips):
                continue
            if _is_wrappable_linear(child) and any(name == s or name.endswith("." + s) for s in suffixes):
                mod = LoRALinear(child, r=r, alpha=alpha)
                setattr(parent, name, mod)
                wrapped.append(mod)
                names.append(full_name)
            elif not isinstance(child, LoRALinear):
                _rec(child, full_name)

    _rec(model)
    return wrapped, names


@contextmanager
def lora_disabled(lora_mods: Iterable[LoRALinear]) -> Iterator[None]:
    """Temporarily disable LoRA deltas to evaluate exact frozen base policy pi_ref with 0 extra VRAM."""
    mods = list(lora_mods)
    prev = [m.enabled for m in mods]
    try:
        for m in mods:
            m.enabled = False
        yield
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


def trainable_lora_params(lora_mods: Iterable[LoRALinear]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in lora_mods:
        params.append(m.lora_A)
        params.append(m.lora_B)
    return params


@torch.no_grad()
def lora_frobenius_norm(lora_mods: Iterable[LoRALinear]) -> float:
    """Exact sqrt(sum ||(alpha/r) B A||_F^2) in O(r^2 d) via trace((B^T B)(A A^T))."""
    sq = 0.0
    for m in lora_mods:
        A = m.lora_A.detach().to(dtype=torch.float64)
        B = m.lora_B.detach().to(dtype=torch.float64)
        btb = B.t() @ B
        aat = A @ A.t()
        sq += (m.scaling ** 2) * float((btb * aat).sum().item())
    return math.sqrt(max(0.0, sq))


def save_lora_checkpoint(
    path: str | Path,
    lora_mods: list[LoRALinear],
    names: list[str],
    meta: dict[str, Any] | None = None,
) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, dict[str, Any]] = {}
    for name, m in zip(names, lora_mods):
        state[name] = {
            "lora_A": m.lora_A.detach().cpu().contiguous(),
            "lora_B": m.lora_B.detach().cpu().contiguous(),
            "r": m.r,
            "alpha": m.alpha,
        }
    torch.save({"adapters": state, "names": list(names), "meta": dict(meta or {})}, out_p)
    return out_p


def load_lora_checkpoint(
    path: str | Path,
    lora_mods: list[LoRALinear],
    names: list[str],
) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    adapters = ckpt["adapters"]
    for name, m in zip(names, lora_mods):
        if name not in adapters:
            raise KeyError(f"Missing adapter {name!r} in checkpoint {path}")
        entry = adapters[name]
        with torch.no_grad():
            m.lora_A.copy_(entry["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.copy_(entry["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    return dict(ckpt.get("meta", {}))


@torch.no_grad()
def merge_lora_weights(
    model: nn.Module,
    lora_mods: Iterable[LoRALinear],
    *,
    strict: bool = False,
) -> int:
    """Merge dense floating-point `LoRALinear` deltas directly into `base.weight` for 0% runtime overhead.

    Skips quantized (`Linear4bit`, `Linear8bitLt`, `FP8Linear`) layers cleanly unless `strict=True`.
    After merging, each merged wrapper sets `enabled = False` so repeated forward passes incur zero
    extra matmul overhead while keeping `lora_A`/`lora_B` intact if unmerge/inspection is desired.
    """
    merged = 0
    for m in lora_mods:
        base = m.base
        if type(base) is not nn.Linear or not hasattr(base, "weight"):
            if strict:
                raise TypeError(f"Cannot merge LoRA into non-dense layer {type(base).__name__}")
            continue
        if base.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            if strict:
                raise TypeError(f"Cannot merge LoRA into dtype {base.weight.dtype}")
            continue
        delta = (m.lora_B.detach().float() @ m.lora_A.detach().float()) * float(m.scaling)
        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        m.enabled = False
        merged += 1
    _ = model
    return merged


@torch.no_grad()
def unmerge_lora_weights(lora_mods: Iterable[LoRALinear]) -> int:
    """Exact inverse of `merge_lora_weights` for dense floating-point `LoRALinear` layers."""
    unmerged = 0
    for m in lora_mods:
        base = m.base
        if type(base) is not nn.Linear or not hasattr(base, "weight"):
            continue
        if m.enabled:
            continue
        if base.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            continue
        delta = (m.lora_B.detach().float() @ m.lora_A.detach().float()) * float(m.scaling)
        base.weight.data.sub_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        m.enabled = True
        unmerged += 1
    return unmerged


def unwrap_merged_lora(model: nn.Module) -> int:
    """Replace disabled/merged `LoRALinear` wrappers with bare `mod.base` modules to eliminate Python dispatch overhead."""
    replaced = 0

    def _rec(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear) and not child.enabled:
                setattr(parent, name, child.base)
                replaced += 1
            else:
                _rec(child)

    _rec(model)
    return replaced
