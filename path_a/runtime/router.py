"""Auto-Dispatch Router for Tier B Unified Consumer Runtime (`path_a/runtime/router.py`).

Encodes the empirically measured `PA-E000A` and `PA-E000B2` crossover thresholds:
  - `< 16K` tokens (and no VRAM pressure)                        -> `bf16`
  - `16K–64K` tokens & `max_new_tokens <= 512` (no VRAM pressure) -> `fp8`
  - `>= 64K` tokens OR `max_new_tokens >= 1024` OR VRAM pressure  -> `cdkv_v3`
      (`recent_window=256` if `is_ledger_heavy` else `128`)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RuntimeConfig:
    use_tier_a_rlvr: bool = True
    use_tx_memory: bool = True
    use_rag_packer: bool = True
    use_code_repair: bool = True
    use_math_escalation: bool = True
    use_self_test_fallback: bool = False
    use_arc_program_synthesis: bool = False
    kv_mode: str = "auto"  # "auto" | "bf16" | "fp8" | "cdkv_v3"
    rag_token_budget: int = 2048
    rag_diversity_weight: float = 0.5
    rag_anisotropy_debiasing: bool = True
    max_tx_registers: int = 16
    max_code_repairs: int = 1
    code_timeout_s: float = 3.0
    math_esc_max_tokens: int = 384
    math_esc_timeout_s: float = 3.0


class AxyndraRouter:
    """Empirical KV-precision and bounded-tool escalation router."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        self.config = config or RuntimeConfig()

    def select_kv_mode(
        self,
        prompt_tokens: int,
        max_new_tokens: int,
        *,
        is_ledger_heavy: bool = False,
        vram_pressure: bool = False,
    ) -> dict[str, Any]:
        """Select optimal KV cache precision + sliding recent window from `PA-E000A`/`B2` curves."""
        forced = self.config.kv_mode
        if forced != "auto":
            return {
                "kv_mode": forced,
                "recent_window": (256 if is_ledger_heavy else 128) if forced == "cdkv_v3" else None,
                "reason": "explicit_override",
            }

        if prompt_tokens >= 65536 or max_new_tokens >= 1024 or vram_pressure:
            win = 256 if is_ledger_heavy else 128
            reasons = []
            if prompt_tokens >= 65536:
                reasons.append("prompt>=64K")
            if max_new_tokens >= 1024:
                reasons.append("out>=1024")
            if vram_pressure:
                reasons.append("vram_pressure")
            if is_ledger_heavy:
                reasons.append("ledger_w256")
            return {"kv_mode": "cdkv_v3", "recent_window": win, "reason": ",".join(reasons)}

        if 16384 <= prompt_tokens < 65536 and max_new_tokens <= 512:
            return {"kv_mode": "fp8", "recent_window": None, "reason": "16K<=prompt<64K,out<=512"}

        if prompt_tokens < 16384:
            return {"kv_mode": "bf16", "recent_window": None, "reason": "prompt<16K"}

        # 16K..64K with 512 < out < 1024 -> fp8 stays within 0.001 KL & beats bf16 latency
        return {"kv_mode": "fp8", "recent_window": None, "reason": "16K<=prompt<64K,mid_out"}

    def should_escalate_math(
        self,
        *,
        truncated: bool,
        extracted_answer: str,
    ) -> tuple[bool, str]:
        if not self.config.use_math_escalation:
            return False, "disabled"
        if truncated:
            return True, "truncated"
        if not str(extracted_answer).strip():
            return True, "empty_answer"
        return False, "confident_parsed"

    def should_escalate_code(self, visible_tests: list[str] | None) -> bool:
        return bool(self.config.use_code_repair and visible_tests)
