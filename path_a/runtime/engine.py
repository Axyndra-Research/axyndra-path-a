"""Unified Consumer Runtime Engine (`path_a/runtime/engine.py` — `axyndra-infer`).

Integrates:
  - Tier A RLVR LoRA adapter (toggleable via `RuntimeConfig.use_tier_a_rlvr` using `lora_disabled`)
  - Exact 16-register Transactional State Memory (`transactional_memory.py`)
  - `axyndra-opt v0.4.0` anisotropy-debiased QKP RAG packer (`rag_packer.py`)
  - Bounded visible-test code repair + truncated/empty math Python/SymPy escalation (`code_tool.py`)
  - Empirical `PA-E000A`/`B2` KV auto-dispatch (`router.py`)

Logs full per-query telemetry (`wall_s`, `tokens`, `escalated`, `tool_calls`, `kv_mode_used`,
`peak_vram_gib`) for apples-to-apples Leave-One-Out ablations (`PA-E004`).
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

from path_a.eval.harness import (
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    format_chat_prompt,
    greedy_generate,
)
from path_a.rlvr.lora import LoRALinear, lora_disabled
from path_a.runtime.arc_solver import solve_arc_with_program_synthesis
from path_a.runtime.code_tool import (
    solve_math_with_escalation,
    synthesize_self_tests,
    verify_and_repair_code,
)
from path_a.runtime.rag_packer import PackedRAGContext, pack_context_chunks
from path_a.runtime.router import AxyndraRouter, RuntimeConfig
from path_a.runtime.transactional_memory import detect_and_resolve_state_query


GenerateFn = Callable[[str, int], tuple[str, int, float]]


@dataclass
class InferResponse:
    text: str
    extracted_answer: str
    wall_s: float
    tokens: int
    escalated: bool
    escalation_reason: str
    tool_calls: int
    kv_mode_used: str
    kv_recent_window: int | None
    peak_vram_gib: float
    tx_memory_hit: bool = False
    rag_stats: dict[str, Any] = field(default_factory=dict)
    code_repair_stats: dict[str, Any] = field(default_factory=dict)
    math_esc_stats: dict[str, Any] = field(default_factory=dict)


class AxyndraInferEngine:
    """Unified Tier A + Tier B consumer-hardware inference engine."""

    def __init__(
        self,
        model: Any | None = None,
        tokenizer: Any | None = None,
        lora_mods: list[LoRALinear] | None = None,
        config: RuntimeConfig | None = None,
        *,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.lora_mods = list(lora_mods) if lora_mods else []
        self.config = config or RuntimeConfig()
        self.router = AxyndraRouter(self.config)
        self._external_gen_fn = generate_fn

    def _adapter_ctx(self):
        if self.lora_mods and not self.config.use_tier_a_rlvr:
            return lora_disabled(self.lora_mods)
        return contextlib.nullcontext()

    def _count_tokens(self, text: str) -> int:
        if self.tokenizer is not None:
            try:
                return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            except Exception:
                pass
        return max(1, int(round(len(text.split()) * 1.33)))

    def _generate_raw(self, prompt_text: str, max_new_tokens: int) -> tuple[str, int, float]:
        if self._external_gen_fn is not None:
            return self._external_gen_fn(prompt_text, max_new_tokens)
        return greedy_generate(self.model, self.tokenizer, prompt_text, max_new_tokens=max_new_tokens)

    def _extract_math(self, text: str, math_format: str) -> str:
        if math_format == "gsm8k":
            return extract_gsm8k_number(text)
        return extract_boxed_or_last_math(text)

    def _peak_vram_gib(self) -> float:
        if self.model is not None and torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        return 0.0

    def generate_answer(
        self,
        user_prompt: str,
        *,
        max_new_tokens: int = 384,
        task_type: str = "auto",  # "auto" | "chat" | "ledger" | "gsm8k" | "math" | "code" | "rag"
        visible_tests: list[str] | None = None,
        setup_code: str = "",
        rag_chunks: Sequence[Any] | None = None,
        rag_query: str | None = None,
        rag_prefer_bge: bool = True,
        prompt_tokens_override: int | None = None,
        is_ledger_heavy: bool = False,
        vram_pressure: bool = False,
    ) -> InferResponse:
        t0 = time.perf_counter()
        escalated = False
        esc_reason = ""
        tool_calls = 0
        total_tokens = 0
        rag_stats: dict[str, Any] = {}
        code_stats: dict[str, Any] = {}
        math_stats: dict[str, Any] = {}

        # 1. Optional RAG context packing via `axyndra-opt v0.4.0`
        effective_user = user_prompt
        if rag_chunks is not None:
            q_str = rag_query if rag_query is not None else user_prompt
            if self.config.use_rag_packer:
                packed: PackedRAGContext = pack_context_chunks(
                    q_str,
                    rag_chunks,
                    token_budget=self.config.rag_token_budget,
                    diversity_weight=self.config.rag_diversity_weight,
                    anisotropy_debiasing=self.config.rag_anisotropy_debiasing,
                    prefer_bge=rag_prefer_bge,
                    token_counter=self._count_tokens,
                )
                effective_user = f"Context:\n{packed.packed_text}\n\nQuestion:\n{user_prompt}"
                rag_stats = {
                    "selected_count": len(packed.selected_indices),
                    "total_tokens": packed.total_tokens,
                    "token_budget": packed.token_budget,
                    "token_utilization": round(packed.token_utilization, 4),
                    "net_utility": round(packed.net_utility, 5),
                    "embedder_used": packed.embedder_used,
                    "engine": packed.engine,
                    "wall_s": packed.wall_s,
                }
                tool_calls += 1
            else:
                raw_parts: list[str] = []
                used_tok = 0
                for c in rag_chunks:
                    txt = c if isinstance(c, str) else str(c.get("text", c) if isinstance(c, dict) else c)
                    nt = self._count_tokens(txt)
                    if used_tok + nt <= self.config.rag_token_budget:
                        raw_parts.append(txt)
                        used_tok += nt
                effective_user = f"Context:\n" + "\n\n".join(raw_parts) + f"\n\nQuestion:\n{user_prompt}"
                rag_stats = {
                    "selected_count": len(raw_parts),
                    "total_tokens": used_tok,
                    "token_budget": self.config.rag_token_budget,
                    "engine": "raw_truncate",
                }

        # 2. Exact 16-register transactional state memory (zero-false-positive dual gate)
        p_toks = prompt_tokens_override if prompt_tokens_override is not None else self._count_tokens(effective_user)
        kv_sel = self.router.select_kv_mode(
            p_toks,
            max_new_tokens,
            is_ledger_heavy=is_ledger_heavy or (task_type == "ledger"),
            vram_pressure=vram_pressure,
        )
        if self.config.use_tx_memory and task_type in ("auto", "ledger"):
            tx = detect_and_resolve_state_query(effective_user, max_registers=self.config.max_tx_registers)
            if tx is not None:
                return InferResponse(
                    text=tx["answer"],
                    extracted_answer=tx["answer"],
                    wall_s=round(time.perf_counter() - t0, 5),
                    tokens=0,
                    escalated=True,
                    escalation_reason="tx_memory_exact",
                    tool_calls=1,
                    kv_mode_used=kv_sel["kv_mode"],
                    kv_recent_window=kv_sel["recent_window"],
                    peak_vram_gib=self._peak_vram_gib(),
                    tx_memory_hit=True,
                )

        # 3. Neural forward pass (respecting `use_tier_a_rlvr` toggle via `lora_disabled`)
        with self._adapter_ctx():
            # Optional executable ARC-AGI-1 program synthesis verified ONLY on public train pairs
            if task_type == "arc" and self.config.use_arc_program_synthesis:
                arc_res = solve_arc_with_program_synthesis(
                    self.model, self.tokenizer, effective_user,
                    max_attempts=3, max_new_tokens=max(384, max_new_tokens), timeout_s=2.5,
                    generate_fn=self._generate_raw,
                )
                tool_calls += int(arc_res["tool_calls"])
                total_tokens += int(arc_res["extra_tokens"])
                if arc_res["used_synthesis"]:
                    return InferResponse(
                        text=arc_res["test_output_text"],
                        extracted_answer=arc_res["test_output_text"],
                        wall_s=round(time.perf_counter() - t0, 5),
                        tokens=total_tokens,
                        escalated=True,
                        escalation_reason=f"arc_prog_synth:{arc_res['best_n_passed']}/{arc_res['n_train']}",
                        tool_calls=tool_calls,
                        kv_mode_used=kv_sel["kv_mode"],
                        kv_recent_window=kv_sel["recent_window"],
                        peak_vram_gib=self._peak_vram_gib(),
                        tx_memory_hit=False,
                        code_repair_stats=arc_res,
                    )

            full_prompt = format_chat_prompt(self.tokenizer, effective_user) if self.tokenizer is not None else effective_user
            text, n_gen, _ = self._generate_raw(full_prompt, max_new_tokens)
            total_tokens += int(n_gen)
            truncated = int(n_gen) >= int(max_new_tokens)

            # 4. Bounded visible-test (or optional self-test fallback) code verification + max 1 repair turn
            eff_tests = list(visible_tests or [])
            if task_type == "code" and not eff_tests and self.config.use_code_repair and self.config.use_self_test_fallback:
                eff_tests, st_toks = synthesize_self_tests(
                    self.model, self.tokenizer, effective_user, max_tests=4, generate_fn=self._generate_raw
                )
                total_tokens += int(st_toks)
            if task_type == "code" and self.router.should_escalate_code(eff_tests):
                rep = verify_and_repair_code(
                    self.model,
                    self.tokenizer,
                    effective_user,
                    text,
                    eff_tests,
                    setup_code=setup_code,
                    max_new_tokens=max_new_tokens,
                    max_repairs=self.config.max_code_repairs,
                    timeout_s=self.config.code_timeout_s,
                    generate_fn=self._generate_raw,
                )
                code_stats = rep
                tool_calls += int(rep["tool_calls"])
                total_tokens += int(rep["extra_tokens"])
                if rep["repaired"]:
                    text = rep["final_response"]
                    escalated = True
                    esc_reason = "code_visible_test_repair"

            # 5. Bounded math Python/SymPy escalation ONLY on truncation or empty answer
            extracted = ""
            if task_type in ("gsm8k", "math"):
                extracted = self._extract_math(text, task_type)
                do_esc, why = self.router.should_escalate_math(truncated=truncated, extracted_answer=extracted)
                if do_esc:
                    m_res = solve_math_with_escalation(
                        self.model,
                        self.tokenizer,
                        effective_user,
                        format_hint=("number" if task_type == "gsm8k" else "math"),
                        max_new_tokens=self.config.math_esc_max_tokens,
                        timeout_s=self.config.math_esc_timeout_s,
                        generate_fn=self._generate_raw,
                    )
                    math_stats = m_res
                    tool_calls += int(m_res["tool_calls"])
                    total_tokens += int(m_res["extra_tokens"])
                    escalated = True
                    esc_reason = f"math_python_esc:{why}"
                    if m_res["ok"]:
                        extracted = m_res["answer"]
                        text = f"{text}\n\n[VERIFIED_PY]: {extracted}"

        return InferResponse(
            text=text,
            extracted_answer=extracted if extracted else text.strip(),
            wall_s=round(time.perf_counter() - t0, 5),
            tokens=total_tokens,
            escalated=escalated,
            escalation_reason=esc_reason,
            tool_calls=tool_calls,
            kv_mode_used=kv_sel["kv_mode"],
            kv_recent_window=kv_sel["recent_window"],
            peak_vram_gib=self._peak_vram_gib(),
            tx_memory_hit=False,
            rag_stats=rag_stats,
            code_repair_stats=code_stats,
            math_esc_stats=math_stats,
        )
