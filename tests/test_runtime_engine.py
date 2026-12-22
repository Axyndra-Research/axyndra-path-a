"""Unit & Anti-False-Positive Tests for Tier B Unified Consumer Runtime (`path_a/runtime/`)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.harness import HELDOUT_CHAT_PROBES
from path_a.eval.nl_state_ledger import build_frozen_nl_state_benchmark, exact_nl_state_parser
from path_a.runtime.code_tool import (
    run_isolated_python_script,
    solve_math_with_escalation,
    verify_and_repair_code,
)
from path_a.runtime.engine import AxyndraInferEngine
from path_a.runtime.rag_packer import HAS_AXYNDRA_OPT, pack_context_chunks
from path_a.runtime.router import AxyndraRouter, RuntimeConfig
from path_a.runtime.transactional_memory import (
    TransactionalStateMemory,
    detect_and_resolve_state_query,
)


class TestTransactionalStateMemory(unittest.TestCase):
    def test_register_cap_and_overwrite(self) -> None:
        mem = TransactionalStateMemory(max_registers=16)
        for i in range(16):
            mem.set_vault(f"V{i}", f"{1000 + i}")
        self.assertEqual(len(mem), 16)
        self.assertEqual(mem.n_evictions, 0)
        mem.set_vault("V0", "9999")
        self.assertEqual(mem.get_vault("V0"), "9999")
        self.assertEqual(mem.n_overwrites, 1)
        self.assertEqual(mem.n_evictions, 0)
        mem.set_vault("V16", "5555")
        self.assertEqual(len(mem), 16)
        self.assertEqual(mem.n_evictions, 1)

    def test_overwrite_benchmark_56_of_56(self) -> None:
        wt_paras = json.loads((REPO_ROOT / "data" / "wikitext2_test_paragraphs.json").read_text(encoding="utf-8"))
        ow_prompts, _ = build_frozen_nl_state_benchmark(
            wt_paras, context_lengths=[1024, 4096], n_prompts_per_cell=4, seed=20261221
        )
        # Verify BOTH exact 56-query PA-E000C2 subset AND full benchmark (cf pairs + indirect 2-hop)
        ow_sel = [
            p for p in ow_prompts
            if (p.family == "single_write" and p.prompt_id.endswith(("_00", "_01")))
            or p.family.startswith("multi_overwrite")
        ]
        sel_ok = sel_tot = 0
        for pr in ow_sel:
            for q in pr.queries:
                res = detect_and_resolve_state_query(f"{pr.context_text}\n\n{q.question_text}", max_registers=16)
                self.assertIsNotNone(res, f"Missed ledger query {q.query_id}")
                self.assertEqual(res["answer"], q.gold_code, f"Wrong answer on {q.query_id}")
                self.assertEqual(res["answer"], exact_nl_state_parser(pr.context_text, q.question_text))
                sel_ok += 1
                sel_tot += 1
        self.assertEqual(sel_tot, 56)
        self.assertEqual(sel_ok, 56)

        # Full family check (including counterfactual_pairs & indirect_2hop)
        for pr in ow_prompts:
            for q in pr.queries:
                res = detect_and_resolve_state_query(f"{pr.context_text}\n\n{q.question_text}", max_registers=16)
                self.assertIsNotNone(res, f"Missed full-bench query {q.query_id}")
                self.assertEqual(res["answer"], q.gold_code, f"Wrong answer on full-bench {q.query_id}")
                self.assertEqual(res["n_evictions"], 0)

    def test_zero_false_positives_on_non_ledger_prompts(self) -> None:
        # 1. Held-out chat probes + adversarial decoy text
        probes = [u for u, _ in HELDOUT_CHAT_PROBES] + [
            "Explain how a bank Vault ALPHA stores a 4-digit code safely.",
            "Based on the vault logs in the document above, what is the current 4-digit code for Vault ALPHA?",
            "Initial assignment: Vault ALPHA code is 1234. Now write a Python poem about vaults.",
            "My password Vault BRAVO has a 4-digit code. What is 2+2?",
        ]
        for txt in probes:
            self.assertIsNone(detect_and_resolve_state_query(txt), f"False positive on chat probe: {txt[:80]}")

        # 2. Real dev suites (GSM8K[:50], MATH-500 dev 30, MBPP[:25], HumanEval[:35])
        gsm_ds = load_dataset("openai/gsm8k", "main", split="test[:50]")
        math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test[:30]")
        mbpp_ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test[:25]")
        he_ds = load_dataset("openai/openai_humaneval", split="test[:35]")

        for ex in gsm_ds:
            self.assertIsNone(detect_and_resolve_state_query(ex["question"]))
        for ex in math_ds:
            self.assertIsNone(detect_and_resolve_state_query(ex["problem"]))
        for ex in mbpp_ds:
            self.assertIsNone(detect_and_resolve_state_query(ex["prompt"]))
        for ex in he_ds:
            self.assertIsNone(detect_and_resolve_state_query(ex["prompt"]))


class TestRAGPacker(unittest.TestCase):
    def test_pack_context_chunks_axyndra_opt(self) -> None:
        self.assertTrue(HAS_AXYNDRA_OPT, "Expected axyndra-opt v0.4.0 installed in cuda-venv")
        chunks = [
            {"id": "dup1", "text": "The Eiffel Tower is a wrought-iron lattice tower located in Paris, France."},
            {"id": "dup2", "text": "The Eiffel Tower is a wrought-iron lattice tower located in Paris, France."},
            {"id": "hop2", "text": "Gustave Eiffel's engineering company designed and built the tower completed in 1889."},
            {"id": "noise1", "text": "Photosynthesis converts light energy into chemical energy inside plant chloroplasts."},
            {"id": "noise2", "text": "TCP uses a three-way handshake consisting of SYN, SYN-ACK, and ACK packets."},
        ]
        res = pack_context_chunks(
            "Who designed the Eiffel Tower and where is it located?",
            chunks,
            token_budget=40,
            diversity_weight=0.6,
            anisotropy_debiasing=True,
            prefer_bge=True,
        )
        self.assertLessEqual(res.total_tokens, 40)
        self.assertGreater(len(res.selected_indices), 0)
        self.assertTrue(res.anisotropy_debiasing)
        self.assertIn("bge-small", res.embedder_used)

    def test_pack_context_tfidf_fallback(self) -> None:
        chunks = [
            {"id": "a", "text": "Quantum annealing minimizes Ising Hamiltonians over sparse chimera graphs."},
            {"id": "b", "text": "Baking sourdough bread requires flour, water, salt, and active fermentation starter."},
        ]
        res = pack_context_chunks("Ising Hamiltonian annealing", chunks, token_budget=30, prefer_bge=False)
        self.assertEqual(res.embedder_used, "tfidf_fallback")
        self.assertIn("a", res.selected_ids)


class TestCodeToolAndRouter(unittest.TestCase):
    def test_verify_and_repair_code_visible_only(self) -> None:
        bad_initial = "```python\ndef add(a, b):\n    return a - b\n```"
        calls = []

        def mock_gen(prompt: str, max_tok: int):
            calls.append(prompt)
            return "```python\ndef add(a, b):\n    return a + b\n```", 12, 0.01

        res = verify_and_repair_code(
            None,
            None,
            "Write add(a, b)",
            bad_initial,
            ["assert add(2, 3) == 5"],
            max_repairs=1,
            generate_fn=mock_gen,
        )
        self.assertFalse(res["initial_visible_pass"])
        self.assertTrue(res["final_visible_pass"])
        self.assertTrue(res["repaired"])
        self.assertEqual(res["tool_calls"], 2)
        self.assertEqual(len(calls), 1)
        self.assertIn("AssertionError", calls[0])

    def test_math_escalation_isolated_python(self) -> None:
        def mock_gen(prompt: str, max_tok: int):
            return "```python\nimport math\nprint(math.factorial(6))\n```", 15, 0.01

        res = solve_math_with_escalation(None, None, "Compute 6!", generate_fn=mock_gen)
        self.assertTrue(res["ok"])
        self.assertEqual(res["answer"], "720")
        bad = run_isolated_python_script("import time\ntime.sleep(5)", timeout_s=0.3)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "TimeoutExpired")

    def test_router_kv_thresholds(self) -> None:
        router = AxyndraRouter(RuntimeConfig())
        self.assertEqual(router.select_kv_mode(4096, 384)["kv_mode"], "bf16")
        self.assertEqual(router.select_kv_mode(32768, 256)["kv_mode"], "fp8")
        c64 = router.select_kv_mode(65536, 256)
        self.assertEqual(c64["kv_mode"], "cdkv_v3")
        self.assertEqual(c64["recent_window"], 128)
        c_led = router.select_kv_mode(65536, 256, is_ledger_heavy=True)
        self.assertEqual(c_led["kv_mode"], "cdkv_v3")
        self.assertEqual(c_led["recent_window"], 256)
        self.assertEqual(router.select_kv_mode(4096, 2048)["kv_mode"], "cdkv_v3")
        self.assertEqual(router.select_kv_mode(4096, 128, vram_pressure=True)["kv_mode"], "cdkv_v3")

    def test_engine_end_to_end_toggles(self) -> None:
        wt_paras = json.loads((REPO_ROOT / "data" / "wikitext2_test_paragraphs.json").read_text(encoding="utf-8"))
        ow_prompts, _ = build_frozen_nl_state_benchmark(
            wt_paras, context_lengths=[1024], n_prompts_per_cell=2, seed=20261221
        )
        pr = ow_prompts[0]
        q = pr.queries[0]

        def fail_if_called(prompt: str, max_tok: int):
            raise AssertionError("Neural model should NOT be called when tx_memory hits!")

        engine_tx = AxyndraInferEngine(config=RuntimeConfig(use_tx_memory=True), generate_fn=fail_if_called)
        out_tx = engine_tx.generate_answer(f"{pr.context_text}\n\n{q.question_text}", task_type="auto")
        self.assertTrue(out_tx.tx_memory_hit)
        self.assertEqual(out_tx.extracted_answer, q.gold_code)
        self.assertEqual(out_tx.tool_calls, 1)

        # Math truncation triggers Python escalation once
        seq = iter([
            ("thinking forever without finishing...", 384, 0.1),
            ("```python\nprint(17 * 19)\n```", 12, 0.02),
        ])
        engine_m = AxyndraInferEngine(
            config=RuntimeConfig(use_math_escalation=True),
            generate_fn=lambda p, m: next(seq),
        )
        out_m = engine_m.generate_answer("What is 17 * 19?", max_new_tokens=384, task_type="gsm8k")
        self.assertTrue(out_m.escalated)
        self.assertEqual(out_m.extracted_answer, "323")
        self.assertEqual(out_m.tool_calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
