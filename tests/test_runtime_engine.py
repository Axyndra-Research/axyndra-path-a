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

    def test_blind_confirm_helpers_arc_stats_and_no_fp(self) -> None:
        import importlib.util
        import sys
        from pathlib import Path
        bc_path = Path(__file__).resolve().parents[1] / "experiments" / "pa_e005_blind_confirm.py"
        spec = importlib.util.spec_from_file_location("_pa_e005_blind_confirm_local", bc_path)
        assert spec is not None and spec.loader is not None
        bc_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = bc_mod
        spec.loader.exec_module(bc_mod)
        paired_mcnemar_exact = bc_mod.paired_mcnemar_exact
        parse_arc_grid = bc_mod.parse_arc_grid
        score_arc_grid = bc_mod.score_arc_grid
        wilson_ci_95 = bc_mod.wilson_ci_95

        raw = "Pattern repeats rows.\n```text\n123\n456\n```"
        grid = parse_arc_grid(raw, out_shape=(2, 3))
        self.assertEqual(grid, [[1, 2, 3], [4, 5, 6]])
        ex_ok, c_acc = score_arc_grid(grid, [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(ex_ok, 1)
        self.assertAlmostEqual(c_acc, 1.0)
        ex_bad, c_part = score_arc_grid([[1, 2, 0], [4, 5, 6]], [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(ex_bad, 0)
        self.assertAlmostEqual(c_part, 5.0 / 6.0, places=5)

        lo, hi = wilson_ci_95(90, 100)
        self.assertTrue(0.80 < lo < 0.90 < hi < 0.96)
        mc = paired_mcnemar_exact([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(mc["b_base_only"], 0)
        self.assertEqual(mc["c_cand_only"], 8)
        self.assertLess(mc["p_two_sided"], 0.01)

        arc_probe = "Solve the grid transformation puzzle.\nExample 1 Input:\n012\n345\nOutput:\n543\n210\nVault ALPHA"
        self.assertIsNone(detect_and_resolve_state_query(arc_probe))

    def test_arc_program_synthesis_self_tests_and_server(self) -> None:
        import json as _json
        import threading
        import urllib.request
        from path_a.runtime.arc_solver import parse_arc_prompt_examples, solve_arc_with_program_synthesis
        from path_a.runtime.code_tool import synthesize_self_tests
        from path_a.server import create_server

        # 1. ARC prompt parsing + iterative synthesis (fail turn 1 -> pass turn 2!)
        arc_prompt = (
            "Solve the grid transformation puzzle.\n\n"
            "Example 1 Input:\n01\n10\nExample 1 Output:\n10\n01\n\n"
            "Example 2 Input:\n11\n00\nExample 2 Output:\n00\n11\n\n"
            "Test Input:\n00\n01\nTest Output:\n"
        )
        pairs, test_in = parse_arc_prompt_examples(arc_prompt)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(test_in, [[0, 0], [0, 1]])
        replies = iter([
            ("```python\ndef transform(grid):\n    return grid\n```", 10, 0.01),
            ("```python\ndef transform(grid):\n    return [[1 - v for v in r] for r in grid]\n```", 14, 0.01),
        ])
        sres = solve_arc_with_program_synthesis(None, None, arc_prompt, max_attempts=3, generate_fn=lambda p, m: next(replies))
        self.assertTrue(sres["used_synthesis"])
        self.assertTrue(sres["all_train_passed"])
        self.assertEqual(sres["attempts"], 2)
        self.assertEqual(sres["test_output"], [[1, 1], [1, 0]])

        # 2. Self-test synthesizer keeps ONLY valid assert lines
        st_raw = "```python\ndef ignore(): pass\nassert add(1, 2) == 3\nassert add(0, 0) == 0\nassert broken(\n```"
        tests, nt = synthesize_self_tests(None, None, "def add(a, b):", max_tests=4, generate_fn=lambda p, m: (st_raw, 12, 0.01))
        self.assertEqual(tests, ["assert add(1, 2) == 3", "assert add(0, 0) == 0"])
        self.assertEqual(nt, 12)

        # 3. OpenAI-compatible HTTP server round-trip (/health, /v1/models, /v1/chat/completions)
        eng = AxyndraInferEngine(config=RuntimeConfig(use_tx_memory=True), generate_fn=lambda p, m: ("42", 1, 0.005))
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="axyndra-test")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                self.assertEqual(_json.loads(r.read().decode())["status"], "ok")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                self.assertEqual(_json.loads(r.read().decode())["data"][0]["id"], "axyndra-test")
            body = _json.dumps({"model": "axyndra-test", "messages": [{"role": "user", "content": "Hello"}]}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3) as r:
                data = _json.loads(r.read().decode())
                self.assertEqual(data["choices"][0]["message"]["content"], "42")
                self.assertIn("axyndra_telemetry", data)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
