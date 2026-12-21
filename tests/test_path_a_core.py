"""Unit & parity test suite for Axyndra Path A core modules (`tests/test_path_a_core.py`)."""
from __future__ import annotations

import os
import unittest

import numpy as np
import torch

from path_a.eval.code_sandbox import evaluate_python_tests, extract_python_code
from path_a.eval.harness import (
    assert_no_confirmation_overlap,
    extract_boxed_or_last_math,
    extract_gsm8k_number,
    load_dev_manifest_ids,
    load_sealed_confirmation_keys,
    math_answers_equivalent,
)
from path_a.eval.nl_state_ledger import (
    build_frozen_nl_state_benchmark,
    classify_nl_prediction,
    exact_nl_state_parser,
)
from path_a.models.device import assert_gpu_name
from path_a.models.qwen4_hybrid import clone_hybrid_state, inspect_hybrid_cache_state
from path_a.runtime.kv_outer_prefill import tiled_prefill_kv_outer


class _MockLinearAttnLayer:
    def __init__(self, shape=(1, 4, 8, 8)):
        self.conv_states = {0: torch.randn(shape)}
        self.recurrent_states = {0: torch.randn(shape)}
        self.is_conv_states_initialized = {0: True}
        self.is_recurrent_states_initialized = {0: True}
        self.cumulative_length_linear = torch.tensor(512, dtype=torch.long)


class _MockCompressedLayer:
    def __init__(self):
        self.keys = torch.randn(1, 2, 16, 8)
        self.values = torch.randn(1, 2, 16, 8)
        self.compressed_states = {"indexer": torch.randn(1, 2, 4, 8)}
        self.compression_tails = {"indexer": torch.randn(1, 2, 2, 8)}


class _MockHybridCache:
    def __init__(self):
        self.layers = [_MockLinearAttnLayer(), _MockLinearAttnLayer(), _MockCompressedLayer()]


class TestPathACore(unittest.TestCase):
    def test_gpu_assertion_guard(self) -> None:
        if torch.cuda.is_available():
            info = assert_gpu_name("4090", 0)
            self.assertIn("4090", info["name"])
            with self.assertRaises(RuntimeError):
                assert_gpu_name("NONEXISTENT_GPU_XYZ", 0)
        else:
            with self.assertRaises(RuntimeError):
                assert_gpu_name("4090", 0)

    def test_sealed_manifest_anti_leakage(self) -> None:
        sealed, mhash = load_sealed_confirmation_keys()
        self.assertTrue(len(mhash) == 64)
        self.assertGreater(len(sealed), 1000)
        dev_by_bm = load_dev_manifest_ids()
        dev_ids = []
        for items in dev_by_bm.values():
            for it in items:
                if "id" in it:
                    dev_ids.append(str(it["id"]))
                if "benchmark" in it and "source_id" in it:
                    dev_ids.append(f"{it['benchmark']}:{it['source_id']}")
        assert_no_confirmation_overlap(dev_ids)

    def test_kv_outer_prefill_matches_dense_sdpa_edge_lengths(self) -> None:
        torch.manual_seed(42)
        for T in (127, 128, 129, 257, 513, 1037):
            B, H_q, H_kv, D = 1, 8, 2, 32
            Q_len = min(T, 160)
            q = torch.randn(B, H_q, Q_len, D, dtype=torch.float32)
            k = torch.randn(B, H_kv, T, D, dtype=torch.float32)
            v = torch.randn(B, H_kv, T, D, dtype=torch.float32)
            scale = D ** -0.5

            out_opt = tiled_prefill_kv_outer(
                q, T, H_kv, lambda ks, ke: (k[:, :, ks:ke, :], v[:, :, ks:ke, :]),
                scale, None, q_tile=64, kv_tile=128,
            )
            # Exact dense reference
            k_rep = k.repeat_interleave(H_q // H_kv, dim=1)
            v_rep = v.repeat_interleave(H_q // H_kv, dim=1)
            scores = torch.matmul(q, k_rep.transpose(-1, -2)) * scale
            q_pos = torch.arange(T - Q_len, T)[:, None]
            k_pos = torch.arange(T)[None, :]
            scores = scores.masked_fill(~(k_pos <= q_pos)[None, None, :, :], -1e20)
            p = torch.softmax(scores, dim=-1)
            out_ref = torch.matmul(p, v_rep)
            max_diff = float((out_opt - out_ref).abs().max().item())
            self.assertLess(max_diff, 1e-5, f"Mismatch at T={T}: {max_diff}")

    def test_gdn_dict_cache_inspect_and_clone_isolation(self) -> None:
        cache = _MockHybridCache()
        audit = inspect_hybrid_cache_state(cache)
        self.assertTrue(audit["has_linear_recurrent_state"])
        self.assertEqual(audit["n_conv_states"], 2)
        self.assertEqual(audit["n_recurrent_states"], 2)
        self.assertEqual(audit["n_kv_layers"], 1)
        self.assertEqual(audit["n_compressed_streams"], 2)
        self.assertGreater(audit["gdn_state_mb"], 0.0)

        cloned, _ = clone_hybrid_state(cache, None)
        orig_rec = cache.layers[0].recurrent_states[0].clone()
        cloned.layers[0].recurrent_states[0].add_(99.0)
        cloned.layers[0].cumulative_length_linear.add_(1)
        cloned.layers[2].compressed_states["indexer"].zero_()
        self.assertTrue(torch.equal(cache.layers[0].recurrent_states[0], orig_rec))
        self.assertEqual(int(cache.layers[0].cumulative_length_linear.item()), 512)
        self.assertGreater(float(cache.layers[2].compressed_states["indexer"].abs().max().item()), 0.0)

    def test_code_sandbox_and_math_verifiers(self) -> None:
        code = extract_python_code("```python\ndef add(a, b):\n    return a + b\n```")
        res_ok = evaluate_python_tests(code, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
        self.assertTrue(res_ok["passed_all"])
        self.assertEqual(res_ok["reward"], 1.0)
        res_bad = evaluate_python_tests(code, ["assert add(2, 3) == 6"])
        self.assertFalse(res_bad["passed_all"])

        self.assertEqual(extract_gsm8k_number("So #### 1,234"), "1234")
        self.assertEqual(extract_boxed_or_last_math(r"Answer is \boxed{3/4}"), "3/4")
        self.assertTrue(math_answers_equivalent("0.75", "3/4"))
        self.assertTrue(math_answers_equivalent("42.0", "42"))
        self.assertFalse(math_answers_equivalent("41", "42"))

    def test_nl_state_ledger_exact_control(self) -> None:
        paras = [("The history of computing includes symbolic logic and sequential memory machines. " * 20)] * 40
        prompts, _ = build_frozen_nl_state_benchmark(paras, context_lengths=[1024], n_prompts_per_cell=2, seed=7)
        self.assertGreater(len(prompts), 0)
        for pr in prompts:
            for q in pr.queries:
                pred = exact_nl_state_parser(pr.context_text, q.question_text)
                self.assertTrue(classify_nl_prediction(pred, q)["exact"])


if __name__ == "__main__":
    unittest.main()
