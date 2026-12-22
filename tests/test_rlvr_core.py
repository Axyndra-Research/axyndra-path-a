"""Unit tests for Phase 1 RLVR subsystem (`path_a/rlvr/`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from path_a.eval.harness import DEFAULT_SPLIT_MANIFEST, HELDOUT_CHAT_PROBES
from path_a.rlvr.anchor_kl import TRAIN_CHAT_ANCHORS, compute_anchor_topk_kl, precompute_anchor_topk
from path_a.rlvr.lora import (
    inject_lora,
    load_lora_checkpoint,
    lora_disabled,
    lora_frobenius_norm,
    merge_lora_weights,
    save_lora_checkpoint,
    trainable_lora_params,
    unmerge_lora_weights,
    unwrap_merged_lora,
)
from path_a.rlvr.verifiers import (
    generate_overwrite_train_tasks,
    generate_synthetic_l35_math_tasks,
    load_math_train_l35_tasks,
    load_mbpp_train_tasks,
    verify_code_response,
    verify_math_response,
    verify_overwrite_response,
)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.layer0 = nn.Module()
        self.layer0.q_proj = nn.Linear(d, d, bias=False)
        self.layer0.experts = nn.ModuleList([nn.Linear(d, d, bias=False)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.emb(input_ids)
        h = h + torch.tanh(self.layer0.q_proj(h))
        return SimpleNamespace(logits=self.lm_head(h))


class _ToyTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
        return msgs[0]["content"] + "\n"

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [(ord(c) % 120) + 1 for c in text[:48]]
        return {"input_ids": ids if ids else [1]}


class TestRLVRCore(unittest.TestCase):
    def test_lora_zero_init_disabled_frob_and_io(self) -> None:
        torch.manual_seed(42)
        m = _ToyLM()
        x = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
        base_out = m(x).logits.detach().clone()

        mods, names = inject_lora(m, ("q_proj",), r=4, alpha=8.0, skip_substrings=("experts",))
        self.assertEqual(len(mods), 1)
        self.assertEqual(names, ["layer0.q_proj"])
        self.assertEqual(lora_frobenius_norm(mods), 0.0)
        self.assertEqual((m(x).logits - base_out).abs().max().item(), 0.0)

        # Ensure base frozen & only A/B get grads
        loss = m(x).logits.sum()
        loss.backward()
        for n, p in m.named_parameters():
            if "lora_" in n:
                self.assertTrue(p.requires_grad)
            else:
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)

        with torch.no_grad():
            mods[0].lora_B.normal_(0.0, 0.25)
        dense_dw = mods[0].scaling * (mods[0].lora_B.double() @ mods[0].lora_A.double())
        self.assertAlmostEqual(lora_frobenius_norm(mods), float(torch.linalg.norm(dense_dw).item()), places=6)
        self.assertGreater((m(x).logits - base_out).abs().max().item(), 1e-4)

        with lora_disabled(mods):
            self.assertEqual((m(x).logits - base_out).abs().max().item(), 0.0)

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "lora.pt"
            save_lora_checkpoint(ck, mods, names, {"step": 7})
            with torch.no_grad():
                mods[0].lora_B.zero_()
            self.assertEqual(lora_frobenius_norm(mods), 0.0)
            meta = load_lora_checkpoint(ck, mods, names)
            self.assertEqual(meta["step"], 7)
            self.assertAlmostEqual(lora_frobenius_norm(mods), float(torch.linalg.norm(dense_dw).item()), places=6)

        # Merge / unmerge equivalence on dense nn.Linear
        adapted_out = m(x).logits.detach().clone()
        n_m = merge_lora_weights(m, mods, strict=True)
        self.assertEqual(n_m, 1)
        self.assertFalse(mods[0].enabled)
        merged_out = m(x).logits.detach().clone()
        self.assertLess((merged_out - adapted_out).abs().max().item(), 1e-5)
        n_u = unmerge_lora_weights(mods)
        self.assertEqual(n_u, 1)
        self.assertTrue(mods[0].enabled)
        self.assertLess((m(x).logits - adapted_out).abs().max().item(), 1e-5)

        # Unwrap merged LoRALinear back to bare nn.Linear (0% Python wrapper overhead)
        merge_lora_weights(m, mods, strict=True)
        n_unwrap = unwrap_merged_lora(m)
        self.assertEqual(n_unwrap, 1)
        self.assertIs(type(m.layer0.q_proj), nn.Linear)
        self.assertLess((m(x).logits - adapted_out).abs().max().item(), 1e-5)

    def test_merge_and_unwrap_inplace_parity_and_reload(self) -> None:
        from path_a.rlvr.export_hf import merge_and_unwrap_inplace
        from path_a.rlvr.lora import LoRALinear

        torch.manual_seed(11)
        m = _ToyLM()
        x = torch.tensor([[2, 5, 7, 11]], dtype=torch.long)
        mods, names = inject_lora(m, ("q_proj",), r=4, alpha=8.0, skip_substrings=("experts",))
        with torch.no_grad():
            mods[0].lora_B.normal_(0.0, 0.2)
        adapted_out = m(x).logits.detach().clone()

        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "lora.pt"
            save_lora_checkpoint(ck, mods, names, {"tag": "export_test"})
            # Rebuild fresh base model sharing exact initial weights
            m_export = _ToyLM()
            with lora_disabled(mods):
                # Copy only bare base params
                src_sd = {k.replace(".base.", "."): v for k, v in m.state_dict().items() if "lora_" not in k}
            m_export.load_state_dict(src_sd, strict=True)
            stats = merge_and_unwrap_inplace(m_export, ck, target_suffixes=("q_proj",), skip_substrings=("experts",), strict=True)
            self.assertEqual(stats["n_merged"], 1)
            self.assertEqual(stats["n_unwrapped"], 1)
            self.assertEqual(stats["remaining_wrappers"], 0)
            self.assertFalse(any(isinstance(mod, LoRALinear) for mod in m_export.modules()))
            self.assertLess((m_export(x).logits - adapted_out).abs().max().item(), 1e-4)

            # Save/reload standalone state dict parity
            sd_path = Path(td) / "merged.pt"
            torch.save(m_export.state_dict(), sd_path)
            m_reload = _ToyLM()
            m_reload.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True), strict=True)
            self.assertLess((m_reload(x).logits - adapted_out).abs().max().item(), 1e-4)

    def test_anchor_topk_kl_zero_at_init_positive_and_differentiable(self) -> None:
        torch.manual_seed(7)
        m = _ToyLM(vocab=128, d=32)
        tok = _ToyTok()
        # Verify disjointness from held-out probes
        held_q = {q for q, _ in HELDOUT_CHAT_PROBES}
        anc_q = {q for q, _ in TRAIN_CHAT_ANCHORS}
        self.assertEqual(len(held_q.intersection(anc_q)), 0)

        mods, _ = inject_lora(m, ("q_proj",), r=4, alpha=8.0)
        cached = precompute_anchor_topk(m, tok, TRAIN_CHAT_ANCHORS[:4], k=16)
        kl0 = compute_anchor_topk_kl(m, cached, [0, 1])
        self.assertLess(float(kl0.item()), 1e-5)

        with torch.no_grad():
            mods[0].lora_B.normal_(0.0, 0.3)
        kl1 = compute_anchor_topk_kl(m, cached, [0, 1])
        self.assertGreater(float(kl1.item()), 1e-4)
        # Entropy-normalized scaling matches reference_entropy / max(0.5, mean_h)
        mean_h = (cached[0].base_entropy + cached[1].base_entropy) / 2.0
        kl1_norm = compute_anchor_topk_kl(m, cached, [0, 1], entropy_normalize=True, reference_entropy=3.8)
        expected_scale = 3.8 / max(0.5, mean_h)
        self.assertAlmostEqual(float(kl1_norm.item()), float(kl1.item()) * expected_scale, places=5)
        kl1.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in trainable_lora_params(mods) if p.grad is not None))

    def test_verifiers_and_zero_leakage(self) -> None:
        r_sw, ok_sw = verify_math_response("Step 1... #### 42", "42", style="gsm8k", truncated=False, n_gen_tokens=200, eval_cap=384, sweet_cap=300, max_gen=512)
        self.assertTrue(ok_sw)
        self.assertAlmostEqual(r_sw, 1.20)
        r_cap, ok_cap = verify_math_response("Step 1... #### 42", "42", style="gsm8k", truncated=False, n_gen_tokens=350, eval_cap=384, sweet_cap=300, max_gen=512)
        self.assertTrue(ok_cap)
        self.assertAlmostEqual(r_cap, 1.00)
        r_ov, ok_ov = verify_math_response(r"Therefore \boxed{15}.", "15", style="boxed", truncated=False, n_gen_tokens=704, eval_cap=512, sweet_cap=420, max_gen=896)
        self.assertTrue(ok_ov)
        self.assertAlmostEqual(r_ov, 0.725, places=3)
        r_wc, ok_wc = verify_math_response("Wrong #### 99", "42", style="gsm8k", truncated=False, n_gen_tokens=200, eval_cap=384, sweet_cap=300, max_gen=512)
        self.assertFalse(ok_wc)
        self.assertAlmostEqual(r_wc, 0.0)
        r_tr, ok_tr = verify_math_response("Still thinking...", "42", style="boxed", truncated=True, n_gen_tokens=896, eval_cap=512, sweet_cap=420, max_gen=896)
        self.assertFalse(ok_tr)
        self.assertAlmostEqual(r_tr, -0.20)

        rc_ok, cok = verify_code_response("```python\ndef add(a,b): return a+b\n```", ["assert add(2,3)==5"])
        self.assertTrue(cok)
        self.assertEqual(rc_ok, 1.0)
        rc_p, cpok = verify_code_response(
            "```python\ndef f(x): return 1\n```", ["assert f(0)==1", "assert f(2)==3"]
        )
        self.assertFalse(cpok)
        self.assertAlmostEqual(rc_p, 0.2)

        ro_ok, ook = verify_overwrite_response("9995\n", "9995", ["1234", "5678"])
        self.assertTrue(ook)
        self.assertAlmostEqual(ro_ok, 1.05)
        ro_lead, ook2 = verify_overwrite_response("9995What is the rest?", "9995", ["1234"])
        self.assertTrue(ook2)
        self.assertAlmostEqual(ro_lead, 1.0)
        ro_st, ost = verify_overwrite_response("1234", "9995", ["1234", "5678"])
        self.assertFalse(ost)
        self.assertAlmostEqual(ro_st, -0.25)

        # Synthetic math, Competition MATH L3-L5 zero-leakage & MBPP train anti-leakage
        synth = generate_synthetic_l35_math_tasks(n=15, seed=123)
        self.assertEqual(len(synth), 15)
        math_json = Path(__file__).resolve().parents[1] / "data" / "math_train_l35.json"
        if math_json.exists():
            import re
            from datasets import load_dataset
            m_tasks = load_math_train_l35_tasks(math_json, n_max=1500, seed=1)
            self.assertGreaterEqual(len(m_tasks), 1000)
            m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
            norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())
            m500_set = {norm(x["problem"]) for x in m500}
            for mt in m_tasks:
                prob_body = mt.prompt_user.split("\n\n", 1)[-1]
                self.assertNotIn(norm(prob_body), m500_set)
        if DEFAULT_SPLIT_MANIFEST.exists():
            mbpp_tr = load_mbpp_train_tasks(DEFAULT_SPLIT_MANIFEST)
            self.assertGreaterEqual(len(mbpp_tr), 150)

        wt_tr = Path(__file__).resolve().parents[1] / "data" / "wikitext2_train_paragraphs.json"
        if wt_tr.exists():
            ow_tr = generate_overwrite_train_tasks(wt_tr, n_prompts_per_cell=1, seed=99, context_lengths=(2048,), depths=(4, 6, 8))
            self.assertEqual(len(ow_tr), 6)
            self.assertTrue(all(t.extra["role"] == "modified" and t.extra["depth"] >= 4 for t in ow_tr))

    def test_expanded_pool_zero_leakage(self) -> None:
        import json
        from path_a.rlvr.expanded_pools import (
            DEFAULT_OUT_MANIFEST,
            DEFAULT_OUT_POOL,
            build_decontamination_blocklists,
            normalize_text,
        )
        if not DEFAULT_OUT_POOL.exists() or not DEFAULT_OUT_MANIFEST.exists():
            self.skipTest("expanded_rlvr_pool_v1.json not built yet")
        man = json.loads(DEFAULT_OUT_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(man["overlap_count_after_filter"], 0)
        pool = json.loads(DEFAULT_OUT_POOL.read_text(encoding="utf-8"))
        self.assertEqual(len(pool), man["total_kept"])
        self.assertGreaterEqual(len(pool), 5000)
        blocked_ids, blocked_texts = build_decontamination_blocklists(DEFAULT_SPLIT_MANIFEST)
        for row in pool:
            self.assertNotIn(str(row["task_id"]), blocked_ids)
            self.assertNotIn(normalize_text(row["raw_problem"]), blocked_texts)

    def test_load_expanded_pool_and_scoring(self) -> None:
        from path_a.rlvr.expanded_pools import DEFAULT_OUT_POOL
        from path_a.rlvr.verifiers import RLVRTask, load_expanded_pool_v1, score_task_response
        if not DEFAULT_OUT_POOL.exists():
            self.skipTest("expanded_rlvr_pool_v1.json not built yet")
        pools = load_expanded_pool_v1(DEFAULT_OUT_POOL, seed=7)
        self.assertEqual(set(pools.keys()), {"math_l35", "mbpp", "gsm8k"})
        self.assertGreater(len(pools["math_l35"]), 4500)
        self.assertGreater(len(pools["mbpp"]), 700)
        self.assertGreater(len(pools["gsm8k"]), 3000)

        t_g = RLVRTask("g1", "gsm8k_hard", "q", 512, "42", {"style": "gsm8k", "eval_cap": 384, "sweet_cap": 300})
        self.assertTrue(score_task_response(t_g, "#### 42", False, 120)[1])
        t_m = RLVRTask("m1", "math_l35", "q", 896, "15", {"style": "boxed", "eval_cap": 512, "sweet_cap": 420})
        self.assertTrue(score_task_response(t_m, r"\boxed{15}", False, 200)[1])
        t_s = RLVRTask("s1", "symbolic_logic", "q", 512, "9", {"style": "boxed", "eval_cap": 384, "sweet_cap": 300})
        self.assertTrue(score_task_response(t_s, r"\boxed{9}", False, 100)[1])
        t_c = RLVRTask("c1", "python_code", "q", 384, "", {"test_list": ["assert f(2)==4"], "setup_code": ""})
        self.assertTrue(score_task_response(t_c, "```python\ndef f(x): return x*2\n```", False, 20)[1])


if __name__ == "__main__":
    unittest.main()
