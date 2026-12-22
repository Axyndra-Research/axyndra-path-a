"""PA-E006B: Live `axyndra-serve` OpenAI-Compatible HTTP & Fast-Decode Benchmark (RTX 4090).

Strictly uses synthetic / dev-safe probes (0 access to `confirmation_items`).
  1. Boots `create_server(engine, host="127.0.0.1", port=0)` in a background thread and
     exercises `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` on 4 probes:
       - standard chat
       - multi-overwrite ledger query (asserts `tx_memory_hit=True` and exact 4-digit code)
       - arithmetic/math escalation
       - Python code generation + visible-test repair
  2. Benchmarks merged+unwrapped `Qwen/Qwen3-4B` BF16 decode throughput (`128` new tokens):
       - `eager_merged_unwrapped` (bs=1)
       - `static_cache_bs1` (catches cleanly if unsupported by transformers/model)
       - `batched_bs4` and `batched_bs8` aggregate tok/s on RTX 4090
  3. Optional quick `Qwen/Qwen3-14B` NF4 single-stream + batch=4 speed/VRAM telemetry.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_a.eval.harness import format_chat_prompt
from path_a.models.device import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_a.rlvr.export_hf import merge_and_unwrap_inplace
from path_a.runtime.engine import AxyndraInferEngine
from path_a.runtime.router import RuntimeConfig
from path_a.server import create_server

PROMPTS_128 = [
    "Explain the difference between throughput and latency in LLM inference in three concise bullets.",
    "Write a short summary of why KV-cache compression helps long-context serving on consumer GPUs.",
    "List four common pitfalls when evaluating language models on coding benchmarks and how to prevent them.",
    "Describe how exact quadratic knapsack optimization differs from greedy top-k retrieval packing.",
    "Outline a reproducible experimental protocol for comparing LoRA fine-tuning against a frozen base model.",
    "Give three concrete strategies for reducing GPU VRAM usage during 14B parameter inference.",
    "Summarize the role of temperature and top-p sampling in deterministic vs creative text generation.",
    "Explain why checking exact token-level KL divergence prevents catastrophic forgetting in RLVR.",
]


def _http_get(url: str) -> tuple[int, dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=30.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


@torch.no_grad()
def _bench_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 128,
    batch_size: int = 1,
    n_warmup: int = 2,
    n_runs: int = 5,
    extra_gen_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    kw = dict(extra_gen_kwargs or {})

    def _run_once(plist: list[str]) -> tuple[int, float]:
        chat_p = [format_chat_prompt(tokenizer, p) for p in plist]
        enc = tokenizer(chat_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = int(enc["input_ids"].shape[1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **kw,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_toks = int(out.shape[0] * (out.shape[1] - in_len))
        return gen_toks, dt

    try:
        reset_peak_vram(0)
        for i in range(n_warmup):
            batch = [prompts[(i + j) % len(prompts)] for j in range(batch_size)]
            _run_once(batch)
        tot_toks = 0
        tot_s = 0.0
        for i in range(n_runs):
            batch = [prompts[(i * batch_size + j) % len(prompts)] for j in range(batch_size)]
            gt, dt = _run_once(batch)
            tot_toks += gt
            tot_s += dt
        return {
            "ok": True,
            "batch_size": batch_size,
            "n_runs": n_runs,
            "total_gen_tokens": tot_toks,
            "total_sec": round(tot_s, 4),
            "tok_per_s": round(tot_toks / max(1e-6, tot_s), 2),
            "per_stream_tok_per_s": round((tot_toks / max(1e-6, tot_s)) / batch_size, 2),
            "peak_vram_gib": vram_snapshot(0)["peak_alloc_gib"],
        }
    finally:
        tokenizer.padding_side = orig_side


def main() -> None:
    t_all = time.perf_counter()
    seed_everything(20261222)
    gpu_info = assert_gpu_name("4090", 0)
    print(f"[PA-E006B] GPU verified: {gpu_info}", flush=True)

    # ---- Part 1: Qwen3-4B BF16 merged + unwrapped ----
    base_4b = "Qwen/Qwen3-4B"
    ckpt_4b = REPO_ROOT / "checkpoints" / "pa_e001_v3_anchor" / "lora_final.pt"
    tok4 = AutoTokenizer.from_pretrained(base_4b, trust_remote_code=False)
    if tok4.pad_token_id is None:
        tok4.pad_token_id = tok4.eos_token_id
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": {"": "cuda:0"}, "trust_remote_code": False}
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    m4 = AutoModelForCausalLM.from_pretrained(base_4b, **load_kw)
    m4.eval()
    merge_stats = merge_and_unwrap_inplace(m4, ckpt_4b, strict=True)
    print(f"[PA-E006B] 4B merge+unwrap: {merge_stats['n_merged']} merged, {merge_stats['remaining_wrappers']} wrappers left", flush=True)

    # Live HTTP server checks
    cfg = RuntimeConfig(
        use_tier_a_rlvr=True,
        use_tx_memory=True,
        use_rag_packer=True,
        use_code_repair=True,
        use_math_escalation=True,
        use_self_test_fallback=True,
        use_arc_program_synthesis=False,
        rag_token_budget=512,
    )
    engine = AxyndraInferEngine(m4, tok4, [], cfg)
    srv = create_server(engine, host="127.0.0.1", port=0, model_id="axyndra-4b-v02")
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base_url = f"http://127.0.0.1:{port}"
    http_checks: dict[str, Any] = {}
    try:
        st_h, body_h = _http_get(f"{base_url}/health")
        assert st_h == 200 and body_h["status"] == "ok", body_h
        st_m, body_m = _http_get(f"{base_url}/v1/models")
        assert st_m == 200 and body_m["data"][0]["id"] == "axyndra-4b-v02", body_m
        http_checks["health"] = body_h
        http_checks["models"] = body_m

        probes = [
            {
                "name": "standard_chat",
                "payload": {
                    "model": "axyndra-4b-v02",
                    "messages": [{"role": "user", "content": "State Newton's second law in one clear sentence."}],
                    "max_tokens": 96,
                },
            },
            {
                "name": "tx_memory_overwrite",
                "payload": {
                    "model": "axyndra-4b-v02",
                    "messages": [{
                        "role": "user",
                        "content": (
                            "[VAULT LOG] Initial assignment: Vault ALPHA code is 1122.\n"
                            "Some routine text follows.\n"
                            "[VAULT UPDATE #1] Vault ALPHA code has been updated to 3344.\n"
                            "[VAULT UPDATE #2] Vault ALPHA code has been updated to 7788.\n\n"
                            "Based on all vault logs and updates in the document above, what is the FINAL current 4-digit code for Vault ALPHA?"
                        ),
                    }],
                    "max_tokens": 32,
                },
            },
            {
                "name": "math_escalation",
                "payload": {
                    "model": "axyndra-4b-v02",
                    "messages": [{"role": "user", "content": "Compute 37 * 43 + 19 and give the final integer."}],
                    "max_tokens": 128,
                    "axyndra_task_type": "math",
                },
            },
            {
                "name": "code_visible_test_repair",
                "payload": {
                    "model": "axyndra-4b-v02",
                    "messages": [{"role": "user", "content": "Write a Python function `double_evens(xs)` returning `[x*2 for x in xs if x % 2 == 0]` inside ```python```."}],
                    "max_tokens": 192,
                    "axyndra_task_type": "code",
                    "axyndra_visible_tests": ["assert double_evens([1, 2, 3, 4]) == [4, 8]"],
                },
            },
        ]
        probe_results: dict[str, Any] = {}
        for pr in probes:
            st, data = _http_post_json(f"{base_url}/v1/chat/completions", pr["payload"])
            assert st == 200, (pr["name"], st, data)
            assert data.get("object") == "chat.completion"
            assert "choices" in data and len(data["choices"]) == 1
            tel = data.get("axyndra_telemetry", {})
            content = data["choices"][0]["message"]["content"]
            probe_results[pr["name"]] = {
                "status": st,
                "tx_memory_hit": bool(tel.get("tx_memory_hit", False)),
                "escalated": bool(tel.get("escalated", False)),
                "escalation_reason": tel.get("escalation_reason"),
                "tool_calls": tel.get("tool_calls", 0),
                "wall_s": tel.get("wall_s"),
                "tokens": data.get("usage", {}).get("completion_tokens", 0),
                "extracted_answer": tel.get("extracted_answer", ""),
                "preview": content[:160],
            }
            print(f"  [HTTP {pr['name']}] st={st} tx={tel.get('tx_memory_hit')} esc={tel.get('escalated')} toks={data['usage']['completion_tokens']}", flush=True)
        # Validate exact assertions on tx_memory probe
        assert probe_results["tx_memory_overwrite"]["tx_memory_hit"] is True, probe_results["tx_memory_overwrite"]
        assert "7788" in probe_results["tx_memory_overwrite"]["extracted_answer"], probe_results["tx_memory_overwrite"]
        http_checks["probes"] = probe_results
    finally:
        srv.shutdown()
        srv.server_close()

    # Decode throughput benchmarks for 4B BF16 merged+unwrapped
    bench_4b: dict[str, Any] = {}
    bench_4b["eager_bs1"] = _bench_generate(m4, tok4, PROMPTS_128, max_new_tokens=128, batch_size=1, n_warmup=2, n_runs=5)
    print(f"  [4B eager_bs1] {bench_4b['eager_bs1']['tok_per_s']} tok/s, peak={bench_4b['eager_bs1']['peak_vram_gib']} GiB", flush=True)

    try:
        bench_4b["static_cache_bs1"] = _bench_generate(
            m4, tok4, PROMPTS_128, max_new_tokens=128, batch_size=1, n_warmup=2, n_runs=5,
            extra_gen_kwargs={"cache_implementation": "static"},
        )
        print(f"  [4B static_cache_bs1] {bench_4b['static_cache_bs1']['tok_per_s']} tok/s, peak={bench_4b['static_cache_bs1']['peak_vram_gib']} GiB", flush=True)
    except Exception as e:
        bench_4b["static_cache_bs1"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(f"  [4B static_cache_bs1] skipped: {type(e).__name__}: {e}", flush=True)

    for bs in (4, 8):
        try:
            res = _bench_generate(m4, tok4, PROMPTS_128, max_new_tokens=128, batch_size=bs, n_warmup=1, n_runs=3)
            bench_4b[f"eager_bs{bs}"] = res
            print(f"  [4B eager_bs{bs}] {res['tok_per_s']} tok/s agg ({res['per_stream_tok_per_s']}/stream), peak={res['peak_vram_gib']} GiB", flush=True)
        except Exception as e:
            bench_4b[f"eager_bs{bs}"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    del m4, engine
    torch.cuda.empty_cache()

    # ---- Part 2: Optional Qwen3-14B NF4 telemetry ----
    bench_14b: dict[str, Any] = {}
    try:
        base_14b = "Qwen/Qwen3-14B"
        tok14 = AutoTokenizer.from_pretrained(base_14b, trust_remote_code=False)
        if tok14.pad_token_id is None:
            tok14.pad_token_id = tok14.eos_token_id
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
        )
        m14 = AutoModelForCausalLM.from_pretrained(
            base_14b, quantization_config=qcfg, device_map={"": "cuda:0"}, trust_remote_code=False,
            **({"use_kernels": False} if "use_kernels" in load_kw else {}),
        )
        m14.eval()
        for bs in (1, 4):
            res = _bench_generate(m14, tok14, PROMPTS_128, max_new_tokens=128, batch_size=bs, n_warmup=1, n_runs=3)
            bench_14b[f"nf4_bs{bs}"] = res
            print(f"  [14B nf4_bs{bs}] {res['tok_per_s']} tok/s agg ({res['per_stream_tok_per_s']}/stream), peak={res['peak_vram_gib']} GiB", flush=True)
        del m14
        torch.cuda.empty_cache()
    except Exception as e:
        bench_14b["error"] = f"{type(e).__name__}: {e}"
        print(f"  [14B nf4] skipped: {type(e).__name__}: {e}", flush=True)

    out_obj = {
        "run_id": "PA-E006B-SERVE-BENCH-4090",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_info,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "split_hygiene": "synthetic_dev_probes_only_zero_confirmation_access",
        "merge_stats_4b": merge_stats,
        "http_checks": http_checks,
        "throughput_4b_bf16_merged_unwrapped": bench_4b,
        "throughput_14b_nf4_base": bench_14b,
    }
    out_p = REPO_ROOT / "results" / "PA-E006B-SERVE-BENCH-4090.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[PA-E006B DONE] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
