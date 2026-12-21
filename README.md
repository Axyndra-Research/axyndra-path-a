# Axyndra Path A — SOTA Consumer-Hardware LLM

Unified research & engineering repository for building a **consumer-hardware SOTA LLM + runtime** on open-weight backbones (`Qwen3-4B`, `Qwen3-14B`, `Qwen4-35B-A3B-FP8`) across `24 GB` discrete GPUs (`RTX 4090` / `RTX 3090`) and `128 GB` unified memory (`DGX Spark GB10`).

## Architecture & Strict Tier Separation
- **Tier A — Intrinsic Intelligence (Merged Weights, `1.00×` tok/s):** Offline GRPO / RLVR + Top-K KL trust-region LoRA permanently merged and unwrapped into base weights.
- **Tier B — Unified Consumer Runtime:** Cohesive local inference engine combining verified `CD-KV v3` (with exact GDN linear-attention state cloning), `axyndra-opt v0.4.0` anisotropy-debiased exact RAG packing, deterministic exact transactional working memory + Python/SymPy verifier sandbox, and zero-leakage self-gating compute routing.

## Directory Layout
- `path_a/models/` — strict GPU assertions, SHA-256 weight fingerprinting, Qwen4 hybrid adapter & GDN state cloning
- `path_a/runtime/` — `CD-KV v3` + matched KV-outer tiled prefill (`bf16`/`fp8`/`c3`), unified `axyndra-infer` engine
- `path_a/eval/` — unified dev harness (`GSM8K`, `MATH-500`, `MBPP`, `HumanEval`, multi-hop RAG, `ORION-E003` dynamic overwrite ledger, chat-KL retention)
- `path_a/rlvr/` — GRPO + Top-K KL trust-region LoRA & programmatic verifiers (Phase 1)
- `experiments/` — preregistered runnable scripts (`PA-E000A..`)
- `results/` — immutable JSON logs (never overwritten)
- `tests/` — unit & parity test suite
