# Axyndra Path A — SOTA Consumer-Hardware LLM

Unified research & engineering repository for building a **consumer-hardware SOTA LLM + runtime** on open-weight backbones (`Qwen3-4B`, `Qwen3-14B`, `Qwen4-35B-A3B-FP8`) across `24 GB` discrete GPUs (`RTX 4090` / `RTX 3090`) and `128 GB` unified memory (`DGX Spark GB10`).

See [`PATH_A_FINAL_REPORT.md`](PATH_A_FINAL_REPORT.md) for full methodology, Wilson 95% CIs, paired McNemar p-values, speed/VRAM telemetry, and honest negatives. See [`EXPERIMENT_LEDGER.md`](EXPERIMENT_LEDGER.md) for every preregistration and immutable result summary.

## Headline Blind Confirmation (`PA-E005`, `n = 1,972` + `PA-E005B` RAG `n = 300`)

| Model | Arm | GSM8K (`1,269`) | MBPP (`220`) | MATH-500 L3–L5 (`150`) | Overwrite `d=1..6` (`84`) | `tx` FP / `1,888` |
|---|---|---|---|---|---|---|
| `Qwen3-4B` (BF16) | `base_only` | `86.68%` | `67.73%` | `31.33%` | `75.00%` | `0` |
| **`Qwen3-4B` (BF16)** | **`full_stack_anchor` (`β=0.5`)** | **`90.46%` (+3.78 pp)** | **`74.09%` (+6.36 pp)** | **`50.00%` (+18.67 pp)** | **`100.00%` (+25.00 pp)** | **`0`** |
| `Qwen3-14B` (NF4) | `base_only` | `91.41%` | `76.36%` | `33.33%` | `91.67%` | `0` |
| **`Qwen3-14B` (NF4)** | **`full_stack_v2` (`β=0.1`)** | **`93.93%` (+2.52 pp)** | **`78.64%` (+2.28 pp)** | **`40.67%` (+7.34 pp)** | **`100.00%` (+8.33 pp)** | **`0`** |
| `Qwen4-35B-A3B-FP8` | `base_only` | `79.35%` | `81.36%` | `33.33%` | `61.90%` | `0` |
| **`Qwen4-35B-A3B-FP8`** | **`full_stack_base_35b`** | **`95.11%` (+15.76 pp)** | **`85.00%` (+3.64 pp)** | **`42.67%` (+9.34 pp)** | **`100.00%` (+38.10 pp)** | **`0`** |

*`PA-E006-V1` Scaled Entropy-Normalized RLVR (pure weights, zero tools, zero dev regressions):* `Axyndra-4B-v1` (`400` upd): `GSM8K 86%→92%`, `MATH 33.3%→36.7%`, `MBPP 72%→84%`, `WT2 PPL 25.57→25.39`, `mean_kl=0.00107`; `Axyndra-14B-v1` (`200` upd): `GSM8K 88%→92%`, `MATH 36.7%→40.0%`, `WT2 PPL 16.06→16.05`, `mean_kl=0.00062`.

*`PA-E006D` Jetson Orin Nano Super (`aarch64` edge):* `84/84 (100.0%)` overwrite tracking at **`0.86 ms` median**.

*`PA-E005B` Multi-Hop RAG (`512` tok, `BGE-small` + `axyndra-opt v0.4.0`):* `HotpotQA` all-hops `20.0% → 72.0%` (`p=1.08e-18`), `2WikiMultihopQA` all-hops `32.0% → 50.7%` (`+12.7 pp` vs exact MILP, `p=0.00132`).

## Quickstart

### 1. CLI Inference (`axyndra-infer`)
```bash
axyndra-infer --model Qwen/Qwen3-4B --ckpt checkpoints/pa_e001_v3_anchor/lora_final.pt --merge-lora --prompt "Solve 37 * 43 + 19"
```

### 2. OpenAI-Compatible Server (`axyndra-serve`)
```bash
# Local BF16 merged+unwrapped (1.0182x base decode speed, 0% wrapper overhead)
axyndra-serve --backend local --model Qwen/Qwen3-4B --ckpt checkpoints/pa_e001_v3_anchor/lora_final.pt --merge-lora --port 8080

# Proxy to any fast backend (vLLM / SGLang / llama.cpp / Ollama)
axyndra-serve --backend openai --backend-url http://127.0.0.1:8000/v1 --backend-model Qwen/Qwen3-4B --port 8080
```

### 3. Export Standalone Merged Safetensors
```bash
python -m path_a.rlvr.export_hf --base-model Qwen/Qwen3-4B --ckpt checkpoints/pa_e001_v3_anchor/lora_final.pt --out-dir exports/axyndra-4b-v01
```

### 4. Build Expanded Zero-Leakage RLVR Pool (`9,146` Tasks)
```bash
python -m path_a.rlvr.expanded_pools
```

## Architecture & Strict Tier Separation
- **Tier A — Intrinsic Intelligence (Merged & Unwrapped Weights, `1.018×` base tok/s):** Offline GRPO / RLVR + Top-64 KL trust-region LoRA permanently merged and unwrapped into bare `nn.Linear` weights.
- **Tier B — Unified Consumer Runtime:** Exact 16-register transactional state memory (`0%` FP), `axyndra-opt v0.4.0` anisotropy-debiased QKP RAG packing (`< 9 ms/query`), bounded visible-test/self-test code repair, isolated `python -I` math escalation, and `ARC-AGI-1` program synthesis.

## Directory Layout
- `path_a/models/` — strict GPU assertions, SHA-256 weight fingerprinting, Qwen4 hybrid adapter & GDN state cloning
- `path_a/runtime/` — `CD-KV v3`, `axyndra-opt v0.4.0` RAG packer, transactional memory, code/math tools, `arc_solver`, `engine`, `router`
- `path_a/rlvr/` — GRPO + Top-K KL (with opt-in `entropy_normalize_anchor`), LoRA merge/unwrap, `export_hf`, `expanded_pools`, verifiers
- `path_a/eval/` — unified dev harness (`GSM8K`, `MATH-500`, `MBPP`, `HumanEval`, multi-hop RAG, `ORION-E003` overwrite ledger, chat-KL retention)
- `path_a/cli.py`, `path_a/server.py` — `axyndra-infer` & `axyndra-serve`
- `experiments/` — preregistered runnable scripts (`PA-E000A..PA-E006C`)
- `results/` — immutable JSON logs (never overwritten)
- `tests/` — unit & parity test suite

## Published Releases & Exports
- **Paper #7 (`axyndra-path-a v1.0.0`):** Zenodo DOI [`10.5281/zenodo.25538007`](https://zenodo.org/record/25538007) + GitHub `Axyndra-Research/axyndra-papers` `v2026.12`
- **Standalone Merged+Unwrapped BF16 Exports (`PA-E006E`, `0` remaining wrappers, Spark-verified reload smoke tests):**
  - `Axyndra-4B-v1` (`252/252` layers, `8.04 GB`, `model.safetensors` SHA-256 `fb57ed7e1d89...`, [`results/PA-E006E-EXPORT-4B-V1.json`](results/PA-E006E-EXPORT-4B-V1.json))
  - `Axyndra-14B-v1` (`280/280` layers, `29.54 GB`, `model.safetensors` SHA-256 `d96c61879f42...`, [`results/PA-E006E-EXPORT-14B-V1.json`](results/PA-E006E-EXPORT-14B-V1.json))
- Paper #5: Zenodo DOI [`10.5281/zenodo.25499050`](https://zenodo.org/record/25499050)
- Paper #6: Zenodo DOI [`10.5281/zenodo.25502870`](https://zenodo.org/record/25502870)
- `axyndra-opt v0.4.0`: PyPI `0.4.0` / GitHub `v0.4.0`

## Prior Art & Acknowledgments

This work builds directly on and credits the following foundational research:

- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).
- **Weight-Space Merging & Task Arithmetic:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
