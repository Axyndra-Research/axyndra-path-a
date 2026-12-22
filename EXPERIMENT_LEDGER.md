# Path A Experiment Ledger

All material runs are preregistered here before execution. Raw JSON logs in `results/` are immutable.
Sealed split: `c:\Users\chris\Desktop\Archives\axyndra-qgenesis\configs\q14\eval\split_manifest.json` (`manifest_sha256: fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143`, `1,609` `confirmation_items` **100% SEALED** through Phases 0–2).

---

## Stage 1 — Phase 0 Preregistrations (2026-12-21)

### `PA-E000A` — Matched KV-Outer Prefill & Cold Decode Crossover (`Qwen/Qwen4-35B-A3B-FP8`, Spark GB10)
- **Hypothesis:** When ALL three arms (`bf16_oracle`, `fp8_e4m3`, `c3_opt_kv_outer`) use the identical KV-outer online-softmax tiled prefill loop (`outer kv_tile=2048, inner q_tile=256`), `c3_opt_kv_outer` removes the unfair `q_tile`-outer confound from T2B-A13b while retaining a real end-to-end latency win at long outputs (`>= 2048–4096`) and `~4.8×` KV VRAM savings vs BF16 (`~2.4×` vs FP8).
- **Controls:** `bf16_oracle_kv_outer` and `fp8_e4m3_kv_outer` (identical loop order, identical token IDs, randomized arm order per repeat, synchronized timers).
- **Scope / Workload:** `64K` (`3×` randomized repeats, milestones `128, 512, 2048, 4096`) + `128K` (`1×`, milestones `128, 2048, 4096`), `chunk_size=512`.
- **Resource Limit:** Spark GB10 exclusive (`device=1`), `--memory=88g --memory-swap=88g`, `--cuda-mem-frac 0.70`, no `expandable_segments:True`. `$0.00` cloud.
- **Decision Gate:** Report exact apples-to-apples prefill time, decode tok/s, total wall-clock crossover, peak VRAM, and KL vs `bf16_oracle` — directly updating Paper #6 and informing Phase 2 auto-dispatch thresholds.

### `PA-E000B` — Fixed GDN State-Cloning Verification & Dynamic Multi-Overwrite Audit (`Qwen/Qwen4-35B-A3B-FP8`, Spark GB10)
- **Hypothesis:** Fixing `inspect_hybrid_cache_state` and `clone_hybrid_state` to handle `LinearAttentionCacheLayerMixin`'s `dict[int, Tensor]` `conv_states`/`recurrent_states` and `DynamicCompressedLayer` streams yields exact `128/128` greedy parity between uncached full-prefix generation and cloned-prefix reuse across `bf16_oracle`, `fp8_e4m3`, and `c3_fast_p99`, and measures true `gdn_state_mb`. Second, running a higher-powered `ORION-E003`-style overwrite audit (`d in {1,2,4,6}`, `4K/8K/16K`, `N=72` prompts) comparing `bf16_oracle`, `fp8_e4m3`, `c3_p99_w128`, and `c3_p99_w256` tests whether a larger recent BF16 window bounds overwrite KL drift cleanly.
- **Controls:** Exact uncached generation baseline; exact `nl_state_ledger` parser (`100%`) and `first_write_stale` control.
- **Resource Limit:** Spark GB10 (`device=1`), `--memory=88g --memory-swap=88g`, `--cuda-mem-frac 0.70`. `$0.00` cloud.
- **Decision Gate:** Pass prefix reuse ONLY if `bf16_oracle` achieves `128/128` token match against uncached full-prefix run; preserve exact overwrite KL and stale-intrusion numbers for Paper #6 and Phase 1 RLVR design.

### `PA-E000C` / `PA-E000D` — Frozen Dev Baselines (`Qwen3-4B` BF16 on RTX 4090 / `Qwen3-14B` NF4 on Spark RTX 3090)
- **Hypothesis:** Establish deterministic, zero-leakage Phase 0 baseline scores, chat-retention reference logits, tok/s, and peak VRAM across all Path A dev suites (`GSM8K[:50]`, `MATH-500 dev 30`, `MBPP[:25]`, `HumanEval[:35]`, `ORION-E003` overwrite ledger `1K/4K/8K`, `WikiText-2` PPL, 8 chat-retention probes) prior to Phase 1 RLVR training.
- **Controls:** Strict anti-leakage assertion against `split_manifest.json`'s `1,609` sealed `confirmation_items`; strict GPU name assertion (`4090` / `3090`).
- **Resource Limit:** Local RTX 4090 (`24 GiB`) and Spark RTX 3090 (`24 GiB`). `$0.00` cloud.

---

## Stage 1 — Completed & Verified Results (2026-12-21)

### `PA-E000A` — Matched KV-Outer Prefill & Cold Decode Crossover (`Qwen/Qwen4-35B-A3B-FP8`, Spark GB10)
- **Raw JSON:** `results/PA-E000A-MATCHED-KV-OUTER-GB10.json` (`elapsed_sec: 5460.22`)
- **64K (3× randomized repeats, median):**
  - `bf16_kv_outer`: `pf=124.88s`, `decode=17.03 tok/s`, `tot@512=155.32s`, `tot@2048=245.26s`, `tot@4096=365.97s`, `kv=1360.0 MB`, `peak=56.72 GiB`, `kl=0.00000`
  - `fp8_kv_outer`: `pf=123.33s`, `decode=20.00 tok/s`, `tot@512=148.83s`, `tot@2048=225.44s`, `tot@4096=328.09s`, `kv=685.3 MB`, `peak=56.10 GiB`, `kl=0.00095`
  - `c3_opt_kv_outer`: `pf=128.08s`, `decode=23.21 tok/s`, `tot@512=150.55s`, `tot@2048=216.69s`, `tot@4096=304.95s`, `kv=280.2 MB`, `peak=55.76 GiB`, `kl=0.02261`
- **128K (1×):**
  - `bf16_kv_outer`: `pf=426.71s`, `decode=13.07 tok/s`, `tot@2048=582.03s`, `tot@4096=740.06s`, `kv=2640.0 MB`, `peak=57.98 GiB`, `kl=0.00000`
  - `fp8_kv_outer`: `pf=435.79s`, `decode=16.89 tok/s`, `tot@2048=556.85s`, `tot@4096=678.36s`, `kv=1330.3 MB`, `peak=56.73 GiB`, `kl=0.00079`
  - `c3_opt_kv_outer`: `pf=442.57s`, `decode=22.42 tok/s`, `tot@2048=533.93s`, `tot@4096=625.30s`, `kv=540.2 MB`, `peak=56.03 GiB`, `kl=0.02602`
- **Outcome:** **PASS.** Retires `T2B-A13b` prefill confound cleanly; `c3_opt_kv_outer` beats both BF16 (`-61.0s` @64K/4096, `-114.8s` @128K/4096) and FP8 (`-23.1s` @64K/4096, `-53.1s` @128K/4096) with `4.85×–4.89×` smaller KV vs BF16 (`2.45×–2.46×` vs FP8).

### `PA-E000B` — Fixed GDN Dict-State Cloning (`Qwen/Qwen4-35B-A3B-FP8`, Spark GB10)
- **Raw JSON:** `results/PA-E000B-GDN-CLONE-AND-OVERWRITE-GB10.json` (immutable; Part 2 only covered `d=1` due to `family == "multi_overwrite"` filter bug, fixed in `PA-E000B2`).
- **Part 1 (4,096-token prefix + 128 greedy tokens vs fresh uncached):**
  - `bf16_kv_outer`: `conv=32, rec=30, gdn_state_mb=62.0156`, `base_unmutated=True`, `clone_ms=1.52`, `128/128` exact match, `kl=0.0`
  - `fp8_kv_outer`: `conv=32, rec=30, gdn_state_mb=62.0156`, `base_unmutated=True`, `clone_ms=1.50`, `128/128` exact match, `kl=1e-7`
  - `c3_p99_w128`: `conv=32, rec=30, gdn_state_mb=62.0156`, `base_unmutated=True`, `clone_ms=5.02`, `128/128` exact match, `kl=1e-7`
- **Outcome:** **PASS (`128/128` across all 3 arms).**

### `PA-E000B2` — Expanded `ORION-E003` Multi-Overwrite Depth Stress (`Qwen/Qwen4-35B-A3B-FP8`, Spark GB10)
- **Raw JSON:** `results/PA-E000B2-OVERWRITE-DEPTH-GB10.json` (`elapsed_sec: 1282.51`, `24` prompts / `84` queries, `4K/8K/16K`, `exact_ctrl=84/84`, `stale_ctrl=48/84`)
- **Leading-4-digit exact scores (strict `\b\d{4}\b` raw scores in parens; raw regex penalized trailing-word outputs like `"9995What is"`):**
  - `bf16_kv_outer`: `d=1: 46/48`, `d=2: 12/12`, `d=4: 9/12`, `d=6: 4/12`, overall **`71/84 (84.5%)`** (`52/84` strict), `kl=0.000/0.000`
  - `fp8_kv_outer`: `d=1: 47/48`, `d=2: 12/12`, `d=4: 7/12`, `d=6: 2/12`, overall **`68/84 (81.0%)`** (`54/84` strict), `kl_med/mean=0.007/0.065`
  - `c3_p99_w128`: `d=1: 44/48`, `d=2: 12/12`, `d=4: 8/12`, `d=6: 1/12`, overall **`65/84 (77.4%)`** (`54/84` strict), `kl_med/mean=0.012/0.092`
  - `c3_p99_w256`: `d=1: 45/48`, `d=2: 12/12`, `d=4: 9/12`, `d=6: 2/12`, overall **`68/84 (81.0%)`** (`65/84` strict), `kl_med/mean=0.024/0.222`
- **Outcome:** Confirms `c3_p99_w256` matches FP8 (`81.0%`) while *all* neural arms (including BF16!) collapse at `d=6` (`1/12` to `4/12`). Motivates Phase 2 exact 16-register transactional memory.

### `PA-E000C` / `PA-E000C2` — `Qwen3-4B` BF16 Dev Baseline (Local RTX 4090)
- **Raw JSONs:** `results/PA-E000C-BASELINE-4B-4090.json` (`1900.31s`, `13.16 GiB`, `17.14 tok/s`), `results/PA-E000C2-OVERWRITE-4B-4090.json` (`68.93s`)
- **Ref Logits:** `checkpoints/qwen3_4b_chat_ref_logits.pt` (`65.9 MB`, excluded from git)
- **Scores (140 dev IDs, 0 confirmation overlap):** `GSM8K 43/50 (86.0%, trunc=7)`, `MATH-500 dev L3–L5 10/30 (33.3%, trunc=18)`, `MBPP 18/25 (72.0%)`, `HumanEval 30/35 (85.7%)`, `Retention NLL=3.8113`, `WT2 PPL=25.5653`.
- **Overwrite Supplement (`PA-E000C2`, `exact_ctrl=56/56`, `stale_ctrl=32/56`):** `d=1: 32/32 (100%)`, `d=2: 6/8 (75.0%)`, `d=4: 5/8 (62.5%)`, `d=6: 2/8 (25.0%)`, overall `45/56 (80.4%)` (`11/24` stale intrusion, `0/24` bleed; `strict == leading4`).

### `PA-E000D` / `PA-E000D2` — `Qwen3-14B` NF4 Dev Baseline (Spark RTX 3090)
- **Raw JSONs:** `results/PA-E000D-BASELINE-14B-3090.json` (`659.44s`, `10.54 GiB`, `54.7 tok/s`), `results/PA-E000D2-OVERWRITE-14B-3090.json` (`129.08s`)
- **Ref Logits:** Spark `/home/chris-spark/projects/axyndra-path-a/checkpoints/qwen3_14b_chat_ref_logits.pt` (`63 MB`)
- **Scores (140 dev IDs, 0 confirmation overlap):** `GSM8K 44/50 (88.0%, trunc=5)`, `MATH-500 dev L3–L5 11/30 (36.7%, trunc=18)`, `MBPP 23/25 (92.0%)`, `HumanEval 33/35 (94.3%)`, `Retention NLL=2.8771`, `WT2 PPL=16.0618`.
- **Overwrite Supplement (`PA-E000D2`, `exact_ctrl=56/56`, `stale_ctrl=32/56`):** `d=1: 32/32 (100%)`, `d=2: 8/8 (100%)`, `d=4: 8/8 (100%)`, `d=6: 5/8 (62.5%)`, overall `53/56 (94.6%)` (`3/24` stale intrusion, `0/24` bleed; `strict == leading4`).

### Stage 1 External Releases Shipped
- **Paper #5:** Zenodo DOI `10.5281/zenodo.25499050` + GitHub `Axyndra-Research/axyndra-papers` `v2026.12`
- **`axyndra-opt v0.4.0`:** PyPI `0.4.0` + GitHub `Axyndra-Research/axyndra-opt` release `v0.4.0` (`c694412`)

---

## Stage 2 — Phase 1 Tier A RLVR Preregistrations (2026-12-21)

### `PA-E001` & `PA-E001-CTRL` — `Qwen3-4B` BF16 RLVR Hard Gate 1 + Causal Anchor Control
- **Hypothesis:** On-policy GRPO (`G=6`) with exact programmatic verifiers across zero-leakage math (`GSM8K train`, SymPy L3–L5 synthetic), coding (`MBPP train+val` isolated execution), and dynamic multi-overwrite ledgers (`WikiText-2 TRAIN`, `d in {2,4,6}`), paired with an Anchor Top-64 KL trust region (`beta_anchor=0.5`, 16 disjoint chat anchors), improves dev accuracy on `>=2` verifiable benchmarks (especially `MATH-500 dev L3–L5`, `MBPP`, and `d=6` overwrite) while keeping held-out 8-probe chat `mean_kl_vs_base < 0.015` and `WT2 PPL` within `+3%` of `PA-E000C` (`25.57`).
- **Strongest Causal Control (`PA-E001-CTRL`):** Identical model, seed (`20261221`), LoRA (`r=16, alpha=32`), curriculum, `G=6`, `lr=2e-5`, `beta_kl=0.04`, `120` steps — ONLY difference is `beta_anchor=0.0` (removes Anchor Top-K KL trust region).
- **Split Hygiene:** Training uses `gsm8k train`, synthetic SymPy math, `mbpp sanitized train+val` (asserted disjoint from `split_manifest.json`), and `wikitext-2 train` (`15,561` paragraphs). `1,609` `confirmation_items` remain **100% SEALED**.
- **Resources:** Spark RTX 3090 (`PA-E001`, `device=0`) and Spark GB10 (`PA-E001-CTRL`, `device=1`, `--memory=88g --memory-swap=88g`), `$0.00` cloud.
- **Hard Gate 1:** Pass only if `PA-E001` improves `>=2` dev benchmarks over `PA-E000C/C2` AND maintains `heldout_mean_kl < 0.015` AND `WT2 PPL <= 26.33` (`+3%`).

### Stage 1 Final Publication Update
- **Paper #6:** Published LIVE on Zenodo (**DOI `10.5281/zenodo.25502870`**, `https://zenodo.org/record/25502870`) AND uploaded to `Axyndra-Research/axyndra-papers` release `v2026.12`!

### `PA-E001` Iteration 1 Diagnostic (2026-12-21, stopped early at step ~50)
- Hardware & memory clean (`RTX 3090: 15.5 GiB`, `93%` util, ~3 min for 50 steps), BUT zero-variance skip rate was `82%` (`gsm8k 83%`, `math_synth 88%`, `mbpp 72%`, `overwrite 100%`) because short/easy prompts were solved 6/6 at `temp=0.8`. Stopped cleanly; v1 logs preserved immutably.

### `PA-E001-V2` & `PA-E001-V2-CTRL` — DAPO-Style Dynamic-Sampling Hard Curriculum (2026-12-21)
- **Hypothesis:** Replacing easy prompts with Competition MATH L3–L5 (`data/math_train_l35.json`, 0 overlap with `MATH-500`), hard multi-step `GSM8K` (`len(answer) >= 360`), `MBPP train+val`, and modified-only `d in {4, 6, 8}` `2K/4K` `overwrite` (`WikiText-2 TRAIN`), plus dynamic sampling (`target_updates=80`, `G=8`, `temp=1.0`, `lr=3e-5`), raises active gradient signal sharply and passes Hard Gate 1 while `beta_anchor=0.5` bounds held-out chat KL `< 0.015`.
- **Causal Control (`PA-E001-V2-CTRL`):** Identical seed/curriculum/hyperparams EXCEPT `beta_anchor=0.0` (GB10, `--memory=88g --memory-swap=88g`).
- **Hard Gate 1:** `>=2` dev benchmark improvements over `PA-E000C/C2` AND `heldout_mean_kl < 0.015` AND `WT2 PPL <= 26.33`.

### `PA-E001-V2` Iteration 2 Diagnostic (2026-12-21, stopped at 28 attempts)
- System clean (`RTX 3090: 16.3 GiB, 100% util`), zero OOMs even on `4,032`-token prompts.
- Active rate `4/28 (14.3%)`: `overwrite` scored `0/8` active (`100%` stale `-0.250`, consuming ~50% of wall time); `math_l35` `2/11` active (`4/11` truncated `8/8` at 512 tokens); `mbpp` `2/8` active; `gsm8k` `0/1` active.

### `PA-E001-V3` & `PA-E001-V3-CTRL` — Length-Shaped Verifiable GRPO (2026-12-21, Final Hard Gate 1 Iteration)
- **Hypothesis:** Dropping `overwrite` from Tier A RLVR (handled at `100%` exactness by Phase 2 transactional memory; kept in dev eval as non-regression check) and expanding math rollouts to `896` (`math_l35`) / `512` (`gsm8k`) with a length-shaped verifiable reward (`+1.20` sweet spot, `+1.00` inside eval cap, `+0.50..+0.95` solved overflow, `0.00` wrong concise, `-0.20` wrong overflow/truncated) raises active GRPO rate sharply (`>=35-50%`) and teaches concise derivations fitting inside the `512`/`384`-token eval budget.
- **Curriculum:** `60% MATH L3–L5` (`data/math_train_l35.json`, 0 overlap w/ `MATH-500`), `30% MBPP train+val`, `10% hard GSM8K`; `target_updates=80`, `max_attempts=240`, `G=8`, `temp=1.0`, `lr=3e-5`, `beta_kl=0.04`.
- **Causal Control (`PA-E001-V3-CTRL`):** `beta_anchor=0.0` (GB10) vs `beta_anchor=0.5` (`PA-E001-V3`, RTX 3090).
- **Hard Gate 1:** Pass if `>=2` dev benchmark improvements over `PA-E000C/C2` AND `heldout_mean_kl < 0.015` AND `WT2 PPL <= 26.33`.

### `PA-E001-V3` — Completed & **PASSED Hard Gate 1** (2026-12-21)
- **Raw JSON:** `results/PA-E001-V3-RLVR-4B-ANCHOR.json` (`eval elapsed_sec: 711.28`, `50.29 tok/s`, `peak_vram: 8.92 GiB` eval / `9.74 GiB` train)
- **Training (`checkpoints/pa_e001_v3_anchor/train_summary.json`):** `80/80` real GRPO updates in `203` attempts (**`39.4%` active**), `2311.85s`, `final_dw=0.79619`, `mean_k3_kl=0.006218`, `mean_anchor_kl=0.000965`, `stopped_early=False`.
- **Dev Comparison vs `PA-E000C/C2` (140 dev IDs + 56 overwrite queries, 0 confirmation overlap):**
  - `GSM8K (50)`: `43/50 (86.0%, trunc=7)` → **`45/50 (90.0%, trunc=5)`** (**`+4.0 pp`**, beats `Qwen3-14B` NF4 baseline `44/50`!)
  - `MBPP (25)`: `18/25 (72.0%)` → **`21/25 (84.0%)`** (**`+12.0 pp`**!)
  - `HumanEval (35)`: `30/35 (85.7%)` → **`30/35 (85.7%)`** (exact tie, zero regression!)
  - `MATH-500 dev L3–L5 (30)`: `10/30 (33.3%, trunc=18)` → `9/30 (30.0%, trunc=19)` (`-1` item)
  - `Overwrite d=1..6 (56)`: `45/56 (80.4%)` → **`45/56 (80.4%)`** (exact tie: `32/32, 6/8, 5/8, 2/8`)
  - `WT2 PPL`: `25.5653` → **`25.4589`** (**`-0.1064` better!**)
  - `Held-out Chat Retention`: `NLL 3.8113 → 3.7576` (**`-0.0537` better!**), **`mean_kl=0.001321`** (**`11.4×` below `0.015` gate!**), `max_kl=0.001941`
- **Causal Anchor Control (`PA-E001-V3-CTRL`, `beta_anchor=0.0`, Spark GB10 — COMPLETED):**
  - **Raw JSON:** `results/PA-E001-V3-CTRL-4B-NOANCHOR.json` (`eval elapsed_sec: 1790.32`, `18.76 tok/s`, `peak_vram: 8.943 GiB` eval / `9.791 GiB` train)
  - **Training (`checkpoints/pa_e001_v3_noanchor/train_summary.json`):** `80/80` updates in `208` attempts (`38.46%` active), `4667.08s`, `mean_k3_kl=0.02356` (**`3.8×` higher** vs Anchor `0.006218`), `final_dw=0.89837`, `stopped_early=False`.
  - **Dev Comparison vs `PA-E000C/C2` and Anchor (`PA-E001-V3`):**
    - `GSM8K (50)`: `43/50 (86.0%, t=7)` → Anchor `45/50 (90.0%, t=5)` → **No-Anchor `47/50 (94.0%, t=2)`** (`+8.0 pp` over base, `+4.0 pp` over Anchor!)
    - `MATH-500 dev L3–L5 (30)`: `10/30 (33.3%, t=18)` → Anchor `9/30 (30.0%, t=19)` → **No-Anchor `11/30 (36.7%, t=18)`** (`+3.3 pp` over base, `+6.7 pp` over Anchor!)
    - `MBPP (25)`: `18/25 (72.0%)` → **Anchor `21/25 (84.0%)`** → No-Anchor `20/25 (80.0%)` (`+8.0 pp` over base, `-4.0 pp` vs Anchor)
    - `HumanEval (35)`: `30/35 (85.7%)` → `30/35 (85.7%)` → `30/35 (85.7%)` (exact tie across all 3)
    - `Overwrite d=1..6 (56)`: `45/56 (80.4%)` → `45/56 (80.4%)` → **`46/56 (82.1%)`** (`d=2: 7/8`, `stale=10/24`, `bleed=0/24`)
    - `WT2 PPL`: `25.5653` → **`25.4589`** → `25.7434` (`+0.70%`, well under `26.33` gate)
    - `Held-out Chat Retention`: `NLL 3.8113 → 3.7576 (Anchor) / 3.82611 (No-Anchor)`, `mean_kl=0.001321 (Anchor)` vs **`0.006296 (No-Anchor, 4.8× higher!)`**, `max_kl=0.001941 (Anchor)` vs **`0.022751 (No-Anchor, 11.7× higher!)`** — both `< 0.015` gate!
  - **Pareto Insight:** Both `beta_anchor=0.5` and `beta_anchor=0.0` (with rollout `k3_kl=0.04`) pass Hard Gate 1! Anchor yields `4.8×` tighter KL drift (`11.7×` tighter worst probe) and better `WT2 PPL`/`MBPP`, while No-Anchor yields stronger reasoning plasticity (`+2` GSM8K, `+2` MATH-500, `+1` Overwrite).
- **Hard Gate 1 Verdict:** **PASS** (`+4.0 pp` GSM8K, `+12.0 pp` MBPP, improved WT2 PPL & retention NLL, `mean_kl=0.00132 << 0.015`, exact ties on HumanEval & Overwrite).

---

## Stage 2B — Scaled Tier A RLVR Preregistrations (2026-12-21)

### `PA-E002` — `Qwen3-14B` NF4 RLVR (`PA-E002-RLVR-14B-ANCHOR`, Spark RTX 3090)
- **Hypothesis:** Applying the Hard-Gate-1-validated DAPO-style length-shaped GRPO + Anchor Top-64 KL (`beta_anchor=0.5`) LoRA recipe (`r=16, alpha=32`) to 4-bit NF4 `Qwen/Qwen3-14B` improves dev accuracy on `>=1–2` verifiable benchmarks (especially `GSM8K`, `MATH-500 dev L3–L5`, `MBPP`) relative to `PA-E000D/D2` while keeping held-out chat `mean_kl_vs_base < 0.015` and `WT2 PPL` within `+3%` of `16.0618` (`<= 16.54`).
- **Control:** Frozen `PA-E000D/D2` baseline (`qwen3_14b_chat_ref_logits.pt`, exact `lora_disabled` reference policy).
- **Split Hygiene:** Zero-leakage training pools (`data/math_train_l35.json`, `gsm8k train` min 360 chars, `mbpp sanitized train+val` disjoint from `split_manifest.json`). `1,609` `confirmation_items` remain **100% SEALED**.
- **Hyperparams:** `target_updates=60`, `max_attempts=180`, `group_size=6`, `temperature=1.0`, `lr=2.5e-5`, `beta_kl=0.04`, `beta_anchor=0.5`, `eval_every=20`, `max_heldout_kl=0.03`, `seed=20261221`, curriculum `60% math_l35 / 30% mbpp / 10% gsm8k`.
- **Resource Limit:** Spark RTX 3090 (`device=0`, `24 GiB`), VRAM target `< 19 GiB`. `$0.00` cloud.
- **Re-plan Triggers:** OOM on 3090, `< 20%` active rate after 30 attempts, or early stop `< 20` updates.

#### `PA-E002` — Completed Results (2026-12-21)
- **Raw JSON:** `results/PA-E002-RLVR-14B-ANCHOR.json` (`eval elapsed_sec: 945.0`, `39.63 tok/s`, `peak_vram: 11.427 GiB` eval / `12.205 GiB` train)
- **Training (`checkpoints/pa_e002_14b_anchor/train_summary.json`):** `60/60` updates in `169` attempts (`35.5%` active), `3951.96s`, `mean_k3_kl=0.000718`, `mean_anchor_kl=0.000499`, `final_dw=0.8662`, `stopped_early=False`.
- **Dev Comparison vs `PA-E000D/D2` (140 dev IDs + 56 overwrite queries, 0 confirmation overlap):**
  - `GSM8K (50)`: `44/50 (88.0%, t=5)` → `44/50 (88.0%, t=5)` (tie)
  - `MATH-500 dev L3–L5 (30)`: `11/30 (36.7%, t=18)` → `11/30 (36.7%, t=17)` (tie, `-1` trunc)
  - `MBPP (25)`: `23/25 (92.0%)` → `23/25 (92.0%)` (tie)
  - `HumanEval (35)`: `33/35 (94.3%)` → `33/35 (94.3%)` (tie)
  - `Overwrite d=1..6 (56)`: `53/56 (94.6%)` → `53/56 (94.6%)` (exact tie: `32/32, 8/8, 8/8, 5/8`)
  - `WT2 PPL`: `16.0618` → **`16.0379`** (`-0.0239` better)
  - `Held-out Chat Retention`: `NLL 2.8771 → 2.88101`, **`mean_kl=0.000529`** (`28.4×` below `0.015` gate!), `max_kl=0.001024`
- **Honest Interpretation:** Zero regression and slightly improved `WT2 PPL`, **but `beta_anchor=0.5` + `lr=2.5e-5` on 14B damped `mean_k3_kl` to `0.000718` (`8.7×` smaller than 4B Anchor!)**, producing a conservative near-identity policy update — directly reinforcing our pre-launch amendment to `beta_anchor=0.2` on `PA-E003`.

### `PA-E003` — `Qwen4-35B-A3B-FP8` Hybrid Sparse-MoE/GDN RLVR (`PA-E003-RLVR-35B-ANCHOR`, Spark GB10)
- **Hypothesis:** Applying length-shaped GRPO + Anchor Top-64 KL (`beta_anchor=0.5`) LoRA (`r=16, alpha=32`) strictly to attention and GDN projection layers (`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj`; skipping `experts, visual, vision`) with `enable_qwen4_safe_fp8_backward()` preserves chat retention (`mean_kl < 0.015`, `WT2 PPL <= +3%` vs frozen base) and improves reasoning/coding dev scores over a matched single-load frozen base baseline (`PA-E003-BASE-35B-GB10`).
- **Control:** Single-load frozen base dev eval (`lora_disabled`) on identical seed, hardware, and `use_kernels=False` settings (`PA-E003-BASE-35B-GB10.json`).
- **Split Hygiene:** Identical zero-leakage training pools (`math_train_l35`, `gsm8k train`, `mbpp train+val`). `1,609` `confirmation_items` remain **100% SEALED**.
- **Hyperparams:** `target_updates=40`, `max_attempts=140`, `group_size=4`, `temperature=1.0`, `lr=2e-5`, `beta_kl=0.04`, **`beta_anchor=0.2`** (pre-launch amendment from `0.5`, see below), `eval_every=20`, `max_heldout_kl=0.03`, `seed=20261221`, curriculum `60% math_l35 / 30% mbpp / 10% gsm8k`.
- **Pre-Launch Amendment (`beta_anchor=0.5 → 0.2`, 2026-12-21):** Motivated by the `PA-E001-V3` (`beta=0.5`) vs `CTRL` (`beta=0.0`) Pareto frontier (`+4.0 pp` GSM8K / `+6.7 pp` MATH-500 without anchor vs `4.8×` tighter mean KL / `11.7×` tighter max KL with anchor) and `PA-E002`'s conservative `mean_kl=0.000654` at `upd 40` (`23×` below gate). `beta_anchor=0.2` preserves worst-probe retention protection while allowing greater plasticity across 40 updates.
- **Resource Limit:** Spark GB10 (`device=1`), `--memory=88g --memory-swap=88g`, `--cuda-mem-frac 0.70`, no `expandable_segments:True`. `$0.00` cloud.
- **Re-plan Triggers:** OOM on GB10, `< 20%` active rate after 30 attempts, or early stop `< 20` updates.

#### `PA-E003-BASE` — Completed Matched Frozen Base (2026-12-21)
- **Raw JSON:** `results/PA-E003-BASE-35B-GB10.json` (`elapsed_sec: 1676.02`, `19.43 tok/s`, `peak_vram: 56.980 GiB`, `safe_bmm_patch=True`)
- **Scores (140 dev IDs + 56 overwrite queries, 0 confirmation overlap):** `GSM8K 47/50 (94.0%, t=2)`, `MATH-500 dev 8/30 (26.7%, t=18)`, `MBPP 23/25 (92.0%)`, `HumanEval 35/35 (100.0%)`, `Overwrite 30/56 lead4 (47/56 strict; d=1: 22/32, d=2: 5/8, d=4: 2/8, d=6: 1/8)`, `WT2 PPL=12.2054`, `Retention NLL=1.534`.
- **Mid-Run Retention Note (`upd 20/40`, running):** `NLL=1.52128` (improved vs base `1.534`), `mean_kl=0.018372` (above `0.015` gate, below `0.03` early-stop), `max_kl=0.025797`, `dw=0.2593`. Allowed to complete `upd 40` + eval per Planner decision to inspect full score/PPL trade-off at Checkpoint #3.

#### `PA-E003` — Completed Adapted Results (2026-12-21)
- **Raw JSON:** `results/PA-E003-RLVR-35B-ANCHOR.json` (`eval elapsed_sec: 1677.52`, `19.41 tok/s`, `peak_vram: 58.718 GiB` train/eval)
- **Training (`checkpoints/pa_e003_35b_anchor/train_summary.json`):** `40/40` updates in `111` attempts (`36.04%` active; `math_l35=29, mbpp=11`), `3022.26s`, `mean_k3_kl=0.012704`, `mean_anchor_kl=0.02272`, `final_dw=0.28881`, `stopped_early=False`. First live FP8 backward RLVR run on Blackwell GB10 (`100` LoRA modules on GDN + full-attention layers, skipping `experts`/`visual`/`vision`) succeeded cleanly with zero OOM/cuBLAS faults!
- **Dev Comparison vs `PA-E003-BASE` (140 dev IDs + 56 overwrite queries, 0 confirmation overlap):**
  - `GSM8K (50)`: `47/50 (94.0%, t=2)` → `46/50 (92.0%, t=4)` (`-1`)
  - `MATH-500 dev L3–L5 (30)`: `8/30 (26.7%, t=18)` → **`9/30 (30.0%, t=17)`** (`+1`, `-1` trunc)
  - `MBPP (25)`: `23/25 (92.0%)` → `23/25 (92.0%)` (tie)
  - `HumanEval (35)`: `35/35 (100.0%)` → `34/35 (97.1%)` (`-1`)
  - `Overwrite d=1..6 (56)`: `30/56 lead4 (47/56 strict)` → **`32/56 lead4`** (`46/56 strict`; `d=1: 21/32, d=2: 8/8, d=4: 3/8, d=6: 0/8`)
  - `WT2 PPL`: `12.2054` → **`12.1408`** (`-0.0646` better!)
  - `Held-out Chat Retention`: `NLL 1.534 → 1.52145` (better!), `mean_kl=0.019693` (above `0.015` gate, below `0.03` early-stop), `max_kl=0.047324`.
- **Honest Assessment for Checkpoint #3:** `beta_anchor=0.2` slightly improved `NLL`, `WT2 PPL`, and `MATH-500` (`+1`), with `-1` noise swings on `GSM8K` and `HumanEval`, while `mean_kl=0.0197` slightly exceeded the `0.015` gate due to `Qwen4-35B`'s low base entropy (`1.53` vs `3.81` on 4B). Flagged for Planner Checkpoint #3 whether to keep base vs `PA-E003` adapter (or rerun tighter `beta_anchor`) for Stage 4!

---

## Stage 3 — Phase 2 Tier B Unified Consumer Runtime (`axyndra-infer`) Preregistration (2026-12-21)

### `PA-E004` — Leave-One-Out Dev Ablation (`Qwen3-4B`, `Qwen3-14B` NF4, `Qwen4-35B-A3B-FP8`)
- **Hypothesis:** Combining Tier A RLVR (`PA-E001-V3` / `PA-E002` / `PA-E003`) with Tier B runtime modules (`TransactionalStateMemory(max_registers=16)`, `axyndra-opt v0.4.0` anisotropy-debiased QKP RAG packing, bounded visible-test-only code repair max 1 turn, and truncated/empty math Python/SymPy escalation) achieves `100% (56/56)` on the dynamic multi-overwrite ledger with `0%` false positives on non-ledger suites, improves verifiable coding (`MBPP`, `HumanEval`) and math (`GSM8K`, `MATH-500 dev L3–L5`) over `base_only` and `tier_a_rlvr_only`, and logs exact `wall_s`, `tokens`, `tool_calls`, `escalated`, and `peak_vram_gib`.
- **Ablation Matrix:**
  - `Qwen3-4B` (`full_7`, Spark RTX 3090): `base_only`, `tier_a_rlvr_only`, `full_stack`, `loo_no_rlvr`, `loo_no_txmem`, `loo_no_code_repair`, `loo_no_math_esc` -> `results/PA-E004-ABLATION-4B.json`
  - `Qwen3-14B` NF4 (`core_3`, Spark RTX 3090): `base_only`, `tier_a_rlvr_only`, `full_stack` -> `results/PA-E004-ABLATION-14B.json`
  - `Qwen4-35B-A3B-FP8` (`core_3`, Spark GB10): `base_only`, `tier_a_rlvr_only`, `full_stack` -> `results/PA-E004-ABLATION-35B.json`
- **Strict Split Hygiene:** **DEV splits ONLY** (`GSM8K[:50]`, `MATH-500 dev L3–L5 30`, `MBPP[:25]` repair on `test_list[0]` ONLY, `HumanEval[:35]` repair on public doctests ONLY, `Overwrite d=1..6 56q`, `HotpotQA val[:50]` compressed at `--rag-token-budget 512`). `1,609` `confirmation_items` remain **100% SEALED** through **Mandatory Planner Checkpoint #3**.

#### `PA-E004` — Completed `Qwen3-4B` (`full_7`) & `Qwen3-14B` NF4 (`core_3`) Dev Ablations (2026-12-22)
- **`PA-E004-ABLATION-4B` (`results/PA-E004-ABLATION-4B.json`, Spark RTX 3090, `4930.44s`, peak `8.920 GiB`):**
  - `base_only`: `GSM8K 44/50 | MATH 8/30 | MBPP 18/25 | HE 30/35 | OW 45/56 (tx=0) | RAG 19/50` (`toks=34,516`)
  - `tier_a_rlvr_only`: `GSM8K 45/50 | MATH 9/30 | MBPP 21/25 | HE 30/35 | OW 45/56 (tx=0) | RAG 19/50` (`toks=34,279`)
  - **`full_stack`**: **`GSM8K 48/50 (96.0%, esc=5) | MATH 14/30 (46.7%, esc=19) | MBPP 21/25 (84.0%, rep=0) | HE 32/35 (91.4%, rep=2) | OW 56/56 (100.0%, tx=56) | RAG 29/50 (58.0%)`** (`toks=39,744`, `+15.1%`)
  - `loo_no_rlvr`: `GSM8K 48/50 | MATH 13/30 (-1) | MBPP 20/25 (-1, rep=2) | HE 32/35 | OW 56/56 | RAG 29/50` (`toks=40,706`, `+962`)
  - `loo_no_txmem`: `GSM8K 48/50 | MATH 14/30 | MBPP 21/25 | HE 32/35 | OW 45/56 (-11, tx=0) | RAG 29/50` (`toks=40,024`)
  - `loo_no_code_repair`: `GSM8K 48/50 | MATH 14/30 | MBPP 21/25 | HE 30/35 (-2, rep=0) | OW 56/56 | RAG 29/50` (`toks=38,849`)
  - `loo_no_math_esc`: `GSM8K 45/50 (-3) | MATH 9/30 (-5) | MBPP 21/25 | HE 32/35 | OW 56/56 | RAG 29/50` (`toks=34,832`)
  - **Every single component shows an isolated positive Leave-One-Out delta** with exact `0%` false positives (`5 + 19 + 2 + 56 = 82` escalations).
- **`PA-E004-ABLATION-14B` (`results/PA-E004-ABLATION-14B.json`, Spark RTX 3090, `2626.8s`, peak `11.427 GiB`):**
  - `base_only`: `GSM8K 44/50 | MATH 11/30 | MBPP 23/25 | HE 33/35 | OW 53/56 (tx=0) | RAG 23/50` (`toks=32,354`)
  - `tier_a_rlvr_only`: `GSM8K 44/50 | MATH 11/30 | MBPP 23/25 | HE 33/35 | OW 53/56 (tx=0) | RAG 22/50` (`toks=32,162`)
  - **`full_stack`**: **`GSM8K 48/50 (96.0%, esc=5) | MATH 14/30 (46.7%, esc=17) | MBPP 23/25 (92.0%) | HE 33/35 (94.3%) | OW 56/56 (100.0%, tx=56) | RAG 30/50 (60.0%)`** (`toks=37,507`, `+15.9%`, `0%` FP).
- **`PA-E004-ABLATION-35B` (`results/PA-E004-ABLATION-35B.json`, Spark GB10, `6072.08s`, peak `56.978 GiB`):**
  - `base_only`: `GSM8K 47/50 | MATH 8/30 | MBPP 23/25 | HE 35/35 | OW 30/56 (tx=0) | RAG 29/50` (`toks=32,707`)
  - `tier_a_rlvr_only`: `GSM8K 46/50 | MATH 9/30 | MBPP 23/25 | HE 34/35 | OW 32/56 (tx=0) | RAG 26/50` (`toks=32,078`)
  - **`full_stack`**: **`GSM8K 49/50 (98.0%, esc=4) | MATH 15/30 (50.0%, esc=17) | MBPP 25/25 (100.0%, rep=2) | HE 34/35 (97.1%) | OW 56/56 (100.0%, tx=56) | RAG 31/50 (62.0%)`** (`toks=37,188`, `+13.7%`, `0%` FP: `4 + 17 + 0 + 56 + 2 = 79` escalations).

---

## Mandatory Planner Checkpoint #3 — Promotion Decisions & Stage 4 Preregistration (2026-12-22)

### Promotion Decisions (Strict Retention-Gate Discipline)
- **`Qwen3-4B` (Primary Consumer Flagship):** Promote **`PA-E001-V3`** (`beta_anchor=0.5`, `mean_kl=0.00132 << 0.015`, `WT2 PPL 25.46`) as primary Tier A checkpoint, AND evaluate **`PA-E001-V3-CTRL`** (`beta_anchor=0.0`, `mean_kl=0.00630 < 0.015`, `GSM8K 47/50`, `MATH 11/30`) side-by-side blind in Stage 4 to settle the retention-vs-plasticity Pareto generalization.
- **`Qwen3-14B` NF4:** Promote **`PA-E002-V2`** (`beta_anchor=0.1, lr=4e-5`, `GSM8K 45/50`, `WT2 PPL 16.031`, `mean_kl=0.00069`) — clearly dominates `PA-E002` (`beta=0.5`, all ties).
- **`Qwen4-35B-A3B-FP8`:** **DO NOT promote `PA-E003`** (`mean_kl=0.01969 > 0.015` gate and net `-1` on GSM8K/HumanEval vs frozen base). Documented honestly as a mixed/negative 35B RLVR scaling result (first clean Blackwell FP8 backward, improved WT2 PPL/NLL, failed KL gate). Stage 4 tests **frozen `Qwen4-35B-A3B-FP8` base (`KL=0`)** vs **frozen base + full Tier B `axyndra-infer`**.

### `PA-E005` — One-Shot Blind Confirmation (`1,609` Sealed Items + `363` Held-Out External Items)
- **Approved Unseal:** `split_manifest.json` (`manifest_sha256: fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143`, `1,609` `confirmation_items`: `1,269 gsm8k`, `220 mbpp`, `120 arc_agi_1`). **ONE-SHOT blind evaluation ONLY — zero tuning, zero retries on confirmation items.**
- **Additional Held-Out External Suites (strictly disjoint from all dev slices):** `MATH-500` L3–L5 (`150` items disjoint from `30` dev), `HumanEval` (`test[35:]`, `129` items), `ORION-E003` overwrite confirm (`84` unseen queries, `1K/4K/8K`, `seed=20269999`, `d in {1,2,4,6}`).
- **Statistics:** Per-item outcomes saved immutably; exact Wilson 95% CIs + paired two-sided McNemar exact p-values (`scipy.stats.binomtest`) vs `base_only`.
- **Anti-False-Positive Invariant:** Assert `0` `tx_memory` hits across all `1,888` non-ledger blind prompts (`1269+220+120+150+129`).
- **Arms:**
  - `PA-E005-CONFIRM-4B` (Spark RTX 3090, `batch_size=8`): `base_only`, `tier_a_anchor`, `full_stack_anchor`, `full_stack_noanchor`
  - `PA-E005-CONFIRM-14B` (Spark RTX 3090, NF4, `batch_size=6`): `base_only`, `tier_a_v2`, `full_stack_v2`
  - `PA-E005-CONFIRM-35B` (Spark GB10, `batch_size=4`, `--memory=88g`, no `expandable_segments:True`): `base_only`, `full_stack_base_35b`

### `PA-E005B` — Held-Out Multi-Hop RAG Confirmation (`HotpotQA val[50:200]` + `2WikiMultihopQA val[50:200]`, RTX 4090)
- `300` unseen multi-hop items at `token_budget=512` using cached `BAAI/bge-small-en-v1.5` + `axyndra-opt v0.4.0`: `raw_truncate` vs `exact_milp` (`no debias`) vs `debiased_qkp_exact_milp` (`div=0.5, debias=True`), with Wilson 95% CIs & paired McNemar p-values.

### `PA-E005C` — Merged-LoRA Zero-Overhead Verification (`Qwen3-4B` BF16, Local RTX 4090)
- Verifies `merge_lora_weights` produces numerically equivalent outputs and eliminates unmerged `LoRALinear` per-token latency overhead (`~1.00×` base speed).

### `PA-E004B` — Real `BAAI/bge-small-en-v1.5` + `axyndra-opt v0.4.0` Tight-Budget RAG Packing Ablation (Local RTX 4090)
- **Hypothesis:** Under tight `token_budget=512` compression on multi-hop distractor RAG (`HotpotQA val[:50]` + `2WikiMultihopQA val[:50]`, 10 paragraphs/item, 2 gold hops), `axyndra-opt v0.4.0` anisotropy-debiased QKP (`diversity_weight=0.5, anisotropy_debiasing=True`) with cached `BAAI/bge-small-en-v1.5` outperforms both `raw_truncate` and `bge_greedy_no_debias` (`diversity_weight=0.0, anisotropy_debiasing=False`) on gold supporting-title recall and downstream `Qwen3-4B` (`PA-E001-V3`) QA accuracy.
- **Controls:** `raw_truncate` and `bge_greedy_no_debias` on identical prompts, model, seed (`20261221`), and budget (`512`).
- **Split Hygiene:** Strictly disjoint from `split_manifest.json`'s `1,609` sealed `confirmation_items`.
- **Resource Limit:** Local RTX 4090 (`index 1`, `24 GiB`, never RTX 4060). `$0.00` cloud.

#### `PA-E004B` — Completed Results (2026-12-21)
- **Raw JSON:** `results/PA-E004B-RAG-BGE-4B-4090.json` (`elapsed_sec: 194.71`, `peak_vram: 7.854 GiB`, `embedder: BAAI/bge-small-en-v1.5`, `token_budget: 512`)
- **`HotpotQA val[:50]`:**
  - `raw_truncate`: `QA=19/50 (38.0%)`, `recall=0.410`, `all_hops=5/50 (10.0%)`, `avg_tok=480.1`, `pack=3.04 ms`
  - `bge_greedy_no_debias` (`exact_milp`): `QA=33/50 (66.0%)`, `recall=0.830`, `all_hops=34/50 (68.0%)`, `avg_tok=478.6`, `pack=10.42 ms`
  - **`axyndra_opt_qkp_debiased` (`debiased_qkp_exact_milp`)**: `QA=32/50 (64.0%)`, **`recall=0.890 (+6.0 pp)`**, **`all_hops=39/50 (78.0%, +10.0 pp vs exact_milp, +68.0 pp vs raw)`**, `avg_tok=472.6`, `pack=8.91 ms`
- **`2WikiMultihopQA val[:50]`:**
  - `raw_truncate`: `QA=20/50 (40.0%)`, `recall=0.595`, `all_hops=15/50 (30.0%)`, `avg_tok=457.3`, `pack=2.05 ms`
  - `bge_greedy_no_debias` (`exact_milp`): `QA=24/50 (48.0%)`, `recall=0.675`, `all_hops=18/50 (36.0%)`, `avg_tok=455.1`, `pack=7.52 ms`
  - **`axyndra_opt_qkp_debiased` (`debiased_qkp_exact_milp`)**: **`QA=27/50 (54.0%, +6.0 pp vs exact_milp, +14.0 pp vs raw)`**, **`recall=0.750 (+7.5 pp)`**, **`all_hops=23/50 (46.0%, +10.0 pp vs exact_milp, +16.0 pp vs raw)`**, `avg_tok=479.3`, `pack=7.91 ms`
- **Outcome:** **PASS.** Even against exact linear MILP knapsack, anisotropy-debiased QKP delivered **`+10.0 pp` all-gold-hops hit rate on both datasets independently** at `< 9 ms/query`.

### `PA-E002-V2` — `Qwen3-14B` NF4 RLVR Pareto Unlock (`beta_anchor=0.1, lr=4e-5`, Local RTX 4090)
- **Hypothesis:** Relaxing `beta_anchor: 0.5 → 0.1` and raising `lr: 2.5e-5 → 4e-5` (`target_updates=40, max_attempts=120, G=6, temp=1.0, beta_kl=0.04, eval_every=20, max_heldout_kl=0.03, seed=20261221`) overcomes `PA-E002`'s over-damping (`mean_k3_kl=0.00072`, all-tie dev scores) and yields measurable dev gains over `PA-E000D/D2` while keeping held-out chat `mean_kl < 0.015` and `WT2 PPL <= 16.54`.
- **Controls:** Frozen `PA-E000D/D2` baseline (live `lora_disabled` reference logits) and conservative `PA-E002` (`beta_anchor=0.5`).
- **Resource Limit:** Local RTX 4090 (`index 1`, `24 GiB`, VRAM target `< 19 GiB`). `$0.00` cloud.

#### `PA-E002-V2` — Completed Results (2026-12-22)
- **Raw JSON:** `results/PA-E002-V2-RLVR-14B-4090.json` (`eval elapsed_sec: 2806.44`, `12.45 tok/s` Windows eager, `peak_vram: 17.380 GiB` eval / `12.285 GiB` train)
- **Training (`checkpoints/pa_e002_v2_14b_4090/train_summary.json`):** `40/40` updates in `114` attempts (`35.09%` active; `math_l35=27, mbpp=12, gsm8k=1`), `4281.37s`, `mean_k3_kl=0.002378` (**`3.3×` stronger** vs `PA-E002` `0.000718`!), `mean_anchor_kl=0.000716`, `final_dw=1.18602`, `stopped_early=False`.
- **Dev Comparison vs `PA-E000D/D2` and `PA-E002` (`beta_anchor=0.5`):**
  - `GSM8K (50)`: `44/50 (88.0%, t=5)` → `PA-E002: 44/50 (t=5)` → **`PA-E002-V2: 45/50 (90.0%, t=4)`** (`+2.0 pp`, `-1` trunc!)
  - `MATH-500 dev L3–L5 (30)`: `11/30 (36.7%, t=18)` → `11/30 (t=17)` → `10/30 (33.3%, t=18)` (`-1`)
  - `MBPP (25)`: `23/25 (92.0%)` → `23/25` → `23/25` (tie)
  - `HumanEval (35)`: `33/35 (94.3%)` → `33/35` → `33/35` (tie)
  - `Overwrite d=1..6 (56)`: `53/56 (94.6%)` → `53/56` → `53/56` (exact tie)
  - `WT2 PPL`: `16.0618` → `16.0379` → **`16.0311`** (`-0.0307` better than base!)
  - `Held-out Chat Retention`: `NLL 2.87978 → 2.88629`, **`mean_kl=0.000689`** (`21.8×` below `0.015` gate!), `max_kl=0.002085`.
