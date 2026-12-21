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
- **Causal Anchor Control (`PA-E001-V3-CTRL`, `beta_anchor=0.0`, running on GB10):**
  - At matched `upd 20`: `NLL=3.8403, mean_kl=0.001482, max_kl=0.003059` (vs Anchor `3.7850 / 0.001174 / 0.001933`)
  - At matched `upd 40`: `NLL=3.8079, mean_kl=0.004199, max_kl=0.015116` (vs Anchor `3.7677 / 0.001181 / 0.002269` — **`3.6×` higher mean KL and `6.7×` higher max KL without anchor!**)
- **Hard Gate 1 Verdict:** **PASS** (`+4.0 pp` GSM8K, `+12.0 pp` MBPP, improved WT2 PPL & retention NLL, `mean_kl=0.00132 << 0.015`, exact ties on HumanEval & Overwrite).
