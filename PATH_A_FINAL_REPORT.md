# Axyndra Path A — Final Report (`v1.0.0`)

**Repo:** [`Axyndra-Research/axyndra-path-a`](https://github.com/Axyndra-Research/axyndra-path-a) (`v1.0.0`)  
**Paper #7:** Zenodo DOI [`10.5281/zenodo.25538007`](https://zenodo.org/record/25538007) (`axyndra-papers v2026.12`)  
**Status:** Stage 4 One-Shot Blind Confirmation — **ALL THREE MODELS (`Qwen3-4B`, `Qwen3-14B` NF4, `Qwen4-35B-A3B-FP8`) COMPLETE** (`n = 2,272` blind items, `0` false positives); scaled `v1.0` RLVR (`PA-E006-V1-4B` `400` upd, `PA-E006-V1-14B` `200` upd) + standalone merged+unwrapped BF16 exports (`PA-E006E`) COMPLETE; external releases (`Paper #5`, `Paper #6`, `Paper #7`, `axyndra-opt v0.4.0`) LIVE.  
**Sealed Manifest SHA-256:** `fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143` (`1,609` sealed `confirmation_items`: `1,269` GSM8K, `220` MBPP, `120` ARC-AGI-1; `0` cross-partition overlap).  
**Total Blind Evaluation Scope:** `2,272` unseen items (`1,609` sealed + `150` held-out `MATH-500` L3–L5 + `129` held-out `HumanEval` + `84` unseen `ORION-E003` overwrite queries + `300` held-out multi-hop RAG items).  
**Total Cloud Spend:** `$0.00` (100% authorized local consumer hardware: RTX 4090 `24 GiB`, Spark RTX 3090 `24 GiB`, Spark GB10 `121.69 GiB` unified).

---

## 1. Executive Summary

Path A tests a disciplined two-tier architecture for achieving frontier-grade reliability on consumer hardware without sacrificing native decode throughput or chat retention:

- **Tier A — Intrinsic Weights (RLVR + Anchor Top-64 KL, merged & unwrapped for `1.00×` base speed):** On-policy DAPO-style dynamic-sampling GRPO with length-shaped exact programmatic verification (`MATH` L3–L5, `GSM8K`, `MBPP`), anchored to the frozen base policy via Top-64 KL divergence over disjoint chat prompts.
- **Tier B — Unified Consumer Runtime (`axyndra-infer` / `axyndra-serve`):** Deterministic 16-register transactional working memory (`0%` false positives across `1,888` non-ledger blind prompts), `axyndra-opt v0.4.0` anisotropy-debiased Quadratic Knapsack (QKP) RAG packing (`< 9 ms/query`), bounded visible-test-only code repair (max 1 turn), and isolated `python -I` math escalation triggered only on truncated or empty pass-1 derivations.

### Headline Blind Confirmation Table (`PA-E005` + `PA-E005B`, `n = 2,272` Unseen Items)

| Model | Arm | GSM8K (`n=1,269`) | MBPP (`n=220`) | ARC-AGI-1 (`n=120`) | MATH-500 L3–L5 (`n=150`) | HumanEval (`n=129`) | Overwrite `d=1..6` (`n=84`) | Tokens | `tx` FP / `1,888` |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen3-4B` (BF16) | `base_only` | `1100/1269` (`86.68%`) | `149/220` (`67.73%`) | `1/120` (`0.83%`) | `47/150` (`31.33%`) | `97/129` (`75.19%`) | `63/84` (`75.00%`) | `461,532` | `0` |
| `Qwen3-4B` (BF16) | `tier_a_anchor` (`β=0.5`) | `1108/1269` (`87.31%`) | `153/220` (`69.55%`) | `1/120` (`0.83%`) | `50/150` (`33.33%`) | `95/129` (`73.64%`) | `63/84` (`75.00%`) | `452,831` (`-1.9%`) | `0` |
| **`Qwen3-4B` (BF16)** | **`full_stack_anchor` (`β=0.5`)** | **`1148/1269` (`90.46%`, +3.78 pp, `p=1.33e-7`)** | **`163/220` (`74.09%`, +6.36 pp, `p=5.19e-4`)** | `1/120` (`0.83%`, cell `0.2704`) | **`75/150` (`50.00%`, +18.67 pp, `p=7.45e-9`)** | `95/129` (`73.64%`, `p=0.727`) | **`84/84` (`100.00%`, +25.00 pp, `p=9.54e-7`)** | `498,886` (`+8.1%`) | **`0`** |
| `Qwen3-4B` (BF16) | `full_stack_noanchor` (`β=0.0`) | `1139/1269` (`89.76%`, +3.08 pp, `p=2.37e-4`) | `164/220` (`74.55%`, +6.82 pp, `p=1.49e-3`) | `2/120` (`1.67%`) | `71/150` (`47.33%`, +16.00 pp, `p=8.05e-7`) | `92/129` (`71.32%`, `p=0.227`) | `84/84` (`100.00%`, +25.00 pp) | `472,000` (`+2.3%`) | `0` |
| `Qwen3-14B` (NF4) | `base_only` | `1160/1269` (`91.41%`) | `168/220` (`76.36%`) | `2/120` (`1.67%`) | `50/150` (`33.33%`) | `103/129` (`79.84%`) | `77/84` (`91.67%`) | `398,164` | `0` |
| `Qwen3-14B` (NF4) | `tier_a_v2` (`β=0.1`) | `1167/1269` (`91.96%`, `p=0.167`) | `167/220` (`75.91%`) | `3/120` (`2.50%`) | `49/150` (`32.67%`) | `105/129` (`81.40%`) | `77/84` (`91.67%`) | `396,514` (`-0.4%`) | `0` |
| **`Qwen3-14B` (NF4)** | **`full_stack_v2` (`β=0.1`)** | **`1192/1269` (`93.93%`, +2.52 pp, `p=4.08e-9`)** | **`173/220` (`78.64%`, +2.28 pp, `p=0.180`)** | **`3/120` (`2.50%`, +0.83 pp)** | **`61/150` (`40.67%`, +7.34 pp, `p=0.0127`)** | **`105/129` (`81.40%`, +1.56 pp)** | **`84/84` (`100.00%`, +8.33 pp, `p=0.0156`)** | `431,588` (`+8.4%`) | **`0`** |
| `Qwen4-35B-A3B-FP8` | `base_only` | `1007/1269` (`79.35%`) | `179/220` (`81.36%`) | `2/120` (`1.67%`) | `50/150` (`33.33%`) | `117/129` (`90.70%`) | `52/84` (`61.90%`) | `501,115` | `0` |
| **`Qwen4-35B-A3B-FP8`** | **`full_stack_base_35b`** | **`1207/1269` (`95.11%`, +15.76 pp, `p=1.63e-57`)** | **`187/220` (`85.00%`, +3.64 pp, `p=7.81e-3`)** | `2/120` (`1.67%`, cell `0.3494`) | **`64/150` (`42.67%`, +9.34 pp, `p=1.22e-4`)** | `117/129` (`90.70%`) | **`84/84` (`100.00%`, +38.10 pp, `p=4.66e-10`)** | `585,693` (`+16.9%`) | **`0`** |

*Note on `Qwen3-4B` Wilson 95% CIs (`full_stack_anchor`):* GSM8K `[88.7, 92.0]`, MBPP `[67.9, 79.4]`, ARC-AGI-1 `[0.15, 4.57]`, MATH-500 `[42.1, 57.9]`, HumanEval `[65.4, 80.5]`, Overwrite `[95.6, 100.0]`.  
*Note on `Qwen3-14B` NF4 Wilson 95% CIs (`full_stack_v2`):* GSM8K `[92.48, 95.12]`, MBPP `[72.75, 83.54]`, ARC-AGI-1 `[0.85, 7.09]`, MATH-500 `[33.13, 48.67]`, HumanEval `[73.81, 87.17]`, Overwrite `[95.63, 100.0]`. Every single one of the 6 blind suites improved (`530` tool calls, `0` FP / `1,888`, peak `13.19 GiB`).  
*Note on `Qwen4-35B-A3B-FP8` Wilson 95% CIs (`full_stack_base_35b`):* GSM8K `[93.79, 96.17]`, MBPP `[79.68, 89.12]`, ARC-AGI-1 `[0.46, 5.87]`, MATH-500 `[35.03, 50.67]`, HumanEval `[84.44, 94.60]`, Overwrite `[95.63, 100.0]`. Total **`256` new wins vs only `2` regressions** across all `1,972` blind items (`732` tool calls, `0` FP / `1,888`, peak `56.97 GiB`).

### Headline Held-Out Multi-Hop RAG Packing Confirmation (`PA-E005B`, `n = 300`, `512`-Token Budget, `BGE-small`)

| Dataset | Method | QA Exact/F1 Hit | Supporting Recall | All Gold Hops Hit | Avg Pack Time |
|---|---|---|---|---|---|
| `HotpotQA val[50:200]` (`n=150`) | `raw_truncate` | `64/150` (`42.7%`, CI `[35.0,50.7]`) | `45.3%` | `30/150` (`20.0%`) | `2.72 ms` |
| `HotpotQA val[50:200]` (`n=150`) | `exact_milp_no_debias` | `95/150` (`63.3%`, CI `[55.4,70.6]`) | `81.3%` | `103/150` (`68.7%`) | `9.45 ms` |
| **`HotpotQA val[50:200]` (`n=150`)** | **`debiased_qkp_exact_milp`** | `91/150` (`60.7%`, `p=1.98e-4` vs raw) | **`85.3%`** | **`108/150` (`72.0%`, `p=1.08e-18` vs raw)** | `8.55 ms` |
| `2WikiMultihopQA val[50:200]` (`n=150`) | `raw_truncate` | `57/150` (`38.0%`, CI `[30.6,46.0]`) | `60.5%` | `48/150` (`32.0%`) | `2.15 ms` |
| `2WikiMultihopQA val[50:200]` (`n=150`) | `exact_milp_no_debias` | `60/150` (`40.0%`, CI `[32.5,48.0]`) | `65.7%` | `57/150` (`38.0%`) | `7.44 ms` |
| **`2WikiMultihopQA val[50:200]` (`n=150`)** | **`debiased_qkp_exact_milp`** | **`68/150` (`45.3%`, `+5.3 pp` vs MILP)** | **`77.8%`** | **`76/150` (`50.7%`, `+12.7 pp` vs MILP `p=0.00132`, `p=2.50e-5` vs raw)** | `8.22 ms` |

---

## 2. Phase 0 — Matched Long-Context KV-Outer & GDN State Verification

- **`PA-E000A` (`Qwen4-35B-A3B-FP8`, Spark GB10, matched KV-outer loop `kv_tile=2048, q_tile=256`):**
  - **64K (3× median):** `bf16` `17.03 tok/s` (`1360.0 MB` KV, `tot@4096=365.97s`) → `fp8` `20.00 tok/s` (`685.3 MB`, `328.09s`) → **`c3_opt_kv_outer` `23.21 tok/s` (`+36.3%` vs BF16, `280.2 MB` [`4.85×` smaller], `304.95s` [`-61.0s`], `kl=0.0226`)**.
  - **128K (1×):** `bf16` `13.07 tok/s` (`2640.0 MB`, `tot@4096=740.06s`) → `fp8` `16.89 tok/s` (`1330.3 MB`, `678.36s`) → **`c3_opt_kv_outer` `22.42 tok/s` (`+71.5%` vs BF16, `540.2 MB` [`4.89×` smaller], `625.30s` [`-114.8s`], `kl=0.0260`)**.
- **`PA-E000B` (GDN dict-state cloning):** `conv=32, rec=30, 62.02 MB`, `base_unmutated=True`, **`128/128` exact greedy parity** across `bf16`, `fp8`, and `c3_p99_w128` (`clone_ms=1.50–5.02`).
- **`PA-E000B2` (`ORION-E003` overwrite depth stress, `4K/8K/16K`, `n=84`):** `c3_p99_w256` matched `fp8` (`68/84 = 81.0%` vs `bf16 71/84 = 84.5%`), while **every neural arm collapsed at `d=6`** (`1/12`–`4/12`), motivating Tier B exact transactional memory.
- **Baselines (`PA-E000C/C2` `Qwen3-4B`, `PA-E000D/D2` `Qwen3-14B` NF4):** Recorded cleanly with zero confirmation overlap (`4B` `WT2 PPL 25.57`, `OW 45/56`; `14B` `WT2 PPL 16.06`, `OW 53/56`).

---

## 3. Phase 1 — Tier A RLVR & The Anchor Top-64 KL Generalization Proof

- **Hard Gate 1 (`PA-E001-V3`, `Qwen3-4B`, `β_anchor=0.5`, `80` updates, `39.4%` active):** Improved `GSM8K` (`43→45/50`, `+4.0 pp`), `MBPP` (`18→21/25`, `+12.0 pp`), `WT2 PPL` (`25.565→25.459`), and chat retention NLL (`3.811→3.758`) at `mean_kl=0.00132` (`11.4×` below the `0.015` gate).
- **Blind Reversal of Small-`N` Dev Noise (Anchor vs No-Anchor):** On the `50`-item dev split, unanchored `PA-E001-V3-CTRL` (`β_anchor=0.0`) appeared stronger on reasoning (`GSM8K +2`, `MATH +2`). **On `1,972` blind confirmation items (`PA-E005-CONFIRM-4B`), Anchor Top-64 KL (`β=0.5`) reversed that ranking**, outperforming No-Anchor on:
  - `GSM8K`: `1148` vs `1139` (**`+9` items**, regressions `b=18` vs `35` — **nearly half!**)
  - `MATH-500 L3–L5`: `75` vs `71` (**`+4` items**, regressions `b=0` vs `1`)
  - `HumanEval`: `95` vs `92` (**`+3` items**, regressions `b=5` vs `8`)
  - `MBPP`: `163` vs `164` (`-1`, regressions `b=1` vs `3`)
- **Entropy Scaling Finding Across Model Sizes:** Fixed `β_anchor` interacted strongly with base model chat entropy (`Qwen3-4B` NLL `3.81` vs `Qwen3-14B` `2.88` vs `Qwen4-35B` `1.53`):
  - `PA-E002` (`14B`, `β=0.5`): over-damped (`k3=0.00072`, all-tie dev scores).
  - `PA-E002-V2` (`14B`, `β=0.1, lr=4e-5`): unlocked `3.3×` stronger updates (`k3=0.00238`, `GSM8K +2.0 pp`, `WT2 PPL 16.0311`, `mean_kl=0.000689`) -> promoted to Stage 4.
  - `PA-E003` (`35B`, `β=0.2`): first clean Blackwell GB10 FP8 backward (`58.72 GiB`, `WT2 PPL 12.205→12.141`, `NLL 1.534→1.521`), but `mean_kl=0.01969 > 0.015` gate -> **NOT promoted** to Stage 4.
  - *v0.2 fix:* `anchor_kl.py` now supports `entropy_normalize_anchor=True` (`reference_entropy / max(0.5, mean_h)`) for `PA-E006` scaled RLVR.

---

## 4. Phase 2 — Tier B Runtime (`axyndra-infer` / `axyndra-serve`) & LOO Ablations

- **`PA-E004-ABLATION-4B` (`full_7`, dev splits, `512`-tok RAG):** `base_only` (`44/50 | 8/30 | 18/25 | 30/35 | 45/56 | 19/50`) → **`full_stack`** (`48/50 | 14/30 | 21/25 | 32/35 | 56/56 | 29/50`, `+15.1%` tokens). **Every single component showed a strictly positive Leave-One-Out delta:** `loo_no_rlvr` (`-1 MATH, -1 MBPP, +962 tok`), `loo_no_txmem` (`-11 OW`), `loo_no_code_repair` (`-2 HE`), `loo_no_math_esc` (`-3 GSM8K, -5 MATH`).
- **`PA-E004-ABLATION-14B` (`core_3`):** `base_only` (`44/50 | 11/30 | 23/25 | 33/35 | 53/56 | 23/50`) → **`full_stack`** (`48/50 | 14/30 | 23/25 | 33/35 | 56/56 | 30/50`).
- **`PA-E004-ABLATION-35B` (`core_3`):** `base_only` (`47/50 | 8/30 | 23/25 | 35/35 | 30/56 | 29/50`) → **`full_stack`** (`49/50 | 15/30 | 25/25 | 34/35 | 56/56 | 31/50`).
- **`PA-E004B` (`BGE-small` + `axyndra-opt v0.4.0`, dev `val[:50]`):** **`+10.0 pp` all-gold-hops hit rate vs exact linear MILP** on BOTH HotpotQA (`78% vs 68%`) and 2WikiMultihopQA (`46% vs 36%`, QA `40%→48%→54%`).

---

## 5. Speed, VRAM & Serving (`PA-E005C`, `PA-E006A`, `PA-E006B`)

- **`PA-E005C` (merge alone):** `base 26.01 tok/s` | `unmerged_lora 16.04 tok/s` | `merged_lora 21.62 tok/s` (`1.35×` vs unmerged, `0.83×` vs base due to 252 Python `LoRALinear` wrapper dispatches/token; BF16 rounding divergence noted honestly over 96-token greedy rollout).
- **`PA-E006A` (`unwrap_merged_lora`, `252/252` layers, dev-only):** `base 25.86 tok/s` → **`merged+unwrapped 26.33 tok/s` (`1.0182×`, 0% overhead!)**; `synthesize_self_tests` lifted `HumanEval[:35]` from `30/35 (85.7%)` → **`32/35 (91.4%, +5.7 pp)`**.
- **`PA-E006B` (`axyndra-serve` HTTP + batched throughput, RTX 4090, `252/252` merged+unwrapped):**
  - Live HTTP (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`): all 4 probes HTTP `200`; `tx_memory_overwrite` exact `"7788"` in **`0.46 ms` (`0` tokens)**; `math_escalation` exact `"1610"`; `code_visible_test_repair` verified in `1` tool call.
  - `Qwen3-4B` BF16 merged+unwrapped: `bs=1` **`25.27 tok/s` (`7.66 GiB`)**, `bs=4` **`102.56 tok/s` agg (`25.64/stream`, `7.61 GiB`)**, `bs=8` **`217.42 tok/s` agg (`27.18/stream`, `7.71 GiB`)** (`static_cache_bs1` cleanly skipped on Windows due to `TritonMissing`).
  - `Qwen3-14B` NF4: `bs=1` **`18.45 tok/s` (`16.85 GiB`)**, `bs=4` **`78.96 tok/s` agg (`19.74/stream`, `17.00 GiB`)**.

---

## 6. Stage 4 Methodology & Exact Statistics (`PA-E005`)

- Sealed manifest verified at runtime before model load: `manifest_sha256 == fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143`, `1,609` `confirmation_items` (`1,269 gsm8k`, `220 mbpp`, `120 arc_agi_1`).
- Zero tuning, zero prompt/weight/scoring retries across confirmation items. (Hardware OOM retries on `35B` and `14B` adjusted ONLY `batch_size` / `arc_bs` / `ow_bs` and `empty_cache()`.)
- External held-out suites: `MATH-500` L3–L5 (`150` items disjoint from 30 dev), `HumanEval` (`test[35:]`, `129` items), `ORION-E003` overwrite confirm (`84` unseen queries, `1K/4K/8K`, `seed=20269999`), `HotpotQA val[50:200]` (`150`), `2WikiMultihopQA val[50:200]` (`150`).
- Anti-false-positive invariant: `tx_memory_false_positives == 0` asserted across ALL `1,888` non-ledger blind prompts per arm.
- Statistics: Exact Wilson 95% CIs + paired two-sided McNemar exact p-values (`scipy.stats.binomtest`) vs `base_only`.

---

## 7. Honest Negatives, Regressions, and Boundaries

1. **`PA-E003` (`Qwen4-35B-A3B-FP8` RLVR) Failed KL Gate:** Improved `WT2 PPL` (`12.205→12.141`) and `NLL` (`1.534→1.521`) and demonstrated clean Blackwell FP8 backward, but `mean_kl=0.01969 > 0.015` with `-1` dev swings on `GSM8K`/`HumanEval`. Not promoted to Stage 4.
2. **`ARC-AGI-1` Zero-Shot & Program Synthesis Boundary (`PA-E006A`, `PA-E006C`):** Zero-shot `Qwen3-4B` scored `1/120 (0.83%)` blind (`full_stack_anchor`). On `16` dev-only puzzles, executable program synthesis passed `0/16` train pairs on both `Qwen3-4B` (`512` tok, `PA-E006A`, `mean_cell_acc=0.6425`) and `Qwen3-14B` NF4 (`1024` tok, `3` attempts, `PA-E006C`, `mean_cell_acc=0.5586`, `9,918` tok / `~207` tok per attempt, `used_synthesis=0`). Safe fallback preserved exact raw baselines with zero regression; closing `ARC-AGI-1` requires dedicated DSL search / test-time training (`axyndra-ttt`).
3. **`HumanEval` Blind Doctest Gap:** `Qwen3-4B` blind `HumanEval` scored `97/129` base vs `95/129` `full_stack_anchor` (`p=0.727`, n.s.), as RLVR trained without doctest-style completion prompts and many held-out items lacked parseable doctests for visible-test repair. Dev self-test fallback (`PA-E006A`) closed this gap (`+5.7 pp` on `HumanEval[:35]`).
4. **BF16 Merge Rounding (`PA-E005C`):** Exact `merge_lora_weights` produces tiny BF16 rounding differences versus unmerged FP32-accumulated LoRA deltas, causing greedy rollout text divergence over 96 tokens (`greedy_text_match_unmerged_vs_merged=false`).
5. **Memory Limits & OOM Retries:** `PA-E005-CONFIRM-35B` OOM'd at `batch_size=4` inside `QSAIndexer.forward` (`34.25 GiB` FP32 score matrix on `ARC-AGI-1`); relaunched at `--batch-size 2, arc_bs=1`. `PA-E005-CONFIRM-14B` OOM'd at `batch_size=6 -> arc_bs=3` on 24 GiB RTX 3090; relaunched at `--batch-size 4, arc_bs=1, ow_bs=1`.

---

## 8. Scaled `v1.0` RLVR Results (`PA-E006-V1`, Entropy-Normalized Anchor Top-64 KL)

Training purely on the decontaminated **`9,146`-task pool** (`data/expanded_rlvr_pool_v1.json`, `overlap_count_after_filter=0`) with `entropy_normalize_anchor=True` yielded **zero dev regressions across all 5 suites + 2 retention metrics** on both `4B` and `14B`:

- **`PA-E006-V1-4B` (`Axyndra-4B-v1`, `400/400` upd, `38.17%` active, peak `12.49 GiB`):**
  - `upd 0 → 100 → 200 → 300 → 400` dev scaling curve: `GSM8K 43 → 45 → 45 → 43 → 46/50 (92.0%, +6.0 pp)` | `MATH-500 dev 10 → 9 → 9 → 9 → 11/30 (36.7%, +3.3 pp)` | `MBPP 18 → 19 → 22 → 22 → 21/25 (84.0%, +12.0 pp)` | `HE 30 → 29 → 29 → 29 → 30/35` | `OW 45/56` | **`WT2 PPL 25.5653 → 25.4714 → 25.4376 → 25.4220 → 25.3862`** | **`Chat NLL 3.8113 → 3.7653 → 3.7468 → 3.7363 → 3.7398`** (`mean_kl=0.001072`).
- **`PA-E006-V1-14B` (`Axyndra-14B-v1`, `200/200` upd, `33.78%` active, peak `12.29 GiB`):**
  - `GSM8K 44 → 46/50 (92.0%, +4.0 pp, trunc 5→2)` | `MATH-500 dev 11 → 12/30 (40.0%, +3.3 pp)` | `MBPP 23/25` | `HE 33/35` | `OW 53/56` | **`WT2 PPL 16.0618 → 16.0504`** | **`Chat NLL 2.8771 → 2.8729`** (`mean_kl=0.000624`, `24.0×` below gate!).
- **`PA-E006D-JETSON-EDGE-TXMEM` (`robot-desktop`, `aarch64`):** `84/84 (100.0%)` exact overwrite tracking at **`0.8637 ms` median** (`p95=1.772 ms`).

---

## 9. Shipped Artifacts & `v1.0.0` Release

- **Paper #7:** Zenodo DOI [`10.5281/zenodo.25538007`](https://zenodo.org/record/25538007) + GitHub `Axyndra-Research/axyndra-papers` `v2026.12` + `Axyndra-Research/axyndra-path-a` `v1.0.0`
- **Paper #5:** Zenodo DOI [`10.5281/zenodo.25499050`](https://zenodo.org/record/25499050) + GitHub `Axyndra-Research/axyndra-papers` `v2026.12`
- **Paper #6:** Zenodo DOI [`10.5281/zenodo.25502870`](https://zenodo.org/record/25502870) + GitHub `Axyndra-Research/axyndra-papers` `v2026.12`
- **`axyndra-opt v0.4.0`:** PyPI `0.4.0` + GitHub release `v0.4.0` (`c694412`)
- **Standalone Merged+Unwrapped BF16 Exports (`PA-E006E`, verified `0` wrappers + greedy reload smoke tests):**
  - `Axyndra-4B-v1` (`252/252` layers, `8,044,982,080` bytes, `model.safetensors` SHA-256 `fb57ed7e1d89ad725194d55a73951f3525f26842873ed603450c64ab076ada15`, `results/PA-E006E-EXPORT-4B-V1.json`; RTX 3090 smoke test `"408"` PASS)
  - `Axyndra-14B-v1` (`280/280` layers, `29,536,666,272` bytes, `model.safetensors` SHA-256 `d96c61879f42a1c770d09a45c4cdf8f6098b670fe2b39b3b1f48b9f498655c36`, `results/PA-E006E-EXPORT-14B-V1.json`; GB10 smoke test `"408"` PASS)
- **`axyndra-infer` / `axyndra-serve`:** CLI & OpenAI-compatible HTTP server (`path_a/cli.py`, `path_a/server.py`) supporting `--backend local` (merged+unwrapped `1.0182×`) and `--backend openai` proxy for vLLM/SGLang/llama.cpp/Ollama.
- **Standalone HF Exporter:** `path_a/rlvr/export_hf.py` (`merge_and_unwrap_inplace`, zero-wrapper assertion, safetensors + SHA256 metadata).
- **Expanded Zero-Leakage RLVR Pool v1:** `data/expanded_rlvr_pool_v1.json` (`9,146` verified tasks; `4,824` `math_l35`, `3,270` `gsm8k_hard`, `768` `python_code`, `284` `symbolic_logic`; `overlap_count_after_filter=0` against `3,062` IDs / `3,028` normalized texts).
