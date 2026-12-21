# Path A Research Contract

1. **Zero Cloud Spend:** `$0.00`. Authorized local GPUs only:
   - Windows **RTX 4090** (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1`, assert `"4090"` in device name). NEVER use the laptop RTX 4060 (`index 0`).
   - Spark **RTX 3090** (`device=0`) and **GB10** (`device=1`, `--memory=88g --memory-swap=88g`, `--cuda-mem-frac 0.70`, omit `expandable_segments:True`).
   - Protected Spark services (`spark-lan-api`, `spark-qwen27-lan`, `a02-nano-1797731509`) are strictly hands-off.
2. **Strict Split Hygiene:** `axyndra-qgenesis/configs/q14/eval/split_manifest.json` `confirmation_items` (`1,609` items) are **100% SEALED** through Phases 0–2. Never inspect, tune on, or evaluate them before Phase 3 approval.
3. **Tier Separation:** Never mix Tier A (permanently merged weights, `1.00×` tok/s) with Tier B (runtime KV compression, RAG packing, exact tools, self-gating compute). Report both separately.
4. **Preregistration & Immutability:** Record hypothesis, controls, splits, seeds, resource limits, and kill gate in `EXPERIMENT_LEDGER.md` before every material run. Never overwrite raw JSON results; preserve negatives.
5. **Macro Kill-Switch:** Every sub-track gets at most 5–8 targeted iterations before an explicit Graduate / Pivot / Kill review. No toy-world drift.
