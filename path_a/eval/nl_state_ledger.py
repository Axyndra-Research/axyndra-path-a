"""Natural-Language StateLedger-LM Benchmark & Exact Non-Neural Controls (for ORION-E003).

Generates deterministic, zero-leakage dynamic state-tracking prompts embedded in unseen
WikiText-2 TEST prose across four probe families:
  1. `single_write`         : static single-write delayed retrieval (baseline control)
  2. `multi_overwrite`      : sequential overwrites (depth d in {2, 4, 6}) + unaffected-slot queries
  3. `counterfactual_pairs` : paired contexts differing only by ONE late single-slot overwrite
  4. `indirect_2hop`        : mutable pointer -> vault -> 4-digit code compositional retrieval

Every assigned 4-digit code in a prompt is STRICTLY UNIQUE so every model error is
unambiguously decomposed into:
  - `exact_match`
  - `stale_value_intrusion` (output matches a superseded earlier code of the SAME vault/pointer)
  - `cross_key_bleed`       (output matches a code belonging to a DIFFERENT vault)
  - `other_hallucination`   (output matches no code in the context or fails 4-digit parsing)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

VAULT_NAMES = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]
POINTER_NAMES = ["LINK_X", "LINK_Y", "LINK_Z"]
CODE_RE = re.compile(r"\b(\d{4})\b")


@dataclass
class NLStateQuery:
    query_id: str
    role: str  # "single_write" | "modified" | "unaffected" | "cf_edited" | "cf_unaffected" | "indirect_2hop"
    target_vault: str
    question_text: str
    gold_code: str
    stale_codes: list[str]         # ordered oldest -> newest superseded codes for target
    other_vault_codes: list[str]   # codes belonging to OTHER vaults (current or stale)
    overwrite_depth: int           # number of writes to target (1 = never overwritten)


@dataclass
class NLStatePrompt:
    prompt_id: str
    family: str
    target_len_tokens: int
    context_text: str
    queries: list[NLStateQuery]
    pair_id: str | None = None
    pair_role: str | None = None  # "orig" | "cf"
    edited_vault: str | None = None


def _take_filler_words(word_pool: list[str], cursor: int, n_words: int) -> tuple[str, int]:
    if n_words <= 0:
        return "", cursor
    out: list[str] = []
    pool_n = len(word_pool)
    rem = n_words
    while rem > 0:
        take = min(rem, pool_n - cursor)
        out.extend(word_pool[cursor : cursor + take])
        cursor = (cursor + take) % pool_n
        rem -= take
    return " ".join(out), cursor


def _unique_codes(rng: np.random.Generator, n: int) -> list[str]:
    vals = rng.choice(np.arange(1000, 9999), size=n, replace=False)
    return [f"{int(v):04d}" for v in vals]


def build_frozen_nl_state_benchmark(
    wikitext_test_paragraphs: list[str],
    context_lengths: list[int] = [1024, 4096, 8192, 16384],
    n_prompts_per_cell: int = 4,
    seed: int = 91003,
) -> tuple[list[NLStatePrompt], dict[str, Any]]:
    """Build deterministic frozen natural-language StateLedger-LM prompts using ONLY WikiText-2 TEST prose.

    Approx token ratio: ~1.30 tokens per whitespace word in Qwen tokenizers -> target_words = int(target_len / 1.38)
    so actual token length sits cleanly near target_len_tokens without exceeding it.
    """
    rng = np.random.default_rng(seed)
    # Strip any 4-digit numbers from WikiText-2 TEST prose so distractor years (e.g. 1945) NEVER collide with vault codes!
    cleaned_words: list[str] = []
    for para in wikitext_test_paragraphs:
        clean_p = re.sub(r"\b\d{4}\b", "YEAR", para)
        toks = clean_p.split()
        if len(toks) >= 8:
            cleaned_words.extend(toks)
    assert len(cleaned_words) >= 5000, f"Insufficient distractor words: {len(cleaned_words)}"

    cursor = 0
    prompts: list[NLStatePrompt] = []

    for target_len in context_lengths:
        target_words = max(250, int(target_len / 1.38))

        # ------------------------------------------------------------------
        # Family 1: single_write (static control)
        # ------------------------------------------------------------------
        for idx in range(n_prompts_per_cell):
            codes = _unique_codes(rng, len(VAULT_NAMES))
            state = dict(zip(VAULT_NAMES, codes))
            parts: list[str] = []
            # Scatter 8 initial writes in the first 35% of the document
            init_words = int(target_words * 0.30)
            tail_words = target_words - init_words
            gaps = rng.multinomial(init_words, np.ones(len(VAULT_NAMES)) / len(VAULT_NAMES)).tolist()
            order = rng.permutation(VAULT_NAMES).tolist()
            for vname, g_w in zip(order, gaps):
                txt, cursor = _take_filler_words(cleaned_words, cursor, g_w)
                parts.append(txt)
                parts.append(f"\n[VAULT LOG] Initial assignment: Vault {vname} code is {state[vname]}.\n")
            tail_txt, cursor = _take_filler_words(cleaned_words, cursor, tail_words)
            parts.append(tail_txt)

            q_vaults = rng.choice(VAULT_NAMES, size=2, replace=False).tolist()
            queries = [
                NLStateQuery(
                    query_id=f"sw_{target_len}_{idx}_q{qi}",
                    role="single_write",
                    target_vault=qv,
                    question_text=(
                        f"Based on the vault logs in the document above, what is the current 4-digit code "
                        f"for Vault {qv}? Reply with ONLY the 4-digit number."
                    ),
                    gold_code=state[qv],
                    stale_codes=[],
                    other_vault_codes=[c for vn, c in state.items() if vn != qv],
                    overwrite_depth=1,
                )
                for qi, qv in enumerate(q_vaults)
            ]
            prompts.append(
                NLStatePrompt(
                    prompt_id=f"sw_{target_len}_{idx:02d}",
                    family="single_write",
                    target_len_tokens=target_len,
                    context_text=" ".join(parts),
                    queries=queries,
                )
            )

        # ------------------------------------------------------------------
        # Family 2: multi_overwrite (depth d in {2, 4, 6} + unaffected queries!)
        # ------------------------------------------------------------------
        for depth in (2, 4, 6):
            n_items = max(2, n_prompts_per_cell // 2)
            for idx in range(n_items):
                # 8 init codes + 2 modified vaults * (depth - 1) overwrite codes + 1 unqueried decoy tail update
                n_extra = 2 * (depth - 1) + 1
                all_codes = _unique_codes(rng, len(VAULT_NAMES) + n_extra)
                state = dict(zip(VAULT_NAMES, all_codes[: len(VAULT_NAMES)]))
                stale: dict[str, list[str]] = {vn: [] for vn in VAULT_NAMES}
                extra_iter = iter(all_codes[len(VAULT_NAMES) :])

                perm = rng.permutation(VAULT_NAMES).tolist()
                mod_vaults = perm[:2]
                q_unaff = perm[2:4]
                decoy_vault = perm[4]

                # Build chronological event list: 8 inits, then (depth-1) updates for each of the 2 mod_vaults,
                # then 1 unqueried decoy update so last-global-code recency heuristics get 0.0% on modified!
                events: list[str] = []
                init_order = rng.permutation(VAULT_NAMES).tolist()
                for vn in init_order:
                    events.append(f"\n[VAULT LOG] Initial assignment: Vault {vn} code is {state[vn]}.\n")
                for round_i in range(depth - 1):
                    for mv in mod_vaults:
                        new_c = next(extra_iter)
                        stale[mv].append(state[mv])
                        state[mv] = new_c
                        events.append(f"\n[VAULT UPDATE #{round_i + 1}] Vault {mv} code has been updated to {new_c}.\n")
                decoy_c = next(extra_iter)
                stale[decoy_vault].append(state[decoy_vault])
                state[decoy_vault] = decoy_c
                events.append(f"\n[VAULT UPDATE #{depth}] Vault {decoy_vault} code has been updated to {decoy_c}.\n")

                # Distribute filler words across events + a final delayed-retrieval tail (25% of doc!)
                tail_w = int(target_words * 0.25)
                mid_w = max(50, target_words - tail_w)
                gaps = rng.multinomial(mid_w, np.ones(len(events)) / len(events)).tolist()
                parts = []
                for ev, gw in zip(events, gaps):
                    txt, cursor = _take_filler_words(cleaned_words, cursor, gw)
                    parts.append(txt)
                    parts.append(ev)
                tail_txt, cursor = _take_filler_words(cleaned_words, cursor, tail_w)
                parts.append(tail_txt)

                # Query BOTH modified vaults (2) AND 2 unaffected vaults (2) = 4 queries per context!
                queries = []
                for qi, mv in enumerate(mod_vaults):
                    other_c = [state[v] for v in VAULT_NAMES if v != mv] + [
                        sc for v in VAULT_NAMES if v != mv for sc in stale[v]
                    ]
                    queries.append(
                        NLStateQuery(
                            query_id=f"ow_d{depth}_{target_len}_{idx}_mod{qi}",
                            role="modified",
                            target_vault=mv,
                            question_text=(
                                f"Based on all vault logs and updates in the document above, what is the "
                                f"FINAL current 4-digit code for Vault {mv}? Reply with ONLY the 4-digit number."
                            ),
                            gold_code=state[mv],
                            stale_codes=list(stale[mv]),
                            other_vault_codes=other_c,
                            overwrite_depth=depth,
                        )
                    )
                for qi, uv in enumerate(q_unaff):
                    other_c = [state[v] for v in VAULT_NAMES if v != uv] + [
                        sc for v in VAULT_NAMES if v != uv for sc in stale[v]
                    ]
                    queries.append(
                        NLStateQuery(
                            query_id=f"ow_d{depth}_{target_len}_{idx}_unaff{qi}",
                            role="unaffected",
                            target_vault=uv,
                            question_text=(
                                f"Based on all vault logs and updates in the document above, what is the "
                                f"FINAL current 4-digit code for Vault {uv}? Reply with ONLY the 4-digit number."
                            ),
                            gold_code=state[uv],
                            stale_codes=[],
                            other_vault_codes=other_c,
                            overwrite_depth=1,
                        )
                    )

                prompts.append(
                    NLStatePrompt(
                        prompt_id=f"ow_d{depth}_{target_len}_{idx:02d}",
                        family=f"multi_overwrite_d{depth}",
                        target_len_tokens=target_len,
                        context_text=" ".join(parts),
                        queries=queries,
                    )
                )

        # ------------------------------------------------------------------
        # Family 3: counterfactual_pairs (tested at 4K and 8K for paired isolation!)
        # ------------------------------------------------------------------
        if target_len in (4096, 8192):
            for idx in range(max(2, n_prompts_per_cell // 2)):
                all_codes = _unique_codes(rng, len(VAULT_NAMES) + 3)
                state_orig = dict(zip(VAULT_NAMES, all_codes[: len(VAULT_NAMES)]))
                stale_orig: dict[str, list[str]] = {vn: [] for vn in VAULT_NAMES}

                perm = rng.permutation(VAULT_NAMES).tolist()
                early_mod = perm[0]
                cf_vault = perm[1]
                unaff_probe = perm[2:4]
                late_decoy = perm[4]

                pre_events = [
                    f"\n[VAULT LOG] Initial assignment: Vault {vn} code is {state_orig[vn]}.\n"
                    for vn in rng.permutation(VAULT_NAMES).tolist()
                ]
                # One early overwrite common to both branches
                stale_orig[early_mod].append(state_orig[early_mod])
                state_orig[early_mod] = all_codes[len(VAULT_NAMES)]
                pre_events.append(
                    f"\n[VAULT UPDATE #1] Vault {early_mod} code has been updated to {state_orig[early_mod]}.\n"
                )

                pre_w = int(target_words * 0.68)
                post_w1 = int(target_words * 0.12)
                post_w2 = max(30, target_words - pre_w - post_w1)
                gaps = rng.multinomial(pre_w, np.ones(len(pre_events)) / len(pre_events)).tolist()
                pre_parts: list[str] = []
                for ev, gw in zip(pre_events, gaps):
                    txt, cursor = _take_filler_words(cleaned_words, cursor, gw)
                    pre_parts.append(txt)
                    pre_parts.append(ev)
                pre_text = " ".join(pre_parts)
                post_mid, cursor = _take_filler_words(cleaned_words, cursor, post_w1)
                post_tail, cursor = _take_filler_words(cleaned_words, cursor, post_w2)
                neutral_pad, cursor = _take_filler_words(cleaned_words, cursor, 12)

                # One late unqueried decoy overwrite identical in BOTH branches so cf_code is NEVER last global code!
                late_decoy_code = all_codes[len(VAULT_NAMES) + 2]
                stale_orig[late_decoy].append(state_orig[late_decoy])
                state_orig[late_decoy] = late_decoy_code
                post_text = (
                    post_mid
                    + f"\n[VAULT UPDATE #3] Vault {late_decoy} code has been updated to {late_decoy_code}.\n"
                    + post_tail
                )

                # Counterfactual branch edits ONLY `cf_vault`
                cf_code = all_codes[len(VAULT_NAMES) + 1]
                state_cf = dict(state_orig)
                stale_cf = {k: list(v) for k, v in stale_orig.items()}
                stale_cf[cf_vault].append(state_cf[cf_vault])
                state_cf[cf_vault] = cf_code

                orig_ctx = pre_text + f"\n{neutral_pad}\n" + post_text
                cf_ctx = pre_text + f"\n[VAULT UPDATE #2] Vault {cf_vault} code has been updated to {cf_code}.\n" + post_text

                pair_id = f"cfpair_{target_len}_{idx:02d}"
                for p_role, ctx, st_map, sl_map in [
                    ("orig", orig_ctx, state_orig, stale_orig),
                    ("cf", cf_ctx, state_cf, stale_cf),
                ]:
                    qs: list[NLStateQuery] = []
                    # Edited vault query (include BOTH current and stale codes of all other vaults!)
                    other_ed = [st_map[vn] for vn in VAULT_NAMES if vn != cf_vault] + [
                        sc for vn in VAULT_NAMES if vn != cf_vault for sc in sl_map[vn]
                    ]
                    qs.append(
                        NLStateQuery(
                            query_id=f"{pair_id}_{p_role}_edited",
                            role="cf_edited",
                            target_vault=cf_vault,
                            question_text=(
                                f"Based on all vault logs and updates in the document above, what is the "
                                f"FINAL current 4-digit code for Vault {cf_vault}? Reply with ONLY the 4-digit number."
                            ),
                            gold_code=st_map[cf_vault],
                            stale_codes=list(sl_map[cf_vault]),
                            other_vault_codes=other_ed,
                            overwrite_depth=1 if p_role == "orig" else 2,
                        )
                    )
                    # 2 unaffected vault queries
                    for ui, uv in enumerate(unaff_probe):
                        other_uv = [st_map[vn] for vn in VAULT_NAMES if vn != uv] + [
                            sc for vn in VAULT_NAMES if vn != uv for sc in sl_map[vn]
                        ]
                        qs.append(
                            NLStateQuery(
                                query_id=f"{pair_id}_{p_role}_unaff{ui}",
                                role="cf_unaffected",
                                target_vault=uv,
                                question_text=(
                                    f"Based on all vault logs and updates in the document above, what is the "
                                    f"FINAL current 4-digit code for Vault {uv}? Reply with ONLY the 4-digit number."
                                ),
                                gold_code=st_map[uv],
                                stale_codes=list(sl_map[uv]),
                                other_vault_codes=other_uv,
                                overwrite_depth=1,
                            )
                        )
                    prompts.append(
                        NLStatePrompt(
                            prompt_id=f"{pair_id}_{p_role}",
                            family="counterfactual_pairs",
                            target_len_tokens=target_len,
                            context_text=ctx,
                            queries=qs,
                            pair_id=pair_id,
                            pair_role=p_role,
                            edited_vault=cf_vault,
                        )
                    )

        # ------------------------------------------------------------------
        # Family 4: indirect_2hop (mutable pointer -> vault -> code, at 1K/4K/8K)
        # ------------------------------------------------------------------
        if target_len in (1024, 4096, 8192):
            for idx in range(max(2, n_prompts_per_cell // 2)):
                codes = _unique_codes(rng, len(VAULT_NAMES) + 3)
                state = dict(zip(VAULT_NAMES, codes[: len(VAULT_NAMES)]))
                perm = rng.permutation(VAULT_NAMES).tolist()
                v_old_target = perm[0]
                v_new_target = perm[1]
                v_decoy_1 = perm[2]
                v_decoy_2 = perm[3]
                # Overwrite v_new_target's code once so BOTH hops are mutable, then add 2 decoy updates AFTER
                # so last-global-code recency heuristics get 0% accuracy!
                stale_map: dict[str, list[str]] = {vn: [] for vn in VAULT_NAMES}
                stale_new_v = state[v_new_target]
                stale_map[v_new_target].append(state[v_new_target])
                state[v_new_target] = codes[len(VAULT_NAMES)]
                stale_map[v_decoy_1].append(state[v_decoy_1])
                state[v_decoy_1] = codes[len(VAULT_NAMES) + 1]
                stale_map[v_decoy_2].append(state[v_decoy_2])
                state[v_decoy_2] = codes[len(VAULT_NAMES) + 2]

                ptr = POINTER_NAMES[idx % len(POINTER_NAMES)]
                events = [
                    f"\n[VAULT LOG] Initial assignment: Vault {vn} code is {codes[i]}.\n"
                    for i, vn in enumerate(VAULT_NAMES)
                ]
                events.append(f"\n[POINTER LOG] Channel {ptr} currently routes to Vault {v_old_target}.\n")
                events.append(f"\n[VAULT UPDATE #1] Vault {v_new_target} code has been updated to {state[v_new_target]}.\n")
                events.append(f"\n[VAULT UPDATE #2] Vault {v_decoy_1} code has been updated to {state[v_decoy_1]}.\n")
                events.append(f"\n[POINTER UPDATE] Channel {ptr} has been redirected to Vault {v_new_target}.\n")
                events.append(f"\n[VAULT UPDATE #3] Vault {v_decoy_2} code has been updated to {state[v_decoy_2]}.\n")

                tail_w = int(target_words * 0.25)
                mid_w = max(50, target_words - tail_w)
                gaps = rng.multinomial(mid_w, np.ones(len(events)) / len(events)).tolist()
                parts = []
                for ev, gw in zip(events, gaps):
                    txt, cursor = _take_filler_words(cleaned_words, cursor, gw)
                    parts.append(txt)
                    parts.append(ev)
                tail_txt, cursor = _take_filler_words(cleaned_words, cursor, tail_w)
                parts.append(tail_txt)

                # stale_codes[0] = superseded value of new target vault; stale_codes[1] = old pointer target vault code
                # other_vault_codes = ALL current + superseded codes of every remaining vault (exact partition of context codes!)
                other_ind = [state[vn] for vn in VAULT_NAMES if vn not in (v_new_target, v_old_target)] + [
                    sc for vn in VAULT_NAMES if vn not in (v_new_target, v_old_target) for sc in stale_map[vn]
                ]
                q = NLStateQuery(
                    query_id=f"ind2hop_{target_len}_{idx}_q0",
                    role="indirect_2hop",
                    target_vault=v_new_target,
                    question_text=(
                        f"Based on all vault and pointer logs in the document above, which vault does "
                        f"Channel {ptr} FINALY route to, and what is that vault's FINAL current 4-digit code? "
                        f"Reply with ONLY the 4-digit number."
                    ).replace("FINALY", "FINALLY"),
                    gold_code=state[v_new_target],
                    stale_codes=[stale_new_v, state[v_old_target]],
                    other_vault_codes=other_ind,
                    overwrite_depth=2,
                )
                prompts.append(
                    NLStatePrompt(
                        prompt_id=f"ind2hop_{target_len}_{idx:02d}",
                        family="indirect_2hop",
                        target_len_tokens=target_len,
                        context_text=" ".join(parts),
                        queries=[q],
                    )
                )

    # Compute SHA-256 manifest
    h = hashlib.sha256()
    for p in prompts:
        h.update(json.dumps(asdict(p), sort_keys=True, separators=(",", ":")).encode("utf-8"))
    manifest = {
        "n_prompts": len(prompts),
        "n_total_queries": sum(len(p.queries) for p in prompts),
        "context_lengths": context_lengths,
        "sha256": h.hexdigest(),
    }
    return prompts, manifest


def exact_nl_state_parser(context_text: str, question_text: str) -> str:
    """Exact non-neural regex state-ledger interpreter (100% algorithmic ceiling)."""
    vault_state: dict[str, str] = {}
    ptr_state: dict[str, str] = {}
    for line in context_text.splitlines():
        m_init = re.search(r"Initial assignment: Vault ([A-Z]+) code is (\d{4})\.", line)
        if m_init:
            vault_state[m_init.group(1)] = m_init.group(2)
            continue
        m_upd = re.search(r"Vault ([A-Z]+) code has been updated to (\d{4})\.", line)
        if m_upd:
            vault_state[m_upd.group(1)] = m_upd.group(2)
            continue
        m_pi = re.search(r"Channel ([A-Z_]+) currently routes to Vault ([A-Z]+)\.", line)
        if m_pi:
            ptr_state[m_pi.group(1)] = m_pi.group(2)
            continue
        m_pu = re.search(r"Channel ([A-Z_]+) has been redirected to Vault ([A-Z]+)\.", line)
        if m_pu:
            ptr_state[m_pu.group(1)] = m_pu.group(2)
            continue

    m_qp = re.search(r"Channel ([A-Z_]+)", question_text)
    if m_qp:
        target_v = ptr_state.get(m_qp.group(1), "")
        return vault_state.get(target_v, "0000")
    m_qv = re.search(r"Vault ([A-Z]+)", question_text)
    if m_qv:
        return vault_state.get(m_qv.group(1), "0000")
    return "0000"


def first_write_nl_control(context_text: str, question_text: str) -> str:
    """Non-neural stale control: returns ONLY the first recorded code for the vault/pointer."""
    vault_first: dict[str, str] = {}
    ptr_first: dict[str, str] = {}
    for line in context_text.splitlines():
        m_init = re.search(r"Initial assignment: Vault ([A-Z]+) code is (\d{4})\.", line)
        if m_init and m_init.group(1) not in vault_first:
            vault_first[m_init.group(1)] = m_init.group(2)
        m_pi = re.search(r"Channel ([A-Z_]+) currently routes to Vault ([A-Z]+)\.", line)
        if m_pi and m_pi.group(1) not in ptr_first:
            ptr_first[m_pi.group(1)] = m_pi.group(2)
    m_qp = re.search(r"Channel ([A-Z_]+)", question_text)
    if m_qp:
        return vault_first.get(ptr_first.get(m_qp.group(1), ""), "0000")
    m_qv = re.search(r"Vault ([A-Z]+)", question_text)
    if m_qv:
        return vault_first.get(m_qv.group(1), "0000")
    return "0000"


def last_global_code_nl_control(context_text: str, question_text: str) -> str:
    """Non-neural recency shortcut control: returns the last 4-digit code appearing anywhere in context."""
    matches = CODE_RE.findall(context_text)
    return matches[-1] if matches else "0000"


def classify_nl_prediction(raw_output: str, q: NLStateQuery) -> dict[str, Any]:
    m = CODE_RE.search(raw_output)
    pred = m.group(1) if m else ""
    exact = pred == q.gold_code
    stale_hit = (not exact) and (pred in q.stale_codes)
    bleed_hit = (not exact) and (not stale_hit) and (pred in q.other_vault_codes)
    other_err = (not exact) and (not stale_hit) and (not bleed_hit)
    stale_index = q.stale_codes.index(pred) if stale_hit else None
    return {
        "parsed_code": pred,
        "exact": exact,
        "stale_intrusion": stale_hit,
        "stale_index": stale_index,
        "cross_key_bleed": bleed_hit,
        "other_error": other_err,
    }


def evaluate_nl_controls(prompts: list[NLStatePrompt]) -> dict[str, Any]:
    ctrls = {
        "exact_state_ledger_parser": exact_nl_state_parser,
        "first_write_stale_control": first_write_nl_control,
        "last_global_code_control": last_global_code_nl_control,
    }
    res: dict[str, Any] = {}
    for cname, fn in ctrls.items():
        by_fam: dict[str, dict[str, int]] = {}
        by_role: dict[str, dict[str, int]] = {}
        cf_pairs: dict[str, dict[str, dict[str, tuple[bool, str]]]] = {}
        tot = 0
        corr = 0
        for p in prompts:
            fam_d = by_fam.setdefault(p.family, {"tot": 0, "corr": 0})
            for q in p.queries:
                role_d = by_role.setdefault(q.role, {"tot": 0, "corr": 0})
                pred = fn(p.context_text, q.question_text)
                ok = int(pred == q.gold_code)
                tot += 1
                corr += ok
                fam_d["tot"] += 1
                fam_d["corr"] += ok
                role_d["tot"] += 1
                role_d["corr"] += ok
                if p.pair_id is not None and p.pair_role is not None:
                    qk = f"{q.role}_{q.query_id.split('_')[-1]}"
                    cf_pairs.setdefault(p.pair_id, {}).setdefault(p.pair_role, {})[qk] = (bool(ok), pred)

        cf_edit_both = 0
        cf_edit_tot = 0
        cf_unaff_both = 0
        cf_unaff_tot = 0
        for roles in cf_pairs.values():
            if "orig" not in roles or "cf" not in roles:
                continue
            for qk, (ok_o, _) in roles["orig"].items():
                if qk not in roles["cf"]:
                    continue
                ok_c, _ = roles["cf"][qk]
                if qk.startswith("cf_edited_"):
                    cf_edit_tot += 1
                    cf_edit_both += int(ok_o and ok_c)
                elif qk.startswith("cf_unaffected_"):
                    cf_unaff_tot += 1
                    cf_unaff_both += int(ok_o and ok_c)

        res[cname] = {
            "overall_acc": round(corr / max(1, tot), 6),
            "by_family": {f: round(d["corr"] / max(1, d["tot"]), 6) for f, d in sorted(by_fam.items())},
            "by_family_n": {f: d["tot"] for f, d in sorted(by_fam.items())},
            "by_role": {r: round(d["corr"] / max(1, d["tot"]), 6) for r, d in sorted(by_role.items())},
            "by_role_n": {r: d["tot"] for r, d in sorted(by_role.items())},
            "cf_pair_both_exact_acc": round(cf_edit_both / max(1, cf_edit_tot), 6),
            "cf_pair_n_edited": cf_edit_tot,
            "cf_unaffected_both_exact_acc": round(cf_unaff_both / max(1, cf_unaff_tot), 6),
            "cf_pair_n_unaffected": cf_unaff_tot,
            "n_queries": tot,
        }
    return res


def verify_nl_benchmark_integrity(
    prompts: list[NLStatePrompt],
    manifest: dict[str, Any],
    controls: dict[str, Any],
    expected_manifest_sha256: str | None = None,
    expected_n_prompts: int | None = 54,
    expected_n_queries: int | None = 158,
) -> dict[str, Any]:
    """Fail-closed pre-model integrity verification for ORION-E003 prompts, controls, code partitions, and CF pairs."""
    n_prompts = len(prompts)
    n_queries = sum(len(p.queries) for p in prompts)
    if manifest.get("n_prompts") != n_prompts or manifest.get("n_total_queries") != n_queries:
        raise ValueError(
            f"FAIL-CLOSED INTEGRITY ERROR: manifest counts ({manifest.get('n_prompts')}/{manifest.get('n_total_queries')}) "
            f"do not match actual prompts ({n_prompts}/{n_queries})."
        )
    if expected_n_prompts is not None and n_prompts != expected_n_prompts:
        raise ValueError(f"FAIL-CLOSED INTEGRITY ERROR: expected {expected_n_prompts} prompts, got {n_prompts}.")
    if expected_n_queries is not None and n_queries != expected_n_queries:
        raise ValueError(f"FAIL-CLOSED INTEGRITY ERROR: expected {expected_n_queries} queries, got {n_queries}.")
    if expected_manifest_sha256 is not None and manifest.get("sha256") != expected_manifest_sha256:
        raise ValueError(
            f"FAIL-CLOSED MANIFEST MISMATCH: expected sha256={expected_manifest_sha256}, "
            f"got {manifest.get('sha256')}."
        )

    # 1. Exact pairwise-disjoint 100% partition of every 4-digit code appearing in context_text
    for p in prompts:
        ctx_codes = set(CODE_RE.findall(p.context_text))
        for q in p.queries:
            s_gold = {q.gold_code}
            s_stale = set(q.stale_codes)
            s_other = set(q.other_vault_codes)
            if (s_gold & s_stale) or (s_gold & s_other) or (s_stale & s_other):
                raise ValueError(f"FAIL-CLOSED CODE PARTITION OVERLAP in {p.prompt_id}/{q.query_id}")
            if (s_gold | s_stale | s_other) != ctx_codes:
                missing = sorted(ctx_codes - (s_gold | s_stale | s_other))
                extra = sorted((s_gold | s_stale | s_other) - ctx_codes)
                raise ValueError(
                    f"FAIL-CLOSED CODE PARTITION MISMATCH in {p.prompt_id}/{q.query_id}: "
                    f"missing={missing}, extra={extra}"
                )

    # 2. Non-neural control invariants
    if controls["exact_state_ledger_parser"]["overall_acc"] != 1.0:
        raise ValueError("FAIL-CLOSED CONTROL ERROR: exact_state_ledger_parser != 1.0")
    if controls["exact_state_ledger_parser"]["cf_pair_both_exact_acc"] != 1.0:
        raise ValueError("FAIL-CLOSED CONTROL ERROR: exact_state_ledger_parser cf_pair_both_exact_acc != 1.0")
    for role in ("modified", "indirect_2hop"):
        if role in controls["first_write_stale_control"]["by_role"]:
            if controls["first_write_stale_control"]["by_role"][role] != 0.0:
                raise ValueError(f"FAIL-CLOSED CONTROL ERROR: first_write_stale_control nonzero on {role}")
    if controls["first_write_stale_control"]["cf_pair_n_edited"] > 0:
        if controls["first_write_stale_control"]["cf_pair_both_exact_acc"] != 0.0:
            raise ValueError("FAIL-CLOSED CONTROL ERROR: first_write_stale_control nonzero on cf_pair_both_exact_acc")
    for role in ("modified", "unaffected", "cf_edited", "cf_unaffected", "indirect_2hop"):
        if role in controls["last_global_code_control"]["by_role"]:
            if controls["last_global_code_control"]["by_role"][role] != 0.0:
                raise ValueError(f"FAIL-CLOSED CONTROL ERROR: last_global_code_control nonzero on {role}")

    # 3. Counterfactual pair structural integrity (edited & unaffected alignment)
    cf_pairs: dict[str, dict[str, NLStatePrompt]] = {}
    for p in prompts:
        if p.family == "counterfactual_pairs":
            if not p.pair_id or p.pair_role not in ("orig", "cf"):
                raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: invalid pair metadata on {p.prompt_id}")
            cf_pairs.setdefault(p.pair_id, {})[p.pair_role] = p

    verified_cf_pairs = 0
    verified_cf_unaff = 0
    for pid, branches in sorted(cf_pairs.items()):
        if set(branches.keys()) != {"orig", "cf"}:
            raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: incomplete branches for {pid}: {sorted(branches.keys())}")
        po, pc = branches["orig"], branches["cf"]
        if po.edited_vault != pc.edited_vault or po.target_len_tokens != pc.target_len_tokens:
            raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: mismatched metadata for {pid}")
        if len(po.queries) != len(pc.queries) or len(po.queries) != 3:
            raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: expected 3 queries/branch for {pid}")
        for qo, qc in zip(po.queries, pc.queries):
            if qo.role != qc.role or qo.target_vault != qc.target_vault:
                raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: query alignment mismatch in {pid}")
            if qo.role == "cf_edited":
                if qo.gold_code == qc.gold_code:
                    raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: edited gold code unchanged in {pid}")
                if qo.gold_code not in qc.stale_codes:
                    raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: orig code missing from cf stale_codes in {pid}")
            elif qo.role == "cf_unaffected":
                if qo.gold_code != qc.gold_code:
                    raise ValueError(f"FAIL-CLOSED CF PAIR ERROR: unaffected gold code changed in {pid}")
                verified_cf_unaff += 1
        verified_cf_pairs += 1

    return {
        "verified": True,
        "n_prompts": n_prompts,
        "n_queries": n_queries,
        "manifest_sha256": manifest["sha256"],
        "verified_cf_edited_pairs": verified_cf_pairs,
        "verified_cf_unaffected_pairs": verified_cf_unaff,
        "code_partition_all_exact": True,
        "controls_verified": True,
    }
