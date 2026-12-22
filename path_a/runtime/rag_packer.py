"""Anisotropy-Debiased QKP RAG Context Packer (`path_a/runtime/rag_packer.py`).

Integrates **`axyndra-opt v0.4.0`** `pack_rag_context` directly with offline cached embeddings
(`BAAI/bge-small-en-v1.5` via `sentence_transformers`, `local_files_only=True`) and clean
deterministic TF-IDF fallback when the embedding model cache is absent.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

try:
    from axyndra_opt import pack_rag_context as _axyndra_pack_rag_context
    HAS_AXYNDRA_OPT = True
except Exception:
    _axyndra_pack_rag_context = None
    HAS_AXYNDRA_OPT = False


_EMBEDDER_CACHE: dict[str, Any] = {}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class PackedRAGContext:
    packed_text: str
    selected_indices: list[int]
    selected_ids: list[str]
    selected_texts: list[str]
    total_tokens: int
    token_budget: int
    token_utilization: float
    relevance_sum: float
    redundancy_sum: float
    net_utility: float
    anisotropy_debiasing: bool
    embedder_used: str
    engine: str
    wall_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, str):
        return chunk
    if isinstance(chunk, dict):
        return str(chunk.get("text", chunk.get("page_content", chunk.get("content", ""))))
    if hasattr(chunk, "page_content"):
        return str(getattr(chunk, "page_content"))
    if hasattr(chunk, "text"):
        return str(getattr(chunk, "text"))
    return str(chunk)


def _chunk_id(chunk: Any, idx: int) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("id", chunk.get("title", f"chunk_{idx}")))
    return f"chunk_{idx}"


def _load_bge_small_offline() -> Any | None:
    key = "BAAI/bge-small-en-v1.5"
    if key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[key]
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(key, device="cpu", local_files_only=True)
        _EMBEDDER_CACHE[key] = model
        return model
    except Exception:
        _EMBEDDER_CACHE[key] = None
        return None


def _tfidf_embeddings(texts: Sequence[str]) -> np.ndarray:
    """Zero-network deterministic L2-normalized TF-IDF matrix fallback."""
    tokenized = [_TOKEN_RE.findall(t.lower()) for t in texts]
    vocab: dict[str, int] = {}
    df: Counter[str] = Counter()
    for toks in tokenized:
        seen = set(toks)
        for tok in seen:
            df[tok] += 1
            if tok not in vocab:
                vocab[tok] = len(vocab)
    if not vocab:
        return np.zeros((len(texts), 1), dtype=np.float32)

    n_docs = float(len(texts))
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        if not toks:
            continue
        tf = Counter(toks)
        for tok, cnt in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            mat[i, vocab[tok]] = (1.0 + math.log(cnt)) * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return mat / norms


def compute_query_and_chunk_embeddings(
    query: str,
    texts: Sequence[str],
    *,
    prefer_bge: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return `(chunk_embeddings, cosine_scores, embedder_name)`."""
    if prefer_bge:
        bge = _load_bge_small_offline()
        if bge is not None:
            all_emb = bge.encode(
                [query] + list(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_emb = np.asarray(all_emb, dtype=np.float32)
            q_emb = all_emb[0]
            c_emb = all_emb[1:]
            scores = np.clip(c_emb @ q_emb, -1.0, 1.0)
            return c_emb, scores, "BAAI/bge-small-en-v1.5"

    all_emb = _tfidf_embeddings([query] + list(texts))
    q_emb = all_emb[0]
    c_emb = all_emb[1:]
    scores = np.clip(c_emb @ q_emb, -1.0, 1.0)
    return c_emb, scores, "tfidf_fallback"


def _simple_greedy_pack(
    texts: Sequence[str],
    ids: Sequence[str],
    scores: np.ndarray,
    token_budget: int,
    token_counter: Callable[[str], int],
) -> PackedRAGContext:
    """Fallback relevance-greedy packer if `axyndra_opt` is unavailable."""
    t0 = time.perf_counter()
    order = np.argsort(-scores).tolist()
    sel_idx: list[int] = []
    tot_tok = 0
    for idx in order:
        nt = token_counter(texts[idx])
        if tot_tok + nt <= token_budget:
            sel_idx.append(idx)
            tot_tok += nt
    sel_texts = [texts[i] for i in sel_idx]
    sel_ids = [ids[i] for i in sel_idx]
    rel_sum = float(sum(float(scores[i]) for i in sel_idx))
    return PackedRAGContext(
        packed_text="\n\n".join(sel_texts),
        selected_indices=sel_idx,
        selected_ids=sel_ids,
        selected_texts=sel_texts,
        total_tokens=tot_tok,
        token_budget=token_budget,
        token_utilization=tot_tok / max(1, token_budget),
        relevance_sum=rel_sum,
        redundancy_sum=0.0,
        net_utility=rel_sum,
        anisotropy_debiasing=False,
        embedder_used="fallback",
        engine="greedy_fallback",
        wall_s=round(time.perf_counter() - t0, 5),
    )


def pack_context_chunks(
    query: str,
    chunks: Sequence[Any],
    *,
    token_budget: int = 2048,
    diversity_weight: float = 0.5,
    anisotropy_debiasing: bool = True,
    prefer_bge: bool = True,
    token_counter: Callable[[str], int] | None = None,
    scores: Sequence[float] | np.ndarray | None = None,
    embeddings: np.ndarray | None = None,
    device: str = "cpu",
    seed: int = 2026,
    preserve_order: str = "relevance",
    separator: str = "\n\n",
) -> PackedRAGContext:
    """Pack retrieved RAG candidate chunks into `token_budget` using `axyndra-opt v0.4.0` QKP."""
    t0 = time.perf_counter()
    if not chunks or token_budget <= 0:
        return PackedRAGContext(
            packed_text="",
            selected_indices=[],
            selected_ids=[],
            selected_texts=[],
            total_tokens=0,
            token_budget=max(0, int(token_budget)),
            token_utilization=0.0,
            relevance_sum=0.0,
            redundancy_sum=0.0,
            net_utility=0.0,
            anisotropy_debiasing=anisotropy_debiasing,
            embedder_used="none",
            engine="empty",
            wall_s=round(time.perf_counter() - t0, 5),
        )

    texts = [_chunk_text(c) for c in chunks]
    ids = [_chunk_id(c, i) for i, c in enumerate(chunks)]
    tok_fn = token_counter if token_counter is not None else (lambda s: max(1, int(round(len(s.split()) * 1.33))))

    if embeddings is not None and scores is not None:
        c_emb = np.asarray(embeddings, dtype=np.float32)
        c_scores = np.asarray(scores, dtype=np.float32)
        emb_name = "provided"
    elif embeddings is not None:
        c_emb = np.asarray(embeddings, dtype=np.float32)
        _, c_scores, emb_name = compute_query_and_chunk_embeddings(query, texts, prefer_bge=prefer_bge)
        emb_name = f"provided+{emb_name}"
    else:
        c_emb, c_scores, emb_name = compute_query_and_chunk_embeddings(query, texts, prefer_bge=prefer_bge)
        if scores is not None:
            c_scores = np.asarray(scores, dtype=np.float32)

    if not HAS_AXYNDRA_OPT or _axyndra_pack_rag_context is None:
        res = _simple_greedy_pack(texts, ids, c_scores, int(token_budget), tok_fn)
        res.embedder_used = emb_name
        return res

    token_counts = [max(1, int(tok_fn(t))) for t in texts]
    res = _axyndra_pack_rag_context(
        chunks,
        token_budget=int(token_budget),
        diversity_weight=float(diversity_weight),
        anisotropy_debiasing=bool(anisotropy_debiasing),
        scores=c_scores,
        embeddings=c_emb,
        token_counts=token_counts,
        preserve_order=preserve_order,
        device=device,
        seed=seed,
    )
    packed_texts = list(res.selected_texts)
    return PackedRAGContext(
        packed_text=separator.join(packed_texts),
        selected_indices=list(res.selected_indices),
        selected_ids=[ids[i] for i in res.selected_indices],
        selected_texts=packed_texts,
        total_tokens=int(res.total_tokens),
        token_budget=int(res.token_budget),
        token_utilization=float(res.token_utilization),
        relevance_sum=float(res.relevance_sum),
        redundancy_sum=float(res.redundancy_sum),
        net_utility=float(res.net_utility),
        anisotropy_debiasing=bool(anisotropy_debiasing),
        embedder_used=emb_name,
        engine=str(res.engine),
        wall_s=round(time.perf_counter() - t0, 5),
        metadata=dict(res.metadata or {}),
    )
