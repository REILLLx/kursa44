"""BM25, Dense, Hybrid (RRF) та Reranker зі спільним інтерфейсом retrieve(query, k)."""
from __future__ import annotations

import argparse
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src import indexing
from src.chunking import Chunk
from src.config import load_config, resolve, setup_logging
from src.text_utils import tokenize

log = logging.getLogger(__name__)

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int
    source_method: str


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def _ranked(chunks: list[Chunk], scored: list[tuple[int, float]], method: str) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunks[i], float(s), rank, method) for rank, (i, s) in enumerate(scored, 1)]


class Retriever(ABC):
    name: str = "base"

    @abstractmethod
    def retrieve_timed(self, query: str, k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
        """Топ-k чанків і час кожного етапу в мс."""

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.retrieve_timed(query, k)[0]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, chunks: list[Chunk], stem_prefix: int = 5, add_title: bool = True,
                 k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.stem_prefix = stem_prefix
        self.index = indexing.build_bm25([c.indexed_text(add_title) for c in chunks], stem_prefix, k1, b)

    def retrieve_timed(self, query: str, k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
        start = time.perf_counter()
        scores = self.index.get_scores(tokenize(query, self.stem_prefix))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        result = _ranked(self.chunks, [(i, scores[i]) for i in order], self.name)
        return result, {"bm25": _ms(start)}


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, chunks: list[Chunk], model_name: str, cfg: dict[str, Any] | None = None,
                 add_title: bool = True) -> None:
        cfg = cfg or load_config()
        self.chunks = chunks
        self.model_name = model_name
        self.query_prefix, _ = indexing.prefixes(cfg, model_name)
        indexing.load_embedder(model_name)
        vectors = indexing.corpus_embeddings(cfg, model_name, [c.indexed_text(add_title) for c in chunks])
        self.index = indexing.build_faiss(vectors)

    def retrieve_timed(self, query: str, k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
        start = time.perf_counter()
        vector = indexing.encode(self.model_name, [self.query_prefix + query])
        embed_ms = _ms(start)
        start = time.perf_counter()
        scores, ids = self.index.search(vector, min(k, len(self.chunks)))
        result = _ranked(self.chunks, list(zip(ids[0], scores[0])), self.name)
        return result, {"embed_query": embed_ms, "faiss": _ms(start)}


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion: score = Σ weight / (rrf_k + rank)."""

    name = "hybrid"

    def __init__(self, bm25: Retriever, dense: Retriever, rrf_k: int = 60, candidates: int = 20,
                 weight_bm25: float = 1.0, weight_dense: float = 1.0) -> None:
        self.parts = ((bm25, weight_bm25), (dense, weight_dense))
        self.rrf_k = rrf_k
        self.candidates = candidates

    def retrieve_timed(self, query: str, k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
        fused: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        timings: dict[str, float] = {}
        for retriever, weight in self.parts:
            found, part_timings = retriever.retrieve_timed(query, self.candidates)
            timings.update(part_timings)
            for item in found:
                cid = item.chunk.chunk_id
                chunks[cid] = item.chunk
                fused[cid] = fused.get(cid, 0.0) + weight / (self.rrf_k + item.rank)
        start = time.perf_counter()
        top = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        result = [RetrievedChunk(chunks[cid], score, rank, self.name)
                  for rank, (cid, score) in enumerate(top, 1)]
        timings["fusion"] = _ms(start)
        return result, timings


@lru_cache(maxsize=2)
def load_reranker(name: str, max_length: int = 512):
    import torch
    from sentence_transformers import CrossEncoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Завантаження reranker %s (%s)", name, device)
    return CrossEncoder(name, max_length=max_length, device=device)


class RerankRetriever(Retriever):
    """Переранжування кандидатів базового retriever'а cross-encoder'ом."""

    name = "hybrid_rerank"

    def __init__(self, base: Retriever, reranker_model: str, n_candidates: int = 20,
                 max_length: int = 512, add_title: bool = True) -> None:
        self.base = base
        self.model = load_reranker(reranker_model, max_length)
        self.n_candidates = n_candidates
        self.add_title = add_title

    def retrieve_timed(self, query: str, k: int) -> tuple[list[RetrievedChunk], dict[str, float]]:
        candidates, timings = self.base.retrieve_timed(query, self.n_candidates)
        start = time.perf_counter()
        scores = self.model.predict(
            [(query, c.chunk.indexed_text(self.add_title)) for c in candidates],
            show_progress_bar=False,
        )
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:k]
        result = [RetrievedChunk(candidates[i].chunk, float(scores[i]), rank, self.name)
                  for rank, i in enumerate(order, 1)]
        timings["rerank"] = _ms(start)
        return result, timings


def dense_model_name(cfg: dict[str, Any], finetuned: bool) -> str:
    """Модель для dense-пошуку: донавчена (якщо є) або базова."""
    if finetuned:
        if resolve(cfg["paths"]["finetuned_model"]).is_dir():
            return cfg["paths"]["finetuned_model"]
        log.warning("Донавченої моделі ще немає — використовується %s", cfg["embeddings"]["default"])
    return cfg["embeddings"]["default"]


def build_retriever(mode: str, cfg: dict[str, Any] | None = None, *, chunks: list[Chunk] | None = None,
                    dense_model: str | None = None, finetuned: bool | None = None,
                    add_title: bool | None = None) -> Retriever:
    """Зібрати retriever за назвою режиму з параметрами з конфігу."""
    cfg = cfg or load_config()
    chunks = chunks if chunks is not None else indexing.load_chunks(cfg)
    add_title = cfg["chunking"]["add_title"] if add_title is None else add_title
    finetuned = cfg["agent"]["finetuned_embeddings"] if finetuned is None else finetuned
    dense_model = dense_model or dense_model_name(cfg, finetuned)

    def bm25() -> BM25Retriever:
        params = cfg["bm25"]
        return BM25Retriever(chunks, params["stem_prefix"], add_title, params["k1"], params["b"])

    def hybrid() -> HybridRetriever:
        params = cfg["hybrid"]
        return HybridRetriever(bm25(), DenseRetriever(chunks, dense_model, cfg, add_title),
                               params["rrf_k"], params["candidates"],
                               params["weight_bm25"], params["weight_dense"])

    if mode == "bm25":
        return bm25()
    if mode == "dense":
        return DenseRetriever(chunks, dense_model, cfg, add_title)
    if mode == "hybrid":
        return hybrid()
    if mode == "hybrid_rerank":
        params = cfg["reranker"]
        return RerankRetriever(hybrid(), params["model"], params["n_candidates"],
                               params["max_length"], add_title)
    raise ValueError(f"Невідомий режим пошуку: {mode} (доступні: {', '.join(MODES)})")


def main() -> None:
    cfg = load_config()
    setup_logging(cfg)
    parser = argparse.ArgumentParser(description="Пошук по базі знань NetLine")
    parser.add_argument("query")
    parser.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    parser.add_argument("-k", type=int, default=cfg["retrieval"]["k"])
    args = parser.parse_args()
    results, timings = build_retriever(args.mode, cfg).retrieve_timed(args.query, args.k)
    print(f"Запит: {args.query} [{args.mode}]")
    for item in results:
        print(f"{item.rank}. {item.score:.4f}  [{', '.join(item.chunk.section_ids)}] "
              f"{item.chunk.title} — {'; '.join(item.chunk.headings)}")
    print("Час, мс:", ", ".join(f"{k}={v:.0f}" for k, v in timings.items()))


if __name__ == "__main__":
    main()
