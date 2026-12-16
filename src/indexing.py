"""Побудова та кешування індексів: ембедінги + FAISS, BM25."""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunking import Chunk, make_chunks
from src.config import load_config, resolve
from src.kb import load_documents
from src.text_utils import tokenize

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)


def model_path(name: str) -> str:
    """Локальний каталог (донавчена модель) або назва моделі на HuggingFace."""
    local = resolve(name)
    return str(local) if local.is_dir() else name


@lru_cache(maxsize=8)
def load_embedder(name: str) -> "SentenceTransformer":
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Завантаження ембедінг-моделі %s (%s)", name, device)
    return SentenceTransformer(model_path(name), device=device)


def prefixes(cfg: dict[str, Any], model_name: str) -> tuple[str, str]:
    """(query_prefix, passage_prefix) моделі з конфігу."""
    models = cfg["embeddings"]["models"]
    if model_name not in models:
        raise KeyError(f"Модель {model_name} не описана в embeddings.models у config.yaml")
    return models[model_name]["query_prefix"], models[model_name]["passage_prefix"]


def encode(model_name: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Нормалізовані вектори float32 (скалярний добуток = косинус)."""
    vectors = load_embedder(model_name).encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


def _fingerprint(model_name: str) -> str:
    """Для локальної моделі — розміри й час зміни файлів, щоб перенавчання скидало кеш."""
    local = resolve(model_name)
    if not local.is_dir():
        return model_name
    stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(local.rglob("*")) if p.is_file()]
    return f"{model_name}:{stats}"


def corpus_embeddings(cfg: dict[str, Any], model_name: str, texts: list[str]) -> np.ndarray:
    """Ембедінги корпусу з дисковим кешем (ключ = модель + тексти чанків з префіксом)."""
    _, passage_prefix = prefixes(cfg, model_name)
    prefixed = [passage_prefix + t for t in texts]
    key = hashlib.sha256(
        json.dumps([_fingerprint(model_name), prefixed], ensure_ascii=False).encode()
    ).hexdigest()[:24]
    path = resolve(cfg["embeddings"]["cache_dir"]) / f"{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = encode(model_name, prefixed, cfg["embeddings"]["batch_size"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


class NumpyFlatIP:
    """Заміна faiss.IndexFlatIP (той самий точний пошук), якщо faiss не завантажується."""

    def __init__(self, dim: int) -> None:
        self.d = dim
        self.vectors = np.empty((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return len(self.vectors)

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.vstack([self.vectors, np.asarray(vectors, dtype="float32")])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(queries, dtype="float32") @ self.vectors.T
        ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids


def build_faiss(vectors: np.ndarray):
    try:
        import faiss
    except ImportError as exc:
        log.warning("faiss недоступний (%s) — використовується точний пошук на numpy", exc)
        index = NumpyFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_bm25(texts: list[str], stem_prefix: int, k1: float = 1.5, b: float = 0.75) -> BM25Okapi:
    return BM25Okapi([tokenize(t, stem_prefix) for t in texts], k1=k1, b=b)


def load_chunks(cfg: dict[str, Any] | None = None, **overrides: Any) -> list[Chunk]:
    """Чанки бази знань за параметрами chunking з конфігу (overrides мають пріоритет)."""
    cfg = cfg or load_config()
    params = {k: v for k, v in cfg["chunking"].items() if k != "add_title"}
    params.update(overrides)
    return make_chunks(load_documents(resolve(cfg["paths"]["kb_dir"])), **params)
