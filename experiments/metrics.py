"""Метрики пошуку та узгодженості оцінок."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence

Ranked = Sequence[Sequence[str]]


def recall_at_k(ranked: Ranked, gold: Iterable[str], k: int, multi: bool = False) -> float:
    """multi=True — частка знайдених gold-секцій; інакше 1, якщо знайдена хоч одна."""
    gold = set(gold)
    found = gold & {sid for chunk in ranked[:k] for sid in chunk}
    return len(found) / len(gold) if multi else float(bool(found))


def mrr_at_k(ranked: Ranked, gold: Iterable[str], k: int = 10) -> float:
    gold = set(gold)
    for rank, chunk in enumerate(ranked[:k], 1):
        if gold & set(chunk):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Ranked, gold: Iterable[str], k: int = 10, multi: bool = False) -> float:
    """Бінарна релевантність. Виграш дає лише чанк з ще не знайденою gold-секцією,
    тому кілька частин однієї секції не завищують оцінку."""
    gold = set(gold)
    relevant = len(gold) if multi else 1
    seen: set[str] = set()
    dcg, hits = 0.0, 0
    for rank, chunk in enumerate(ranked[:k], 1):
        new = (gold & set(chunk)) - seen
        if new and hits < relevant:
            seen |= new
            hits += 1
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(relevant, k) + 1))
    return dcg / ideal


def retrieval_scores(ranked: Ranked, gold: Iterable[str], multi: bool,
                     ks: Sequence[int] = (1, 3, 5, 10)) -> dict[str, float]:
    scores = {f"recall@{k}": recall_at_k(ranked, gold, k, multi) for k in ks}
    scores["mrr@10"] = mrr_at_k(ranked, gold, 10)
    scores["ndcg@10"] = ndcg_at_k(ranked, gold, 10, multi)
    return scores


ANSWERABLE_TYPES = frozenset({"factual", "procedural", "multi_section"})


def correctness_scores(qtype: str, judge_correctness: int, refused: int) -> tuple[int, int]:
    """(correctness, fully_correct). Відмова на питання, відповідь на яке є в базі, — це 0,
    навіть якщо суддя поставив вищу оцінку."""
    score = 0 if qtype in ANSWERABLE_TYPES and refused == 1 else int(judge_correctness)
    return score, int(score == 2)


def accuracy(a: Sequence[object], b: Sequence[object]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Потрібні дві непорожні послідовності однакової довжини")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence[object], b: Sequence[object]) -> float:
    """κ Коена; 1.0, якщо обидва оцінювачі всюди поставили одну й ту саму мітку."""
    observed = accuracy(a, b)
    count_a, count_b, n = Counter(a), Counter(b), len(a)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
