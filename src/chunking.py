"""Розбиття бази знань на чанки: за секціями або фіксованим вікном слів."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.kb import Document, Section


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section_ids: tuple[str, ...]
    headings: tuple[str, ...]
    text: str

    def indexed_text(self, add_title: bool = True) -> str:
        """Текст для індексації; add_title додає заголовки документа й секцій."""
        if not add_title:
            return self.text
        return f"{self.title}. {'; '.join(self.headings)}\n{self.text}"


def _split_long(text: str, max_words: int) -> list[str]:
    """Розрізати довгу секцію по межах речень так, щоб частини були ≤ max_words."""
    if len(text.split()) <= max_words:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        words = sentence.split()
        if not words:
            continue
        if current and size + len(words) > max_words:
            parts.append(" ".join(current))
            current, size = [], 0
        while len(words) > max_words:
            parts.append(" ".join(words[:max_words]))
            words = words[max_words:]
        current.append(" ".join(words))
        size += len(words)
    if current:
        parts.append(" ".join(current))
    return parts


def chunk_by_section(documents: list[Document], max_words: int = 220) -> list[Chunk]:
    chunks = []
    for doc in documents:
        for section in doc.sections:
            parts = _split_long(section.text, max_words)
            for i, part in enumerate(parts):
                suffix = f".{i}" if len(parts) > 1 else ""
                chunks.append(Chunk(section.section_id + suffix, doc.doc_id, doc.title,
                                    (section.section_id,), (section.heading,), part))
    return chunks


def chunk_fixed(documents: list[Document], size: int = 128, overlap: float = 0.15) -> list[Chunk]:
    """Вікно з size слів з перекриттям; не перетинає межі документа.

    Секція зараховується чанку, якщо в нього потрапило щонайменше min(½ секції, ½ size) її слів —
    інакше «хвіст» із кількох слів робив би чанк влучним для чужої секції.
    """
    if size < 2 or not 0 <= overlap < 1:
        raise ValueError("size ≥ 2 і 0 ≤ overlap < 1")
    step = max(1, round(size * (1 - overlap)))
    chunks = []
    for doc in documents:
        words: list[str] = []
        owners: list[Section] = []
        lengths: dict[str, int] = {}
        for section in doc.sections:
            section_words = section.text.split()
            words += section_words
            owners += [section] * len(section_words)
            lengths[section.section_id] = len(section_words)
        start, number = 0, 0
        while True:
            end = min(start + size, len(words))
            counts: dict[Section, int] = {}
            for owner in owners[start:end]:
                counts[owner] = counts.get(owner, 0) + 1
            covered = [s for s, n in counts.items()
                       if n >= min(lengths[s.section_id] / 2, size / 2)]
            if not covered:
                covered = [max(counts, key=counts.__getitem__)]
            chunks.append(Chunk(
                f"{doc.doc_id}@{number}", doc.doc_id, doc.title,
                tuple(s.section_id for s in covered), tuple(s.heading for s in covered),
                " ".join(words[start:end]),
            ))
            if end == len(words):
                break
            start += step
            number += 1
    return chunks


def make_chunks(documents: list[Document], strategy: str = "section", max_words: int = 220,
                fixed_size: int = 128, overlap: float = 0.15) -> list[Chunk]:
    if strategy == "section":
        return chunk_by_section(documents, max_words)
    if strategy == "fixed":
        return chunk_fixed(documents, fixed_size, overlap)
    raise ValueError(f"Невідома стратегія чанкінгу: {strategy}")
