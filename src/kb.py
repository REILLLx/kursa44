"""Парсинг бази знань: .md-документи → секції з id та метаданими."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_SECTION = re.compile(r"^##\s+\[([^\]]+)\]\s*(.*)$")


@dataclass(frozen=True)
class Section:
    section_id: str
    doc_id: str
    doc_title: str
    category: str
    heading: str
    text: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    category: str
    sections: tuple[Section, ...]


def parse_document(raw: str, source: str = "<string>") -> Document:
    """Розібрати один документ; ValueError, якщо формат порушено."""
    raw = raw.lstrip("﻿").replace("\r\n", "\n")
    match = _FRONTMATTER.match(raw)
    if not match:
        raise ValueError(f"{source}: немає frontmatter")
    meta = yaml.safe_load(match.group(1)) or {}
    for key in ("doc_id", "title", "category"):
        if not meta.get(key):
            raise ValueError(f"{source}: у frontmatter немає поля {key}")

    chunks: list[tuple[str, str, list[str]]] = []
    for line in raw[match.end():].split("\n"):
        header = _SECTION.match(line)
        if header:
            chunks.append((header.group(1), header.group(2).strip(), []))
        elif line.startswith("## "):
            raise ValueError(f"{source}: секція без [section_id]: {line}")
        elif chunks:
            chunks[-1][2].append(line)

    sections = []
    for section_id, heading, lines in chunks:
        if not section_id.startswith(f"{meta['doc_id']}#"):
            raise ValueError(f"{source}: section_id {section_id} не відповідає doc_id")
        text = "\n".join(lines).strip()
        if not text:
            raise ValueError(f"{source}: порожня секція {section_id}")
        sections.append(
            Section(section_id, meta["doc_id"], meta["title"], meta["category"], heading, text)
        )
    if not sections:
        raise ValueError(f"{source}: документ без секцій")
    return Document(meta["doc_id"], meta["title"], meta["category"], tuple(sections))


def load_documents(kb_dir: str | Path) -> list[Document]:
    """Прочитати всі .md з каталогу (у стабільному порядку) і перевірити унікальність id."""
    documents = [
        parse_document(p.read_text(encoding="utf-8"), p.name)
        for p in sorted(Path(kb_dir).glob("*.md"))
    ]
    if not documents:
        raise ValueError(f"База знань порожня: {kb_dir}")
    seen: set[str] = set()
    for section in (s for d in documents for s in d.sections):
        if section.section_id in seen:
            raise ValueError(f"Повторний section_id: {section.section_id}")
        seen.add(section.section_id)
    return documents


def load_sections(kb_dir: str | Path) -> list[Section]:
    return [s for d in load_documents(kb_dir) for s in d.sections]
