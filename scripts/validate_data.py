"""Перевірка цілісності KB, тестового набору, сценаріїв і навчальних пар."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve  # noqa: E402
from src.kb import Document, load_documents  # noqa: E402

TYPE_COUNTS = {"factual": 50, "procedural": 45, "multi_section": 20, "out_of_scope": 15, "no_answer": 20}
SPLIT_COUNTS = {"dev": 50, "test": 100}
UNANSWERABLE = {"out_of_scope", "no_answer"}
TOOLS = {"search_knowledge_base", "get_subscriber_info", "check_outage", "create_ticket",
         "escalate_to_operator"}


def _allowed_amounts(node: Any, key: str = "") -> set[int]:
    if isinstance(node, dict):
        return set().union(*(_allowed_amounts(v, k) for k, v in node.items())) if node else set()
    return {int(node)} if key.endswith("_uah") else set()


def check_kb(docs: list[Document], facts: dict[str, Any], kb_dir: Path) -> list[str]:
    errors: list[str] = []
    amounts = _allowed_amounts(facts)
    phones = set(facts["phones"].values())
    tariffs = {t["name"]: t["price_uah"] for t in facts["tariffs"].values()}
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for value in re.findall(r"(\d+)\s*грн", text):
            if int(value) not in amounts:
                errors.append(f"{path.name}: сума {value} грн відсутня в kb_facts.yaml")
        for phone in re.findall(r"0 800 \d{3} \d{3}|\(044\) \d{3}-\d{2}-\d{2}", text):
            if phone not in phones:
                errors.append(f"{path.name}: телефон {phone} відсутній у kb_facts.yaml")
        for line in text.splitlines():
            row = re.match(r"\|\s*([^|]+?)\s*\|.*?\|\s*(\d+) грн/міс\s*\|", line)
            if row and row.group(1) in tariffs and int(row.group(2)) != tariffs[row.group(1)]:
                errors.append(f"{path.name}: ціна тарифу {row.group(1)} суперечить kb_facts.yaml")
            named = [n for n in tariffs if f"«{n}»" in line]
            price = re.findall(r"(?:абонплата|за) (\d+) грн на місяць", line)
            if len(named) == 1 and price and int(price[0]) != tariffs[named[0]]:
                errors.append(f"{path.name}: ціна тарифу {named[0]} = {price[0]} суперечить kb_facts")
    for doc in docs:
        if not (kb_dir / f"{doc.doc_id}.md").exists():
            errors.append(f"doc_id {doc.doc_id} не збігається з назвою файлу")
    return errors


def check_questions(path: Path, section_ids: set[str]) -> list[str]:
    errors: list[str] = []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = {"qid", "question", "type", "gold_sections", "reference_answer", "split"}
    for row in rows:
        qid = row.get("qid", "?")
        if set(row) != fields:
            errors.append(f"{qid}: неправильний набір полів")
            continue
        unknown = set(row["gold_sections"]) - section_ids
        if unknown:
            errors.append(f"{qid}: невідомі секції {sorted(unknown)}")
        if row["type"] in UNANSWERABLE and row["gold_sections"]:
            errors.append(f"{qid}: {row['type']} не повинно мати gold_sections")
        if row["type"] not in UNANSWERABLE and not row["gold_sections"]:
            errors.append(f"{qid}: немає gold_sections")
        if row["type"] == "multi_section" and len(row["gold_sections"]) < 2:
            errors.append(f"{qid}: multi_section з однією секцією")
        if not row["question"].strip() or not row["reference_answer"].strip():
            errors.append(f"{qid}: порожній текст")
    for name, key in (("qid", "qid"), ("питання", "question")):
        dups = [k for k, n in Counter(r.get(key) for r in rows).items() if n > 1]
        if dups:
            errors.append(f"повтори ({name}): {dups}")
    if dict(Counter(r["type"] for r in rows)) != TYPE_COUNTS:
        errors.append(f"розподіл типів: {dict(Counter(r['type'] for r in rows))}")
    if dict(Counter(r["split"] for r in rows)) != SPLIT_COUNTS:
        errors.append(f"розподіл split: {dict(Counter(r['split'] for r in rows))}")
    for qtype, total in TYPE_COUNTS.items():
        dev = sum(r["type"] == qtype and r["split"] == "dev" for r in rows)
        if abs(dev - total / 3) > 1:
            errors.append(f"split не стратифікований для {qtype}: dev={dev} з {total}")
    return errors


def check_dialogs(path: Path) -> list[str]:
    errors: list[str] = []
    dialogs = yaml.safe_load(path.read_text(encoding="utf-8"))
    if len(dialogs) != 12:
        errors.append(f"сценаріїв {len(dialogs)}, очікується 12")
    for d in dialogs:
        name = d.get("id", "?")
        if not d.get("turns") or "checkpoints" not in d:
            errors.append(f"{name}: немає turns або checkpoints")
            continue
        cp = d["checkpoints"]
        for key in ("expected_tools", "optional_tools", "forbidden_tools"):
            if unknown := set(cp.get(key, [])) - TOOLS:
                errors.append(f"{name}: невідомі інструменти {unknown}")
        for pattern in cp.get("must_mention", []) + cp.get("must_not", []):
            try:
                re.compile(pattern)
            except re.error as exc:
                errors.append(f"{name}: некоректний регексп {pattern!r}: {exc}")
    return errors


def check_pairs(path: Path, section_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if set(row) != {"query", "section_id", "split"} or row["split"] not in {"train", "val"}:
            errors.append(f"pairs:{n}: неправильний формат")
        elif row["section_id"] not in section_ids:
            errors.append(f"pairs:{n}: невідома секція {row['section_id']}")
    return errors


def main() -> int:
    cfg = load_config()
    paths = {k: resolve(v) for k, v in cfg["paths"].items()}
    docs = load_documents(paths["kb_dir"])
    sections = [s for d in docs for s in d.sections]
    ids = {s.section_id for s in sections}
    facts = yaml.safe_load(paths["kb_facts"].read_text(encoding="utf-8"))

    errors = check_kb(docs, facts, paths["kb_dir"])
    errors += check_questions(paths["questions"], ids)
    errors += check_dialogs(paths["dialogs"])
    if paths["train_pairs"].exists():
        errors += check_pairs(paths["train_pairs"], ids)

    words = sum(len(f"{s.heading} {s.text}".split()) for s in sections)
    print(f"Документів: {len(docs)}, секцій: {len(sections)}, слів: {words}")
    for error in errors:
        print("ПОМИЛКА:", error)
    print("Помилок:", len(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
