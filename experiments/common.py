"""Спільне для експериментів: дані, шляхи, розділи summary.md, найкраща конфігурація."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.chunking import Chunk
from src.config import load_config, resolve, seed_everything, setup_logging
from src.retrieval import Retriever, build_retriever

SECTION_ORDER = ("e1", "e2", "e3", "e4", "e5")
ANSWERABLE = ("factual", "procedural", "multi_section")


def init() -> dict[str, Any]:
    cfg = load_config()
    setup_logging(cfg)
    seed_everything(cfg["seed"])
    return cfg


def results_dir(cfg: dict[str, Any]) -> Path:
    path = resolve(cfg["paths"]["results_dir"])
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def load_questions(cfg: dict[str, Any], split: str | None = None,
                   answerable_only: bool = False) -> list[dict[str, Any]]:
    lines = resolve(cfg["paths"]["questions"]).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r for r in rows if (split is None or r["split"] == split)
            and (not answerable_only or r["type"] in ANSWERABLE)]


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "—" if pd.isna(value) else f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def write_section(cfg: dict[str, Any], name: str, text: str, started: float) -> None:
    """Зберегти розділ експерименту та перезібрати results/summary.md."""
    parts = results_dir(cfg) / "summary_parts"
    parts.mkdir(exist_ok=True)
    stamp = f"*Згенеровано {datetime.now():%Y-%m-%d %H:%M}, час виконання {time.time() - started:.0f} с.*"
    (parts / f"{name}.md").write_text(f"{text.strip()}\n\n{stamp}\n", encoding="utf-8")
    build_summary(cfg)


def build_summary(cfg: dict[str, Any], preamble: str | None = None) -> Path:
    out = results_dir(cfg) / "summary.md"
    parts = results_dir(cfg) / "summary_parts"
    head = parts / "environment.md"
    if preamble is not None:
        parts.mkdir(exist_ok=True)
        head.write_text(preamble, encoding="utf-8")
    chunks = ["# Підсумок експериментів NetLine RAG-агента\n"]
    if head.exists():
        chunks.append(head.read_text(encoding="utf-8"))
    chunks += [(parts / f"{n}.md").read_text(encoding="utf-8")
               for n in SECTION_ORDER if (parts / f"{n}.md").exists()]
    out.write_text("\n".join(chunks), encoding="utf-8")
    return out


DEFAULT_BEST = {"mode": "hybrid_rerank", "dense_model": None, "stem_prefix": None,
                "weight_dense": None}


def load_best(cfg: dict[str, Any]) -> dict[str, Any]:
    """Найкраща конфігурація пошуку з E1 (результат підбору на dev)."""
    path = results_dir(cfg) / "best_retriever.json"
    if path.exists():
        return {**DEFAULT_BEST, **json.loads(path.read_text(encoding="utf-8"))}
    return dict(DEFAULT_BEST)


def best_retriever(cfg: dict[str, Any], chunks: Sequence[Chunk] | None = None) -> Retriever:
    best = load_best(cfg)
    if best["stem_prefix"] is not None:
        cfg["bm25"]["stem_prefix"] = best["stem_prefix"]
    if best["weight_dense"] is not None:
        cfg["hybrid"]["weight_dense"] = best["weight_dense"]
    return build_retriever(best["mode"], cfg, chunks=list(chunks) if chunks else None,
                           dense_model=best["dense_model"], finetuned=False)
