"""Однокрокова RAG-відповідь: retrieve → generate з цитуванням (для експериментів)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from src import prompts
from src.llm import LLMClient
from src.retrieval import RetrievedChunk, Retriever

_SECTION_REF = re.compile(r"\b[a-z0-9_]+#s\d+\b")


@dataclass
class RagResult:
    answer: str
    status: str
    used_chunks: list[RetrievedChunk] = field(default_factory=list)
    cited_sections: list[str] = field(default_factory=list)
    refused: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    cached: bool = False


def extract_citations(text: str) -> list[str]:
    """Усі section_id з квадратних дужок (також «[a#s1, b#s2]»), без повторів."""
    refs = [r for group in re.findall(r"\[([^\]]*)\]", text) for r in _SECTION_REF.findall(group)]
    return list(dict.fromkeys(refs))


def format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"{''.join(f'[{sid}]' for sid in c.chunk.section_ids)} "
        f"{c.chunk.title} — {'; '.join(c.chunk.headings)}\n{c.chunk.text}"
        for c in chunks
    )


def parse_answer(text: str) -> tuple[str, str]:
    """(answer, status) з JSON-відповіді; якщо JSON зіпсований — увесь текст як відповідь."""
    try:
        data = json.loads(text)
        status = data["status"]
        if status not in prompts.ANSWER_SCHEMA["properties"]["status"]["enum"]:
            status = "answered"
        return str(data["answer"]), status
    except (json.JSONDecodeError, KeyError, TypeError):
        return text, "answered"


def rag_answer(question: str, history: list[dict[str, str]] | None = None,
               retriever: Retriever | None = None, k: int = 5, mode: str = "rag", *,
               llm: LLMClient | None = None, temperature: float | None = None,
               seed: int | None = None, use_cache: bool = True) -> RagResult:
    """mode="no_rag" — baseline без контексту; mode="rag" — з k чанків retriever'а."""
    llm = llm or LLMClient()
    chunks: list[RetrievedChunk] = []
    timings: dict[str, float] = {}
    if mode == "no_rag":
        system, user = prompts.SYSTEM_NO_RAG, question
    elif mode == "rag":
        if retriever is None:
            raise ValueError("Для mode='rag' потрібен retriever")
        chunks, timings = retriever.retrieve_timed(question, k)
        system = prompts.SYSTEM_RAG
        user = prompts.RAG_USER.format(context=format_context(chunks), question=question)
    else:
        raise ValueError(f"Невідомий режим: {mode}")

    messages = [*(history or []), {"role": "user", "content": user}]
    result = llm.generate(messages, system=system, temperature=temperature, seed=seed,
                          response_schema=prompts.ANSWER_SCHEMA, use_cache=use_cache)
    answer, status = parse_answer(result.text)
    timings["llm"] = result.latency_ms
    return RagResult(answer, status, chunks, extract_citations(answer), status != "answered",
                     timings, result.usage, result.cached)
