"""Діалоговий агент: історія, function calling, режими пошуку."""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from src import prompts
from src.config import load_config, resolve
from src.db import AppDB, BillingDB
from src.llm import LLMClient
from src.retrieval import MODES, RetrievedChunk, Retriever, build_retriever
from src.tools import TOOL_DECLARATIONS, ToolBox

AGENT_MODES = ("no_rag", *MODES)
log = logging.getLogger(__name__)

_TICKET_CLAIM = re.compile(
    r"заявк\w*[^.?!\n]{0,60}?(?<!не )\b(?:створено|оформлено|зареєстровано|прийнято)\b"
    r"|\b(?<!не )(?:створив|створила|оформив|оформила|зареєстрував|зареєструвала)\b[^.?!\n]{0,30}?заявк"
    r"|\b(?<!не )(?:створено|оформлено|зареєстровано)\b[^.?!\n]{0,30}?заявк",
    re.IGNORECASE)
_TICKET_CORRECTION = ("[Службове повідомлення, не від клієнта] Ти повідомив про створену заявку, але "
                      "інструмент create_ticket не викликався, тож заявки не існує. Якщо клієнт просить "
                      "майстра і відомий номер договору — виклич create_ticket зараз і назви ticket_id з "
                      "результату. Інакше не стверджуй, що заявку створено.")
_FALLBACK_TICKET = ("Не вдалося оформити заявку автоматично. Передайте, будь ласка, звернення оператору: "
                    "0 800 000 512.")


def claims_ticket(text: str) -> bool:
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        conditional = sentence.endswith("?") or re.search(r"\b(?:щоб|якщо)\b", sentence, re.IGNORECASE)
        if not conditional and _TICKET_CLAIM.search(sentence):
            return True
    return False


@dataclass
class AgentReply:
    text: str
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})


@dataclass
class _Session:
    toolbox: ToolBox
    turns: list[list[dict[str, Any]]] = field(default_factory=list)
    has_ticket: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SupportAgent:
    def __init__(self, retriever_config: dict[str, Any] | None = None, mode: str | None = None, *,
                 finetuned: bool | None = None, llm: LLMClient | None = None,
                 db: BillingDB | None = None) -> None:
        self.cfg = retriever_config or load_config()
        agent_cfg = self.cfg["agent"]
        self.mode = mode or agent_cfg["default_mode"]
        self._check_mode(self.mode)
        self.finetuned = agent_cfg["finetuned_embeddings"] if finetuned is None else finetuned
        self.llm = llm or LLMClient(self.cfg, cache_enabled=False)
        self.db = db or BillingDB(resolve(self.cfg["paths"]["mock_db"]))
        self.app_db = (AppDB(resolve(self.cfg["paths"]["results_dir"]) / "app.sqlite")
                       if agent_cfg["persist_history"] else None)
        self.sessions: dict[str, _Session] = {}
        self._retrievers: dict[tuple[str, bool], Retriever] = {}
        self._retriever_lock = threading.Lock()

    @staticmethod
    def _check_mode(mode: str) -> None:
        if mode not in AGENT_MODES:
            raise ValueError(f"Невідомий режим {mode}; доступні: {', '.join(AGENT_MODES)}")

    def retriever(self, mode: str, finetuned: bool) -> Retriever | None:
        """Retriever для режиму (будується один раз)."""
        if mode == "no_rag":
            return None
        with self._retriever_lock:
            if (mode, finetuned) not in self._retrievers:
                self._retrievers[(mode, finetuned)] = build_retriever(mode, self.cfg, finetuned=finetuned)
            return self._retrievers[(mode, finetuned)]

    def _session(self, session_id: str) -> _Session:
        if session_id not in self.sessions:
            session = _Session(ToolBox(self.db, None, self.cfg["retrieval"]["k"]))
            if self.app_db:
                stored = self.app_db.load_history(session_id, self.cfg["agent"]["history_size"])
                session.turns = [stored] if stored else []
            self.sessions[session_id] = session
        return self.sessions[session_id]

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
        if self.app_db:
            self.app_db.clear_history(session_id)

    async def chat(self, session_id: str, user_message: str, *, mode: str | None = None,
                   finetuned: bool | None = None) -> AgentReply:
        mode = mode or self.mode
        self._check_mode(mode)
        finetuned = self.finetuned if finetuned is None else finetuned
        session = self._session(session_id)
        async with session.lock:
            return await asyncio.to_thread(self._turn, session, session_id, user_message, mode, finetuned)

    def _turn(self, session: _Session, session_id: str, user_message: str, mode: str,
              finetuned: bool) -> AgentReply:
        started = time.perf_counter()
        reply = AgentReply("")
        session.toolbox.retriever = self.retriever(mode, finetuned)
        no_rag = mode == "no_rag"
        system = prompts.AGENT_NO_RAG if no_rag else prompts.AGENT_SYSTEM
        tools = [t for t in TOOL_DECLARATIONS if not (no_rag and t["name"] == "search_knowledge_base")]
        history = [m for turn in session.turns for m in turn]
        messages: list[dict[str, Any]] = [*history, {"role": "user", "content": user_message}]
        user_texts = [m["content"] for m in messages if m["role"] == "user"]
        turn_start = len(history)
        corrected = False
        max_steps = self.cfg["agent"]["max_tool_steps"]

        llm_ms = 0.0
        step = 0
        while True:
            result = self.llm.generate(messages, system=system,
                                       tools=tools if step < max_steps else None)
            llm_ms += result.latency_ms
            for key in reply.usage:
                reply.usage[key] += result.usage[key]
            if not result.tool_calls or step >= max_steps:
                if not corrected and not session.has_ticket and claims_ticket(result.text):
                    log.warning("Агент заявив про заявку без виклику create_ticket — виправляємо")
                    corrected = True
                    messages += [{"role": "model", "content": result.text},
                                 {"role": "user", "content": _TICKET_CORRECTION}]
                    continue
                break
            step += 1
            messages.append({"role": "model", "raw": result.content})
            responses = []
            for call in result.tool_calls:
                output, chunks, timings = session.toolbox.execute(call.name, call.args, user_texts)
                reply.retrieved += chunks
                for key, value in timings.items():
                    reply.timings[key] = reply.timings.get(key, 0) + value
                session.has_ticket |= "ticket_id" in output
                reply.tool_trace.append({"name": call.name, "args": call.args, "result": output})
                responses.append({"name": call.name, "response": output, "id": call.id})
            messages.append({"role": "tool", "results": responses})

        reply.text = result.text or "Вибачте, не вдалося сформувати відповідь. Спробуйте перефразувати."
        if not session.has_ticket and claims_ticket(reply.text):
            reply.text = _FALLBACK_TICKET
        reply.timings["llm"] = llm_ms
        reply.timings["total"] = (time.perf_counter() - started) * 1000

        turn = [m for m in messages[turn_start:]
                if m.get("content") != _TICKET_CORRECTION and not (m["role"] == "model" and "content" in m)]
        turn.append({"role": "model", "content": reply.text})
        keep = max(1, self.cfg["agent"]["history_size"] // 2)
        session.turns = (session.turns + [turn])[-keep:]
        if self.app_db:
            for message in (turn[0], turn[-1]):
                self.app_db.add_message(session_id, message["role"], message["content"])
        return reply
