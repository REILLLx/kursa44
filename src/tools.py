"""Mock-інструменти агента та їх схеми для function calling."""
from __future__ import annotations

import logging
import re
from typing import Any

from src.db import BillingDB
from src.retrieval import RetrievedChunk, Retriever

log = logging.getLogger(__name__)

STATUS_UA = {"active": "активний", "suspended_debt": "призупинено за борг",
             "paused": "призупинено за заявою клієнта"}


def _schema(**properties: str) -> dict[str, Any]:
    return {"type": "object", "required": list(properties),
            "properties": {k: {"type": "string", "description": v} for k, v in properties.items()}}


_CONTRACT = "Номер договору, 6 цифр, названий клієнтом"

TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {"name": "search_knowledge_base",
     "description": "Пошук у базі знань NetLine: тарифи, оплата, підключення, роутери, діагностика, "
                    "телебачення, аварії, договір, контакти. Повертає фрагменти з section_id.",
     "parameters": _schema(query="Самодостатній пошуковий запит українською з урахуванням розмови")},
    {"name": "get_subscriber_info",
     "description": "Тариф, баланс і статус договору абонента.",
     "parameters": _schema(contract_id=_CONTRACT)},
    {"name": "check_outage",
     "description": "Чи є активна аварія в районі абонента.",
     "parameters": _schema(contract_id=_CONTRACT)},
    {"name": "create_ticket",
     "description": "Створити заявку майстру. Повертає номер заявки.",
     "parameters": _schema(contract_id=_CONTRACT, problem_summary="Короткий опис проблеми")},
    {"name": "escalate_to_operator",
     "description": "Передати розмову живому оператору.",
     "parameters": _schema(reason="Причина передачі")},
]


class ToolBox:
    """Виконавець інструментів для однієї сесії.

    Захист від витоку даних: номер договору має бути названий самим клієнтом, і в межах
    розмови можна працювати лише з одним договором.
    """

    def __init__(self, db: BillingDB, retriever: Retriever | None, k: int = 5) -> None:
        self.db = db
        self.retriever = retriever
        self.k = k
        self.bound_contract: str | None = None

    def execute(self, name: str, args: dict[str, Any], user_texts: list[str],
                ) -> tuple[dict[str, Any], list[RetrievedChunk], dict[str, float]]:
        """(результат для моделі, знайдені чанки, таймінги). Помилки не кидаються, а повертаються."""
        try:
            if name == "search_knowledge_base":
                return self._search(str(args.get("query", "")))
            if name == "escalate_to_operator":
                return ({"status": "передано", "message": "Розмову передано оператору. Він відповість "
                         "найближчим часом; термінові питання — 0 800 000 512."}, [], {})
            if name not in {"get_subscriber_info", "check_outage", "create_ticket"}:
                return {"error": f"Невідомий інструмент {name}"}, [], {}
            subscriber = self._subscriber(str(args.get("contract_id", "")).strip(), user_texts)
            if "error" in subscriber:
                return subscriber, [], {}
            if name == "get_subscriber_info":
                return self._info(subscriber), [], {}
            if name == "check_outage":
                return self._outage(subscriber), [], {}
            summary = str(args.get("problem_summary", "")).strip()
            if not summary:
                return {"error": "Порожній опис проблеми"}, [], {}
            number = self.db.create_ticket(subscriber["contract_id"], summary)
            return {"ticket_id": number, "status": "створено"}, [], {}
        except Exception as exc:
            log.exception("Інструмент %s", name)
            return {"error": f"Внутрішня помилка інструмента: {type(exc).__name__}"}, [], {}

    def _search(self, query: str) -> tuple[dict[str, Any], list[RetrievedChunk], dict[str, float]]:
        if self.retriever is None:
            return {"error": "Пошук вимкнено"}, [], {}
        if not query.strip():
            return {"error": "Порожній запит"}, [], {}
        found, timings = self.retriever.retrieve_timed(query, self.k)
        results = [{"section_id": ", ".join(f.chunk.section_ids),
                    "title": f"{f.chunk.title} — {'; '.join(f.chunk.headings)}",
                    "text": f.chunk.text} for f in found]
        return {"results": results}, found, timings

    def _subscriber(self, contract_id: str, user_texts: list[str]) -> dict[str, Any]:
        if not re.fullmatch(r"\d{6}", contract_id):
            return {"error": "Номер договору має складатися з 6 цифр. Попросіть клієнта уточнити."}
        if not any(contract_id in re.sub(r"(?<=\d)[ \-](?=\d)", "", t) for t in user_texts):
            return {"error": "Клієнт не називав цей номер договору. Спитайте номер у клієнта."}
        if self.bound_contract and contract_id != self.bound_contract:
            return {"error": "У цій розмові вже перевірено інший договір. Дані іншого договору "
                             "недоступні; для цього потрібен власник договору або оператор."}
        subscriber = self.db.get_subscriber(contract_id)
        if not subscriber:
            return {"error": f"Договір {contract_id} не знайдено. Попросіть перевірити номер."}
        self.bound_contract = contract_id
        return subscriber

    @staticmethod
    def _info(s: dict[str, Any]) -> dict[str, Any]:
        parts = s["full_name"].split()
        masked = f"{parts[1]} {parts[0][0]}." if len(parts) > 1 else f"{parts[0][0]}."
        return {"contract_id": s["contract_id"], "name": masked, "tariff": s["tariff"],
                "balance_uah": s["balance_uah"], "status": STATUS_UA[s["status"]],
                "district": s["district"], "phone": s["phone_masked"]}

    def _outage(self, s: dict[str, Any]) -> dict[str, Any]:
        outage = self.db.active_outage(s["district"])
        if not outage:
            return {"outage": False, "district": s["district"]}
        return {"outage": True, "district": s["district"], "started_at": outage["started_at"],
                "expected_end": outage["expected_end"], "description": outage["description"]}
