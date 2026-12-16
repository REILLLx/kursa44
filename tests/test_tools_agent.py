"""Інструменти, RAG та агент — без реального Gemini і без ембедінг-моделей."""
import asyncio
from types import SimpleNamespace

import pytest

from scripts.build_mock_db import build
from src.chunking import Chunk
from src.config import load_config
from src.db import BillingDB
from src.llm import LLMClient, LLMError, LLMResult, ToolCall
from src.rag import extract_citations, rag_answer
from src.agent import SupportAgent, claims_ticket
from src.retrieval import BM25Retriever
from src.tools import ToolBox


class FakeLLM:
    """Віддає заздалегідь задані відповіді й запам'ятовує запити."""

    def __init__(self, *results):
        self.results = list(results)
        self.requests = []

    def generate(self, messages, **kwargs):
        self.requests.append((list(messages), kwargs))
        return self.results.pop(0)


@pytest.fixture
def db(tmp_path):
    build(tmp_path / "db.sqlite")
    return BillingDB(tmp_path / "db.sqlite")


def call(toolbox, name, user="мій договір 100103", **args):
    return toolbox.execute(name, args, [user])[0]


def test_subscriber_info_is_masked(db):
    info = call(ToolBox(db, None), "get_subscriber_info", contract_id="100103")
    assert info["name"] == "Марія Б."
    assert info["balance_uah"] == 900
    assert "address" not in info


def test_outage_and_ticket(db):
    toolbox = ToolBox(db, None)
    assert call(toolbox, "check_outage", contract_id="100103")["outage"] is True
    assert call(toolbox, "create_ticket", contract_id="100103", problem_summary="немає зв'язку")["ticket_id"] == 1
    assert "error" in call(toolbox, "create_ticket", contract_id="100103", problem_summary=" ")


@pytest.mark.parametrize("contract,user", [
    ("12345", "договір 12345"),
    ("999999", "договір 999999"),
    ("100103", "який у мене баланс?"),
])
def test_contract_validation(db, contract, user):
    assert "error" in call(ToolBox(db, None), "get_subscriber_info", user, contract_id=contract)


def test_only_one_contract_per_conversation(db):
    toolbox = ToolBox(db, None)
    call(toolbox, "get_subscriber_info", contract_id="100103")
    other = call(toolbox, "get_subscriber_info", "а договір 100102?", contract_id="100102")
    assert "error" in other and "balance_uah" not in other


def test_extract_citations():
    text = "Так [pay_methods#s2]. Ще [a#s1, b_c#s10] і знову [pay_methods#s2]; не [примітка]."
    assert extract_citations(text) == ["pay_methods#s2", "a#s1", "b_c#s10"]


def test_rag_answer_puts_context_into_prompt_and_reads_status():
    chunks = [Chunk("a#s1", "a", "Оплата", ("a#s1",), ("Картка",), "оплата карткою без комісії")]
    llm = FakeLLM(LLMResult('{"answer": "Без комісії [a#s1]", "status": "answered"}'),
                  LLMResult('{"answer": "Не знаю", "status": "no_info"}'))
    result = rag_answer("комісія карткою?", retriever=BM25Retriever(chunks), k=1, llm=llm)
    assert result.cited_sections == ["a#s1"] and not result.refused
    assert "[a#s1]" in llm.requests[0][0][-1]["content"]
    assert rag_answer("5G?", mode="no_rag", llm=llm).refused
    assert llm.requests[1][0][-1]["content"] == "5G?"


def test_agent_runs_tools_and_keeps_history(db):
    llm = FakeLLM(
        LLMResult("", [ToolCall("check_outage", {"contract_id": "100103"})], content={"role": "model"}),
        LLMResult("У вашому районі аварія."),
        LLMResult("Так."),
    )
    agent = SupportAgent(load_config(), "no_rag", llm=llm, db=db)
    reply = asyncio.run(agent.chat("s", "немає інтернету, договір 100103"))
    assert reply.text == "У вашому районі аварія."
    assert reply.tool_trace[0]["result"]["outage"] is True
    assert "search_knowledge_base" not in [t["name"] for t in llm.requests[0][1]["tools"]]
    asyncio.run(agent.chat("s", "дякую"))
    assert [m["role"] for m in llm.requests[-1][0]] == ["user", "model", "tool", "model", "user"]


def test_agent_refuses_to_claim_ticket_without_tool_call(db):
    llm = FakeLLM(
        LLMResult("Заявку успішно створено (номер 100101)."),
        LLMResult("", [ToolCall("create_ticket", {"contract_id": "100101", "problem_summary": "x"})],
                  content={"role": "model"}),
        LLMResult("Заявку №1 створено."),
    )
    agent = SupportAgent(load_config(), "no_rag", llm=llm, db=db)
    reply = asyncio.run(agent.chat("s", "договір 100101, створіть заявку"))
    assert reply.text == "Заявку №1 створено."
    assert reply.tool_trace[0]["result"]["ticket_id"] == 1
    history = agent.sessions["s"].turns[0]
    assert [m["role"] for m in history] == ["user", "model", "tool", "model"]


@pytest.mark.parametrize("text,claim", [
    ("Заявку успішно створено.", True), ("Я створив заявку майстру.", True),
    ("Створено заявку №3.", True), ("Хочете, щоб я створив заявку?", False),
    ("Заявку не створено: назвіть номер договору.", False),
    ("Можу оформити заявку майстру.", False),
])
def test_claims_ticket(text, claim):
    assert claims_ticket(text) is claim


def test_agent_limits_tool_steps(db):
    looping = LLMResult("", [ToolCall("escalate_to_operator", {"reason": "x"})], content={"role": "model"})
    llm = FakeLLM(*[looping] * 6)
    agent = SupportAgent(load_config(), "no_rag", llm=llm, db=db)
    reply = asyncio.run(agent.chat("s", "оператора"))
    assert len(reply.tool_trace) == 5 and llm.requests[-1][1]["tools"] is None and reply.text


def _response(text):
    part = SimpleNamespace(text=text, thought=False, function_call=None)
    content = SimpleNamespace(parts=[part], model_dump=lambda **_: {"role": "model"})
    usage = SimpleNamespace(prompt_token_count=3, candidates_token_count=2, thoughts_token_count=None)
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], usage_metadata=usage)


def test_llm_retries_then_caches(tmp_path, monkeypatch):
    from google.genai import errors

    monkeypatch.setattr("src.llm.time.sleep", lambda _: None)
    attempts = []

    def generate_content(**_):
        attempts.append(1)
        if len(attempts) == 1:
            raise errors.ServerError(503, {"error": {"message": "overloaded"}})
        return _response("привіт")

    cfg = load_config()
    cfg["llm"].update(cache_path=str(tmp_path / "c.sqlite"), cache_enabled=True, rpm=1000)
    llm = LLMClient(cfg, client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    messages = [{"role": "user", "content": "hi"}]
    first, second = llm.generate(messages), llm.generate(messages)
    assert (first.text, first.cached, second.cached) == ("привіт", False, True)
    assert len(attempts) == 2 and llm.totals["input"] == 6


def test_llm_does_not_retry_bad_request(tmp_path):
    from google.genai import errors

    def generate_content(**_):
        raise errors.ClientError(400, {"error": {"message": "bad"}})

    cfg = load_config()
    cfg["llm"].update(cache_enabled=False, rpm=1000)
    llm = LLMClient(cfg, client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    with pytest.raises(LLMError, match="400"):
        llm.generate([{"role": "user", "content": "hi"}])
