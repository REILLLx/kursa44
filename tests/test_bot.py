"""Обробники бота через справжній диспетчер aiogram, без мережі."""
import asyncio
import json
from datetime import datetime

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import SendMessage
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from bot.telegram_bot import UNAVAILABLE, SupportBot, create_dispatcher, split_message
from src.agent import AgentReply
from src.db import AppDB
from src.llm import LLMError


class FakeSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.requests = []

    async def make_request(self, bot, method, timeout=None):
        self.requests.append(method)
        if isinstance(method, SendMessage):
            return Message(message_id=100 + len(self.requests), date=datetime.now(),
                           chat=Chat(id=method.chat_id, type="private"), text=method.text)
        return True

    async def close(self):
        pass

    async def stream_content(self, *args, **kwargs):
        yield b""

    def texts(self):
        return [m.text for m in self.requests if isinstance(m, SendMessage)]


class FakeAgent:
    mode, finetuned = "dense", False
    cfg = {"paths": {"finetuned_model": "models/none"}}

    def __init__(self):
        self.calls, self.resets, self.fail = [], [], False

    async def chat(self, session_id, text, *, mode=None, finetuned=None):
        if self.fail:
            raise LLMError("down")
        self.calls.append((session_id, text, mode))
        return AgentReply("Відповідь", [{"name": "check_outage", "args": {}, "result": {}}],
                          timings={"total": 5}, usage={"input": 1, "output": 2})

    def reset(self, session_id):
        self.resets.append(session_id)


USER = User(id=1, is_bot=False, first_name="T")
CHAT = Chat(id=1, type="private")


def message(text, message_id=1):
    return Message(message_id=message_id, date=datetime.now(), chat=CHAT, from_user=USER, text=text)


def scenario(tmp_path):
    session, agent = FakeSession(), FakeAgent()
    support = SupportBot(agent, AppDB(tmp_path / "app.sqlite"), tmp_path / "log.jsonl")
    bot, dispatcher = Bot("42:TEST", session=session), create_dispatcher(support)
    updates = iter(range(1, 100))

    async def send(**event):
        await dispatcher.feed_update(bot, Update(update_id=next(updates), **event))

    return session, agent, support, send


def press(data, message_id):
    return CallbackQuery(id="1", from_user=USER, chat_instance="x", data=data,
                         message=message("Відповідь", message_id))


def test_commands_answer_and_errors(tmp_path):
    session, agent, support, send = scenario(tmp_path)

    async def run():
        await send(message=message("/start"))
        await send(message=message("/debug"))
        await send(callback_query=press("mode:hybrid_rerank", 1))
        await send(message=message("Немає інтернету"))
        await send(message=message("/mode"))
        await send(message=message("/reset"))
        agent.fail = True
        await send(message=message("ще питання"))

    asyncio.run(run())
    assert agent.calls == [("1", "Немає інтернету", "hybrid_rerank")]
    assert agent.resets == ["1"]
    texts = session.texts()
    assert "Відповідь" in texts and any(t.startswith("🔧 режим: hybrid_rerank") for t in texts)
    assert texts[-1] == UNAVAILABLE
    events = [json.loads(line)["event"] for line in (tmp_path / "log.jsonl").read_text("utf-8").splitlines()]
    assert events == ["message", "reset", "error"]


def test_mode_menu_has_three_modes_and_toggle():
    from bot.telegram_bot import ChatSettings, mode_keyboard

    def buttons(settings):
        return [(b.text, b.callback_data) for row in mode_keyboard(settings).inline_keyboard for b in row]

    assert buttons(ChatSettings("dense", True)) == [
        ("Без бази знань (no_rag)", "mode:no_rag"),
        ("● Робочий режим (dense)", "mode:dense"),
        ("Максимальна точність (hybrid + rerank)", "mode:hybrid_rerank"),
        ("Донавчена модель: увімкнено", "mode:finetuned"),
    ]
    assert buttons(ChatSettings("no_rag", False))[-1][0] == "Донавчена модель: вимкнено"


@pytest.mark.parametrize("removed", ["bm25", "hybrid"])
def test_removed_modes_cannot_be_selected(tmp_path, removed):
    session, agent, support, send = scenario(tmp_path)
    asyncio.run(send(callback_query=press(f"mode:{removed}", 1)))
    assert support.chat_settings(1).mode == "dense"


def test_format_answer_hides_tags():
    from bot.telegram_bot import format_answer
    text = "Коштує 350 грн [a#s1]. Умови такі [a#s1, b#s1] і ще [c#s1]. Невідоме [x#s9]."
    assert format_answer(text) == "Коштує 350 грн. Умови такі і ще. Невідоме."
    assert format_answer("Без цитат") == "Без цитат"
    assert format_answer("Список:\n1. Крок [a#s2]\n2. Ще [a#s3]") == "Список:\n1. Крок\n2. Ще"


def test_debug_keeps_raw_ids(tmp_path):
    session, agent, support, send = scenario(tmp_path)

    async def run():
        await send(message=message("Питання"))
        await send(message=message("/debug"))
        await send(message=message("Питання"))

    async def reply_with_tag(*args, **kwargs):
        from src.agent import AgentReply
        return AgentReply("Так [a#s1].", [], timings={"total": 1}, usage={"input": 1, "output": 1})

    agent.chat = reply_with_tag
    asyncio.run(run())
    texts = session.texts()
    assert texts[0] == "Так."
    assert "Так [a#s1]." in texts


def test_split_message():
    text = ("слово " * 2000).strip()
    parts = split_message(text)
    assert len(parts) > 1 and all(len(p) <= 4096 for p in parts)
    assert " ".join(parts) == text
    assert split_message("x" * 9000) == ["x" * 4096, "x" * 4096, "x" * 808]
