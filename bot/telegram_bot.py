"""Telegram-бот підтримки NetLine (aiogram 3, polling): python -m bot.telegram_bot"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.utils.chat_action import ChatActionSender

from src.agent import AgentReply, SupportAgent
from src.config import get_secret, load_config, resolve, setup_logging
from src.db import AppDB
from src.llm import LLMError

log = logging.getLogger("bot")

TELEGRAM_LIMIT = 4096
BOT_MODES = {
    "no_rag": "Без бази знань (no_rag)",
    "dense": "Робочий режим (dense)",
    "hybrid_rerank": "Максимальна точність (hybrid + rerank)",
}
_ID = r"[A-Za-z0-9_]+#s\d+"
CITATION = re.compile(rf"[ \t]*\[\s*{_ID}(?:\s*[,;]\s*{_ID})*\s*\]")
UNAVAILABLE = ("Сервіс тимчасово недоступний, спробуйте за кілька хвилин. "
               "Термінові питання — 0 800 000 512.")
START_TEXT = """Вітаю! Я бот підтримки інтернет-провайдера NetLine.

Що вмію:
• відповідати про тарифи, оплату, підключення, роутери, IPTV та договір;
• допомогти з діагностикою, якщо немає інтернету;
• перевірити баланс і аварії за номером договору;
• створити заявку майстру або покликати оператора.

Приклади:
— Скільки коштує тариф на 500 Мбіт/с?
— У мене не горить PON, що робити?
— Немає інтернету, договір 100103

Команди: /reset — почати спочатку, /mode — режим пошуку, /debug — службова інформація."""


@dataclass
class ChatSettings:
    mode: str
    finetuned: bool
    debug: bool = False


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Поділити довгий текст на частини ≤ limit, по можливості по рядках чи словах."""
    parts = []
    while len(text) > limit:
        cut = max(text.rfind("\n", 0, limit), text.rfind(" ", 0, limit))
        if cut <= 0:
            cut = limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def format_answer(text: str) -> str:
    """Для клієнта: прибрати теги [section_id] разом із пробілами перед ними."""
    clean = CITATION.sub("", text)
    return "\n".join(line.rstrip() for line in clean.split("\n")).strip()


def format_debug(reply: AgentReply, mode: str, finetuned: bool) -> str:
    lines = [f"🔧 режим: {mode}{' + донавчені ембедінги' if finetuned else ''}"]
    for call in reply.tool_trace:
        lines.append(f"→ {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
        if "error" in call["result"]:
            lines.append(f"   помилка: {call['result']['error']}")
    if reply.retrieved:
        lines.append("Секції (оцінка):")
        lines += [f"  {r.rank}. {', '.join(r.chunk.section_ids)} — {r.score:.3f}" for r in reply.retrieved]
    lines.append("Час, мс: " + ", ".join(f"{k} {v:.0f}" for k, v in reply.timings.items()))
    lines.append(f"Токени: вхід {reply.usage['input']}, вихід {reply.usage['output']}")
    return "\n".join(lines)


def mode_keyboard(settings: ChatSettings) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(text=("● " if m == settings.mode else "") + label,
                                  callback_data=f"mode:{m}")] for m, label in BOT_MODES.items()]
    state = "увімкнено" if settings.finetuned else "вимкнено"
    rows.append([InlineKeyboardButton(text=f"Донавчена модель: {state}", callback_data="mode:finetuned")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


class SupportBot:
    def __init__(self, agent: SupportAgent, app_db: AppDB, log_path: Path) -> None:
        self.agent = agent
        self.app_db = app_db
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings: dict[int, ChatSettings] = {}

    def chat_settings(self, chat_id: int) -> ChatSettings:
        if chat_id not in self.settings:
            self.settings[chat_id] = ChatSettings(self.agent.mode, self.agent.finetuned)
        return self.settings[chat_id]

    def write_log(self, record: dict[str, Any]) -> None:
        record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def on_start(self, message: Message) -> None:
        await message.answer(START_TEXT)

    async def on_reset(self, message: Message) -> None:
        self.agent.reset(str(message.chat.id))
        self.write_log({"session_id": str(message.chat.id), "event": "reset"})
        await message.answer("Історію очищено. Чим можу допомогти?")

    async def on_debug(self, message: Message) -> None:
        settings = self.chat_settings(message.chat.id)
        settings.debug = not settings.debug
        await message.answer(f"Службова інформація: {'увімкнена' if settings.debug else 'вимкнена'}.")

    async def on_mode(self, message: Message) -> None:
        settings = self.chat_settings(message.chat.id)
        await message.answer("Режим пошуку:", reply_markup=mode_keyboard(settings))

    async def on_mode_chosen(self, query: CallbackQuery) -> None:
        settings = self.chat_settings(query.message.chat.id)
        choice = query.data.removeprefix("mode:")
        if choice == "finetuned":
            if not resolve(self.agent.cfg["paths"]["finetuned_model"]).is_dir():
                await query.answer("Донавченої моделі ще немає (експеримент E3).", show_alert=True)
                return
            settings.finetuned = not settings.finetuned
        elif choice in BOT_MODES:
            settings.mode = choice
        else:
            await query.answer("Цей режим більше недоступний. Відкрийте /mode ще раз.", show_alert=True)
            return
        await query.answer(f"Режим: {BOT_MODES.get(settings.mode, settings.mode)}")
        await query.message.edit_text("Режим пошуку:", reply_markup=mode_keyboard(settings))

    async def on_text(self, message: Message, bot: Bot) -> None:
        chat_id, session_id = message.chat.id, str(message.chat.id)
        settings = self.chat_settings(chat_id)
        try:
            async with ChatActionSender.typing(bot=bot, chat_id=chat_id):
                reply = await self.agent.chat(session_id, message.text, mode=settings.mode,
                                              finetuned=settings.finetuned)
        except Exception as exc:
            log.error("Не вдалося відповісти: %s", exc, exc_info=not isinstance(exc, LLMError))
            self.write_log({"session_id": session_id, "event": "error", "user": message.text,
                            "error": type(exc).__name__})
            await message.answer(UNAVAILABLE)
            return

        shown = reply.text if settings.debug else format_answer(reply.text)
        parts = split_message(shown)
        for part in parts[:-1]:
            await message.answer(part)
        await message.answer(parts[-1])
        if settings.debug:
            for part in split_message(format_debug(reply, settings.mode, settings.finetuned)):
                await message.answer(part)
        self.write_log({
            "session_id": session_id, "event": "message", "mode": settings.mode,
            "finetuned": settings.finetuned, "user": message.text, "answer": reply.text,
            "tools": [{"name": c["name"], "args": c["args"]} for c in reply.tool_trace],
            "sections": [sid for r in reply.retrieved for sid in r.chunk.section_ids],
            "timings_ms": {k: round(v) for k, v in reply.timings.items()}, "usage": reply.usage,
        })

    async def on_other(self, message: Message) -> None:
        await message.answer("Поки що я розумію лише текстові повідомлення.")

    def router(self) -> Router:
        router = Router()
        router.message.register(self.on_start, CommandStart())
        router.message.register(self.on_reset, Command("reset"))
        router.message.register(self.on_debug, Command("debug"))
        router.message.register(self.on_mode, Command("mode"))
        router.message.register(self.on_text, F.text)
        router.message.register(self.on_other)
        router.callback_query.register(self.on_mode_chosen, F.data.startswith("mode:"))
        return router


def create_dispatcher(support: SupportBot) -> Dispatcher:
    dispatcher = Dispatcher()
    dispatcher.include_router(support.router())
    return dispatcher


async def main() -> None:
    cfg = load_config()
    setup_logging(cfg)
    bot = Bot(get_secret("TG_BOT_TOKEN"))
    agent = SupportAgent(cfg)
    support = SupportBot(agent, AppDB(resolve(cfg["paths"]["results_dir"]) / "app.sqlite"),
                         resolve(cfg["paths"]["bot_logs"]))
    log.info("Підготовка індексів і моделей (%s)…", agent.mode)
    await asyncio.to_thread(agent.retriever, agent.mode, agent.finetuned)
    await bot.set_my_commands([
        BotCommand(command="start", description="Почати"),
        BotCommand(command="reset", description="Очистити історію"),
        BotCommand(command="mode", description="Режим пошуку"),
        BotCommand(command="debug", description="Службова інформація"),
    ])
    me = await bot.get_me()
    log.info("Бот @%s запущений. Зупинка — Ctrl+C.", me.username)
    await create_dispatcher(support).start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
