"""Консольний чат з агентом (перевірка без Telegram): python -m src.cli"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from src.agent import AGENT_MODES, SupportAgent
from src.config import load_config, setup_logging
from src.llm import LLMError


async def run(agent: SupportAgent) -> None:
    session = "cli"
    print(f"Режим: {agent.mode}. Команди: /reset, /mode <{'|'.join(AGENT_MODES)}>, /exit")
    while True:
        try:
            text = input("\nВи: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not sys.stdin.isatty():
            print(text)
        if text == "/exit":
            return
        if text == "/reset":
            agent.reset(session)
            print("Історію очищено.")
            continue
        if text.startswith("/mode"):
            mode = text.removeprefix("/mode").strip()
            if mode in AGENT_MODES:
                agent.mode = mode
            print(f"Режим: {agent.mode}")
            continue
        if not text:
            continue
        try:
            reply = await agent.chat(session, text)
        except LLMError as exc:
            print(f"[помилка LLM] {exc}")
            continue
        for call in reply.tool_trace:
            result = json.dumps(call["result"], ensure_ascii=False)
            if call["name"] == "search_knowledge_base":
                result = ", ".join(r["section_id"] for r in call["result"].get("results", [])) or result
            print(f"  [tool] {call['name']}({json.dumps(call['args'], ensure_ascii=False)}) → {result}")
        print(f"Агент: {reply.text}")
        times = ", ".join(f"{k}={v:.0f}" for k, v in reply.timings.items())
        print(f"  [мс: {times}; токени: {reply.usage['input']}/{reply.usage['output']}]")


def main() -> None:
    cfg = load_config()
    setup_logging(cfg)
    parser = argparse.ArgumentParser(description="Консольний чат з агентом NetLine")
    parser.add_argument("--mode", choices=AGENT_MODES, default=None)
    args = parser.parse_args()
    if not sys.stdin.isatty():
        sys.stdin.reconfigure(encoding="utf-8")
    asyncio.run(run(SupportAgent(cfg, args.mode)))


if __name__ == "__main__":
    main()
