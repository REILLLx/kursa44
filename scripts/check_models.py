"""Вивести моделі Gemini, доступні з вашим ключем, і перевірити моделі з config.yaml."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_secret, load_config  # noqa: E402


def main() -> int:
    try:
        api_key = get_secret("GEMINI_API_KEY")
    except RuntimeError as exc:
        print(exc)
        return 1

    from google import genai

    client = genai.Client(api_key=api_key)
    names: list[str] = []
    try:
        for model in client.models.list():
            actions = model.supported_actions or []
            if "generateContent" in actions:
                names.append((model.name or "").removeprefix("models/"))
    except Exception as exc:
        print(f"Не вдалося отримати список моделей: {type(exc).__name__}: {exc}")
        return 1

    print("Моделі з підтримкою generateContent:")
    for name in sorted(names):
        print(f"  {name}")

    cfg = load_config()["llm"]
    missing = 0
    for key in ("chat_model", "judge_model"):
        ok = cfg[key] in names
        missing += not ok
        print(f"config llm.{key} = {cfg[key]}: {'OK' if ok else 'НЕ ЗНАЙДЕНО'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
