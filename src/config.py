"""Завантаження config.yaml та секретів з .env."""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Прочитати YAML-конфіг (за замовчуванням config.yaml у корені)."""
    with open(path or ROOT / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: str | Path) -> Path:
    """Шлях з конфігу → абсолютний (відносно кореня проєкту)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def get_secret(name: str) -> str:
    """Секрет зі змінних середовища; зрозуміла помилка, якщо його немає."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Змінна {name} не задана. Додайте її у файл .env (див. .env.example).")
    return value


def setup_logging(cfg: dict[str, Any] | None = None) -> None:
    cfg = cfg or load_config()
    logging.basicConfig(
        level=cfg.get("logging", {}).get("level", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "faiss", "google_genai", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def seed_everything(seed: int) -> None:
    """Зафіксувати seed'и random / numpy / torch."""
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
