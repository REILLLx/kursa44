"""Нормалізація та токенізація української для BM25."""
from __future__ import annotations

import re

_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "´": "'", "‘": "'"})
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")

STOPWORDS = frozenset("""
а або але ані без би бо був була були було бути в вам вас ваш ваша ваше ваші вже ви від він вона вони
воно все всі все-таки всього да де для до є ж же з за зі зараз й його йому із її їй їм їх і інший
коли ми мене мені мій може можна моя на навіть над нам нас наш не нема ні ніж но ну о об ось під по
при про свій своя себе собі та так також там те тебе тим то тобі того той тому тут ти у усі це цей
ці цьому ця чи чим чого що щоб щось як яка який яке які якщо я
""".split())


def normalize(text: str) -> str:
    return text.lower().translate(_APOSTROPHES)


def stem(token: str, prefix: int) -> str:
    """«Стемінг» обрізанням до перших prefix символів (0 — вимкнено). Числа не ріжуться."""
    if prefix <= 0 or token.isdigit():
        return token
    return token[:prefix]


def tokenize(text: str, stem_prefix: int = 0) -> list[str]:
    return [stem(t, stem_prefix) for t in _TOKEN.findall(normalize(text)) if t not in STOPWORDS]
