"""Створити mock-БД біллінгу (SQLite). Дані вигадані й детерміновані."""
from __future__ import annotations

import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve  # noqa: E402

SCHEMA = """
CREATE TABLE subscribers(
    contract_id TEXT PRIMARY KEY, full_name TEXT, address TEXT, district TEXT, tariff TEXT,
    balance_uah INTEGER, status TEXT CHECK(status IN ('active','suspended_debt','paused')),
    phone_masked TEXT);
CREATE TABLE outages(
    district TEXT, started_at TEXT, expected_end TEXT, description TEXT, active INTEGER);
CREATE TABLE tickets(
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT, contract_id TEXT, created_at TEXT,
    problem_summary TEXT, status TEXT);
"""

SUBSCRIBERS = [
    ("Коваленко Олена Петрівна", "Оболонський", "Оптимал", 125, "active"),
    ("Шевченко Ігор Миколайович", "Дарницький", "Турбо", -350, "suspended_debt"),
    ("Бондаренко Марія Іванівна", "Подільський", "Гіга", 900, "active"),
    ("Ткаченко Андрій Васильович", "Солом'янський", "Старт", 40, "active"),
    ("Кравченко Наталія Сергіївна", "Шевченківський", "Оптимал", -275, "suspended_debt"),
    ("Мельник Віктор Олегович", "Голосіївський", "Дім", 400, "paused"),
    ("Поліщук Світлана Юріївна", "Деснянський", "Турбо", 700, "active"),
    ("Лисенко Дмитро Андрійович", "Святошинський", "Старт", -600, "suspended_debt"),
    ("Савченко Ірина Володимирівна", "Дніпровський", "Оптимал", 550, "active"),
    ("Руденко Максим Ігорович", "Печерський", "Гіга", 450, "active"),
    ("Мороз Катерина Олексіївна", "Оболонський", "Турбо", 360, "active"),
    ("Петренко Сергій Павлович", "Дарницький", "Старт", 200, "active"),
    ("Гриценко Юлія Романівна", "Подільський", "Оптимал", 0, "active"),
    ("Олійник Тарас Богданович", "Голосіївський", "Дім", -400, "suspended_debt"),
    ("Клименко Анна Віталіївна", "Солом'янський", "Оптимал", 275, "paused"),
]

STREETS = ["вул. Садова", "вул. Лугова", "просп. Миру", "вул. Шкільна", "вул. Паркова"]

OUTAGES = [
    ("Подільський", "2026-12-14 09:30", "2026-12-14 18:00",
     "Пошкоджено магістральний оптичний кабель, бригада працює на місці.", 1),
    ("Деснянський", "2026-12-14 11:00", "2026-12-14 16:00",
     "Несправність обладнання на вузлі, триває заміна.", 1),
    ("Оболонський", "2026-12-10 14:00", "2026-12-10 17:00",
     "Планові роботи завершені.", 0),
]


def build(db_path: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    with con:
        con.executescript(SCHEMA)
        for i, (name, district, tariff, balance, status) in enumerate(SUBSCRIBERS):
            address = f"{rng.choice(STREETS)}, {rng.randint(1, 90)}, кв. {rng.randint(1, 120)}"
            phone = f"+380 ** *** ** {rng.randint(10, 99)}"
            con.execute(
                "INSERT INTO subscribers VALUES (?,?,?,?,?,?,?,?)",
                (str(100101 + i), name, address, district, tariff, balance, status, phone),
            )
        con.executemany("INSERT INTO outages VALUES (?,?,?,?,?)", OUTAGES)
    con.close()


def main() -> None:
    cfg = load_config()
    path = resolve(cfg["paths"]["mock_db"])
    build(path, cfg["seed"])
    print(f"Створено {path}: {len(SUBSCRIBERS)} абонентів, {sum(o[-1] for o in OUTAGES)} активні аварії")


if __name__ == "__main__":
    main()
