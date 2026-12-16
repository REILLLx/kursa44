"""Послідовний запуск усіх експериментів і збирання results/summary.md.

Відновлюваний: успішні кроки записуються в results/run_all_state.json і пропускаються.
    python -m experiments.run_all              # продовжити з місця збою
    python -m experiments.run_all --force      # усе заново (кеш LLM і навчені моделі зберігаються)
    python -m experiments.run_all --only e4 e5
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

from experiments.common import build_summary, init, load_questions, md_table, results_dir
from src import indexing
from src.config import ROOT, resolve
from src.kb import load_documents

STEPS: dict[str, list[str]] = {
    "validate": ["scripts/validate_data.py"],
    "mock_db": ["scripts/build_mock_db.py"],
    "pairs": ["-m", "experiments.e3_finetune_embeddings", "--generate-pairs"],
    "e1": ["-m", "experiments.e1_retrieval_methods"],
    "e3": ["-m", "experiments.e3_finetune_embeddings"],
    "e2": ["-m", "experiments.e2_chunking"],
    "e4": ["-m", "experiments.e4_generation"],
    "e5": ["-m", "experiments.e5_dialogs"],
}
LIBRARIES = ["torch", "sentence-transformers", "transformers", "faiss-cpu", "rank-bm25", "google-genai",
             "aiogram", "numpy", "pandas", "matplotlib", "scikit-learn"]
FIGURES = {
    "e1_recall": "Recall@1/3/5 за методами пошуку", "e1_quality_latency": "MRR@10 проти латентності",
    "e1_by_type": "Recall@5 за типом питання", "e2_recall_by_size": "Recall@5 від розміру чанка",
    "e3_train_loss": "train loss по кроках", "e3_val_loss": "val loss по епохах",
    "e3_val_recall": "val Recall@5 по епохах", "e3_recall5": "Recall@5: базові та донавчена моделі",
    "e3_mrr": "MRR@10: базові та донавчена моделі", "e4_correctness": "правильність відповідей",
    "e4_faithfulness": "faithfulness і citation_ok", "e4_hallucination": "галюцинації на no_answer",
    "e4_refusals": "правильність відмов", "e4_latency": "латентність", "e4_tokens": "токени",
}


def token_usage(cfg: dict[str, Any]) -> str:
    """Сумарні токени унікальних викликів з кешу LLM."""
    path = resolve(cfg["llm"]["cache_path"])
    if not path.exists():
        return "Кеш LLM порожній."
    con = sqlite3.connect(path)
    try:
        rows = [json.loads(v)["usage"] for (v,) in con.execute("SELECT value FROM cache")]
    finally:
        con.close()
    return (f"Унікальних викликів Gemini в кеші: {len(rows)}; токени: вхід {sum(r['input'] for r in rows)}, "
            f"вихід {sum(r['output'] for r in rows)}.")


def preamble(cfg: dict[str, Any], durations: dict[str, float]) -> str:
    import torch

    documents = load_documents(resolve(cfg["paths"]["kb_dir"]))
    sections = [s for d in documents for s in d.sections]
    words = sum(len(f"{s.heading} {s.text}".split()) for s in sections)
    questions = load_questions(cfg)
    split = Counter((q["type"], q["split"]) for q in questions)
    types = list(dict.fromkeys(q["type"] for q in questions))
    distribution = pd.DataFrame([{"тип": t, "dev": split[(t, "dev")], "test": split[(t, "test")],
                                  "разом": split[(t, "dev")] + split[(t, "test")]} for t in types])
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "немає (обчислення на CPU)"
    versions = ", ".join(f"{name} {metadata.version(name)}" for name in LIBRARIES)
    figures = "\n".join(
        f"- `figures/{name}.png` — {text}" for name, text in FIGURES.items()
        if (results_dir(cfg) / "figures" / f"{name}.png").exists())
    timing = "\n".join(f"- {name}: {seconds / 60:.1f} хв" for name, seconds in durations.items())
    return f"""## Середовище

- Дата: {datetime.now():%Y-%m-%d}
- ОС: {platform.system()} {platform.release()} ({platform.version()}); Python {platform.python_version()}
- CPU: {platform.processor()}, ядер {psutil.cpu_count(logical=False)} / потоків {os.cpu_count()}; RAM {psutil.virtual_memory().total / 2**30:.0f} ГБ
- GPU: {gpu}
- Бібліотеки: {versions}
- Gemini: агент — `{cfg['llm']['chat_model']}`, суддя — `{cfg['llm']['judge_model']}`
- Ембедінги: {', '.join(f'`{m}`' for m in cfg['experiments']['e1']['dense_models'])}; reranker `{cfg['reranker']['model']}`
- seed: {cfg['seed']}

## Дані

Документів: {len(documents)}; секцій: {len(sections)}; чанків (стратегія section): {len(indexing.load_chunks(cfg, strategy='section'))}; слів: {words}.

{md_table(distribution)}

## Графіки

{figures}

## Витрати

{token_usage(cfg)}

Час виконання кроків останнього запуску run_all (повторні кроки беруть відповіді з кешу):

{timing or '- немає даних'}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск усіх експериментів")
    parser.add_argument("--force", action="store_true", help="не пропускати вже виконані кроки")
    parser.add_argument("--only", nargs="+", choices=STEPS, help="лише вказані кроки")
    args = parser.parse_args()
    cfg = init()
    state_path = results_dir(cfg) / "run_all_state.json"
    state: dict[str, float] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    for name, command in STEPS.items():
        if args.only and name not in args.only:
            continue
        if name in state and not (args.force or args.only):
            print(f"== {name}: уже виконано, пропускаю")
            continue
        print(f"== {name}", flush=True)
        started = time.time()
        env = {**os.environ, "PYTHONUTF8": "1"}
        code = subprocess.run([sys.executable, *command], cwd=ROOT, env=env).returncode
        if code != 0:
            sys.exit(f"Крок {name} завершився з кодом {code}. Виправте причину й запустіть run_all знову.")
        state[name] = time.time() - started
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    out = build_summary(cfg, preamble(cfg, state))
    print(f"Готово: {Path(out).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
