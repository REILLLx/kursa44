"""Узгодженість LLM-судді з ручною оцінкою (accuracy, Cohen's kappa).

Заповніть колонки manual_correctness (0/1/2) та manual_faithfulness (0/1) у
results/judge_manual_check.csv і запустіть: python -m experiments.judge_agreement
"""
from __future__ import annotations

import pandas as pd

from experiments.common import init, results_dir
from experiments.metrics import accuracy, cohen_kappa


def read_sheet(path) -> pd.DataFrame:
    """Excel з українською локаллю зберігає CSV з «;» — визначаємо роздільник автоматично."""
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")


def main() -> None:
    cfg = init()
    out = results_dir(cfg)
    merged = read_sheet(out / "judge_manual_check.csv").merge(
        read_sheet(out / "judge_manual_check_key.csv"), on="id")
    for name in ("correctness", "faithfulness"):
        pairs = merged.dropna(subset=[f"manual_{name}"])
        if pairs.empty:
            print(f"{name}: ручних оцінок ще немає")
            continue
        manual = pairs[f"manual_{name}"].astype(int).tolist()
        model = pairs[f"judge_{name}"].astype(int).tolist()
        print(f"{name}: n={len(pairs)}, accuracy={accuracy(manual, model):.3f}, "
              f"kappa={cohen_kappa(manual, model):.3f}")


if __name__ == "__main__":
    main()
