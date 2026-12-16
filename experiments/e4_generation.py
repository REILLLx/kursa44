"""E4. Якість генерації: no_rag vs rag+bm25 vs rag+best (k=3, k=5); LLM-суддя; аналіз помилок.

Відновлюваний: усі виклики Gemini кешуються (ключ містить seed запуску), тому після збою чи
вичерпання квоти достатньо запустити скрипт ще раз.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from typing import Any

import pandas as pd
from tqdm import tqdm

from experiments import plots
from experiments.metrics import correctness_scores
from experiments.common import best_retriever, init, load_best, load_questions, md_table, results_dir, write_section
from src import indexing, prompts
from src.llm import LLMClient
from src.rag import format_context, rag_answer
from src.retrieval import BM25Retriever, RetrievedChunk, Retriever

log = logging.getLogger("e4")

UNANSWERABLE = ("out_of_scope", "no_answer")
METRICS = {
    "correctness": "correctness (0–2)", "fully_correct": "повністю правильні",
    "faithfulness": "faithfulness", "citation_ok": "citation_ok",
    "refusal_no_answer": "коректна відмова (no_answer)",
    "refusal_out_of_scope": "коректна відмова (out_of_scope)",
    "hallucination": "галюцинації на no_answer",
}
ERROR_UA = {"retrieval_miss": "(а) пошук не знайшов gold-секцію",
            "wrong_answer": "(б) секцію знайдено, відповідь неправильна",
            "wrong_refusal": "(в) неправильна відмова", "fabrication": "(г) вигадування"}


class MemoRetriever(Retriever):
    """Пошук детермінований, тому між запусками не повторюється."""

    def __init__(self, base: Retriever) -> None:
        self.base = base
        self.memo: dict[tuple[str, int], tuple[list[RetrievedChunk], dict[str, float]]] = {}

    def retrieve_timed(self, query: str, k: int):
        if (query, k) not in self.memo:
            self.memo[(query, k)] = self.base.retrieve_timed(query, k)
        found, timings = self.memo[(query, k)]
        return found, dict(timings)


def subsample(questions: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Стратифікована за типом підвибірка (для економії квоти)."""
    if n >= len(questions):
        return questions
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        by_type.setdefault(q["type"], []).append(q)
    picked = [q for group in by_type.values()
              for q in rng.sample(group, round(n * len(group) / len(questions)))]
    return sorted(picked, key=lambda q: q["qid"])


def generate(cfg: dict[str, Any], llm: LLMClient, questions: list[dict[str, Any]],
             only: list[str] | None = None) -> pd.DataFrame:
    e4 = cfg["experiments"]["e4"]
    chunks = indexing.load_chunks(cfg)
    k = cfg["retrieval"]["k"]
    need_best = not only or any(name.startswith("rag_best") for name in only)
    best = MemoRetriever(best_retriever(cfg, chunks)) if need_best else None
    bm25 = MemoRetriever(BM25Retriever(chunks, cfg["bm25"]["stem_prefix"], cfg["chunking"]["add_title"],
                                       cfg["bm25"]["k1"], cfg["bm25"]["b"]))
    configs = [("no_rag", None, 0), ("rag_bm25", bm25, k)]
    configs += [(f"rag_best_k{v}", best, v) for v in e4["k_values"]]

    if only:
        configs = [c for c in configs if c[0] in only]

    rows = []
    for run in range(1, e4["runs"] + 1):
        for name, retriever, top_k in configs:
            for q in tqdm(questions, desc=f"запуск {run} · {name}"):
                result = rag_answer(q["question"], retriever=retriever, k=top_k,
                                    mode="rag" if retriever else "no_rag", llm=llm,
                                    temperature=e4["temperature"], seed=cfg["seed"] + run - 1)
                sections = [sid for c in result.used_chunks for sid in c.chunk.section_ids]
                rows.append({
                    "run": run, "config": name, "qid": q["qid"], "type": q["type"],
                    "question": q["question"], "reference": q["reference_answer"],
                    "gold": " ".join(q["gold_sections"]), "retrieved": " ".join(sections),
                    "answer": result.answer, "status": result.status,
                    "cited": " ".join(result.cited_sections),
                    "context": format_context(result.used_chunks),
                    "retrieval_ms": sum(v for key, v in result.timings.items() if key != "llm"),
                    "llm_ms": result.timings["llm"],
                    "tokens_in": result.usage["input"], "tokens_out": result.usage["output"],
                })
    return pd.DataFrame(rows)


def judge_batch(cfg: dict[str, Any], llm: LLMClient, items: list[dict[str, Any]]) -> dict[int, dict[str, int]]:
    text = "\n\n".join(prompts.JUDGE_ITEM.format(
        id=i, type=row["type"], question=row["question"], reference=row["reference"],
        context=row["context"] or "(контекст не надавався)", answer=row["answer"])
        for i, row in enumerate(items, 1))
    for attempt in range(3):
        result = llm.generate(
            [{"role": "user", "content": text}], system=prompts.JUDGE_SYSTEM, temperature=0.0,
            response_schema=prompts.JUDGE_SCHEMA, model=cfg["llm"]["judge_model"],
            thinking_level=cfg["llm"].get("judge_thinking_level"), seed=cfg["seed"] + attempt,
            use_cache=True)
        try:
            scores = {int(r["id"]): r for r in json.loads(result.text)["results"]}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            scores = {}
        if set(range(1, len(items) + 1)) <= set(scores):
            return scores
        log.warning("Суддя повернув неповні оцінки, повтор %d", attempt + 1)
    raise RuntimeError("Суддя тричі повернув неповну відповідь")


def judge(cfg: dict[str, Any], llm: LLMClient, frame: pd.DataFrame) -> pd.DataFrame:
    """Оцінювання пакетами; порядок перемішаний, щоб у пакеті були різні конфігурації."""
    size = cfg["experiments"]["e4"]["judge_batch_size"]
    records = frame.to_dict("records")
    scores: dict[int, dict[str, int]] = {}
    for run in sorted(frame["run"].unique()):
        order = [i for i, r in enumerate(records) if r["run"] == run]
        random.Random(cfg["seed"] + int(run)).shuffle(order)
        for start in tqdm(range(0, len(order), size), desc=f"суддя, запуск {run}"):
            batch = order[start:start + size]
            result = judge_batch(cfg, llm, [records[i] for i in batch])
            for position, index in enumerate(batch, 1):
                scores[index] = result[position]
    for name in ("correctness", "faithfulness", "refused", "fabricated"):
        frame[f"judge_{name}"] = [scores[i][name] for i in range(len(records))]
    return frame


def add_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    answerable = ~frame["type"].isin(UNANSWERABLE)
    refusal_ok = ((frame["judge_refused"] == 1) & (frame["judge_fabricated"] == 0)).astype(float)
    cited_ok = [float(bool(set(c.split()) & set(g.split()))) for c, g in zip(frame["cited"], frame["gold"])]
    scores = [correctness_scores(*row) for row in
              zip(frame["type"], frame["judge_correctness"], frame["judge_refused"])]
    frame["correctness"] = pd.Series([s[0] for s in scores], index=frame.index).where(answerable)
    frame["fully_correct"] = pd.Series([float(s[1]) for s in scores], index=frame.index).where(answerable)
    frame["faithfulness"] = frame["judge_faithfulness"].where(frame["config"] != "no_rag")
    frame["citation_ok"] = pd.Series(cited_ok, index=frame.index).where(
        answerable & (frame["config"] != "no_rag"))
    frame["refusal_no_answer"] = refusal_ok.where(frame["type"] == "no_answer")
    frame["refusal_out_of_scope"] = refusal_ok.where(frame["type"] == "out_of_scope")
    frame["hallucination"] = frame["judge_fabricated"].where(frame["type"] == "no_answer")
    return frame


def error_category(row: pd.Series) -> str | None:
    """Категорія помилки відповіді (None — відповідь вдала)."""
    if row["type"] in UNANSWERABLE:
        return None if row["judge_refused"] == 1 and row["judge_fabricated"] == 0 else "fabrication"
    correctness, _ = correctness_scores(row["type"], row["judge_correctness"], row["judge_refused"])
    if correctness == 2 and row["judge_faithfulness"] == 1:
        return None
    found = bool(set(row["gold"].split()) & set(row["retrieved"].split()))
    if not found:
        return "retrieval_miss"
    if row["status"] != "answered" or row["judge_refused"] == 1:
        return "wrong_refusal"
    if correctness == 2:
        return "fabrication"
    return "wrong_answer"


def error_analysis(cfg: dict[str, Any], frame: pd.DataFrame, config: str) -> pd.DataFrame:
    subset = frame[frame["config"] == config].copy()
    subset["category"] = subset.apply(error_category, axis=1)
    failed = subset.dropna(subset=["category"])
    table = pd.DataFrame([{
        "категорія": ERROR_UA[key], "відповідей": int((failed["category"] == key).sum()),
        "частка від помилок": (failed["category"] == key).mean() if len(failed) else 0.0,
    } for key in ERROR_UA])
    lines = [f"# Аналіз помилок конфігурації {config}", "",
             f"Невдалих відповідей: {len(failed)} з {len(subset)} (усі запуски).", "", md_table(table)]
    for key, title in ERROR_UA.items():
        examples = failed[failed["category"] == key].drop_duplicates("qid").head(5)
        lines += ["", f"## {title}"]
        if examples.empty:
            lines.append("Прикладів немає.")
        for _, row in examples.iterrows():
            lines += ["", f"**{row['qid']}** ({row['type']}): {row['question']}",
                      f"- Еталон: {row['reference']}", f"- Відповідь: {row['answer']}",
                      f"- Gold: {row['gold'] or '—'}; знайдено: {row['retrieved']}",
                      f"- Оцінка судді: correctness={row['judge_correctness']}, "
                      f"faithfulness={row['judge_faithfulness']}"]
    (results_dir(cfg) / "error_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def manual_check_files(cfg: dict[str, Any], frame: pd.DataFrame) -> None:
    """30 випадкових відповідей для ручної оцінки; оцінки судді — в окремому файлі, щоб не впливати."""
    out = results_dir(cfg)
    path = out / "judge_manual_check.csv"
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        if old["manual_correctness"].notna().any():
            log.warning("%s уже заповнюється вручну — не перезаписую", path.name)
            return
    sample = frame.sample(min(cfg["experiments"]["e4"]["manual_check_size"], len(frame)),
                          random_state=cfg["seed"]).reset_index(drop=True)
    sample.insert(0, "id", range(1, len(sample) + 1))
    sheet = sample[["id", "type", "question", "reference", "answer", "context"]].copy()
    sheet["manual_correctness"] = ""
    sheet["manual_faithfulness"] = ""
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    sample[["id", "run", "config", "qid", "judge_correctness", "judge_faithfulness"]].to_csv(
        out / "judge_manual_check_key.csv", index=False, encoding="utf-8-sig")


def report(cfg: dict[str, Any], frame: pd.DataFrame, questions: list[dict[str, Any]],
           totals: dict[str, int], started: float, manual_check: bool = True) -> None:
    out = results_dir(cfg)
    e4 = cfg["experiments"]["e4"]
    frame.drop(columns="context", errors="ignore").to_csv(out / "e4_generation.csv", index=False, encoding="utf-8-sig")
    configs = list(dict.fromkeys(frame["config"]))
    per_run = frame.groupby(["config", "run"], sort=False)[list(METRICS)].mean()
    mean = per_run.groupby("config").mean().loc[configs]
    std = per_run.groupby("config").std().loc[configs].fillna(0)
    resources = frame.groupby("config")[["retrieval_ms", "llm_ms", "tokens_in", "tokens_out"]].mean().loc[configs]
    resources["llm_p95_ms"] = frame.groupby("config")["llm_ms"].quantile(0.95).loc[configs]

    summary = pd.concat([mean.add_suffix("_mean"), std.add_suffix("_std"), resources], axis=1)
    summary.rename_axis("config").reset_index().to_csv(out / "e4_summary.csv", index=False,
                                                      encoding="utf-8-sig")

    def pm(metric: str, config: str) -> str:
        value = mean.at[config, metric]
        return "—" if pd.isna(value) else f"{value:.3f} ± {std.at[config, metric]:.3f}"

    quality = pd.DataFrame([{"метрика": title, **{c: pm(m, c) for c in configs}}
                            for m, title in METRICS.items()])
    res_table = resources.rename(columns={
        "retrieval_ms": "пошук, мс", "llm_ms": "LLM, мс (сер.)", "llm_p95_ms": "LLM, мс (p95)",
        "tokens_in": "токени вхід", "tokens_out": "токени вихід"}).rename_axis("config").reset_index()

    figures = out / "figures"

    def bars(filename: str, series: dict[str, str], title: str, ylabel: str, scale: float = 1.0,
             ylim: tuple[float, float] | None = (0, 1.08)) -> None:
        plots.grouped_bars(
            figures / filename, configs,
            {label: (mean[m] / scale).fillna(0) for label, m in series.items()}, title, ylabel,
            errors={label: std[m] / scale for label, m in series.items()}, ylim=ylim, value_labels=True)

    bars("e4_correctness.png", {"correctness / 2": "correctness"},
         "E4. Правильність відповідей", "Середня оцінка (частка від максимуму)", scale=2.0)
    rag_only = [c for c in configs if c != "no_rag"]
    plots.grouped_bars(figures / "e4_faithfulness.png", rag_only,
                       {"faithfulness": mean.loc[rag_only, "faithfulness"],
                        "citation_ok": mean.loc[rag_only, "citation_ok"]},
                       "E4. Обґрунтованість та цитування (лише RAG)", "Частка відповідей",
                       errors={"faithfulness": std.loc[rag_only, "faithfulness"],
                               "citation_ok": std.loc[rag_only, "citation_ok"]}, value_labels=True)
    bars("e4_hallucination.png", {"галюцинації": "hallucination"},
         "E4. Частка вигаданих відповідей на питання без відповіді в базі", "Частка")
    bars("e4_refusals.png", {"no_answer": "refusal_no_answer", "out_of_scope": "refusal_out_of_scope"},
         "E4. Правильність відмов", "Частка")
    plots.grouped_bars(figures / "e4_latency.png", configs,
                       {"пошук": resources["retrieval_ms"] / 1000, "LLM": resources["llm_ms"] / 1000},
                       "E4. Середня латентність відповіді", "Секунди", ylim=None, value_labels=True)
    plots.grouped_bars(figures / "e4_tokens.png", configs,
                       {"вхід": resources["tokens_in"], "вихід": resources["tokens_out"]},
                       "E4. Середня кількість токенів на запит", "Токени", ylim=None)

    best_config = f"rag_best_k{cfg['retrieval']['k']}"
    errors = error_analysis(cfg, frame, best_config)
    if manual_check:
        manual_check_files(cfg, frame)

    best = load_best(cfg)
    reduced = len(questions) < 100 or e4["runs"] < 3
    text = f"""## E4. Якість генерації

{len(questions)} тестових питань × {e4['runs']} незалежні запуски (temperature={e4['temperature']},
seed {cfg['seed']}…{cfg['seed'] + e4['runs'] - 1}). Модель: `{cfg['llm']['chat_model']}`;
суддя: `{cfg['llm']['judge_model']}` (temperature=0, по {e4['judge_batch_size']} відповідей за виклик).
rag_best = {best['mode']}.{" **Увага:** обсяг зменшено відносно плану (100 × 3) через квоту." if reduced else ""}
Значення — середнє ± std між запусками. faithfulness і citation_ok для no_rag не визначені (немає контексту).

{md_table(quality)}

Ресурси на один запит (Увага: час пошуку rag_best у цьому запуску завищений (16–30 с) — процесор був зайнятий іншими процесами; еталонне вимірювання латентності — E1 (≈8,9 с). Час LLM залежить від навантаження API.):

{md_table(res_table, 1)}

Правильність: no_rag — {mean.at['no_rag', 'correctness']:.2f}, {best_config} — {mean.at[best_config, 'correctness']:.2f}
(з 2). Галюцинації на no_answer: no_rag — {mean.at['no_rag', 'hallucination']:.0%},
{best_config} — {mean.at[best_config, 'hallucination']:.0%}.

Аналіз помилок {best_config} (приклади — `error_examples.md`):

{md_table(errors, 2)}

Токени за весь експеримент (генерація + суддя): вхід {totals['input']}, вихід {totals['output']};
викликів {totals['calls']}, з них із кешу {totals['cached_calls']}.
Ручна перевірка судді: `judge_manual_check.csv` → `python -m experiments.judge_agreement`.

Графіки: `figures/e4_correctness.png`, `e4_faithfulness.png`, `e4_hallucination.png`,
`e4_refusals.png`, `e4_latency.png`, `e4_tokens.png`."""
    write_section(cfg, "e4", text, started)


def recompute(cfg: dict[str, Any], started: float) -> None:
    """Перерахувати метрики та звіт зі збережених оцінок судді, без звернень до Gemini.
    Файли ручної перевірки судді не змінюються."""
    out = results_dir(cfg)
    frame = pd.read_csv(out / "e4_generation.csv", encoding="utf-8-sig",
                        keep_default_na=False, na_values={c: [""] for c in METRICS})
    previous = (out / "summary_parts" / "e4.md").read_text(encoding="utf-8")
    found = re.search(r"вхід (\d+), вихід (\d+);\nвикликів (\d+), з них із кешу (\d+)", previous)
    totals = dict(zip(("input", "output", "calls", "cached_calls"), map(int, found.groups())))
    e4 = cfg["experiments"]["e4"]
    e4["runs"] = int(frame["run"].nunique())
    questions = subsample(load_questions(cfg, "test"), e4["num_questions"], cfg["seed"])
    report(cfg, add_metrics(frame), questions, totals, started, manual_check=False)


def main() -> None:
    started = time.time()
    cfg = init()
    e4 = cfg["experiments"]["e4"]
    parser = argparse.ArgumentParser(description="E4: якість генерації")
    parser.add_argument("--pregenerate", nargs="+", metavar="CONFIG",
                        help="лише згенерувати відповіді вказаних конфігурацій у кеш")
    parser.add_argument("--runs", type=int, help="перевизначити experiments.e4.runs")
    parser.add_argument("--recompute", action="store_true",
                        help="перерахувати метрики й звіт зі збережених оцінок, без Gemini")
    args = parser.parse_args()
    if args.recompute:
        recompute(cfg, started)
        return
    if args.runs:
        e4["runs"] = args.runs
    llm = LLMClient(cfg, cache_enabled=True)
    questions = subsample(load_questions(cfg, "test"), e4["num_questions"], cfg["seed"])
    if args.pregenerate:
        generate(cfg, llm, questions, args.pregenerate)
        log.info("Згенеровано в кеш: %s", llm.totals)
        return
    frame = generate(cfg, llm, questions)
    frame.to_csv(results_dir(cfg) / "e4_answers_raw.csv", index=False, encoding="utf-8-sig")
    frame = add_metrics(judge(cfg, llm, frame))
    report(cfg, frame, questions, llm.totals, started)


if __name__ == "__main__":
    main()
