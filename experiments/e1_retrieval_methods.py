"""E1. Порівняння методів пошуку. Підбір параметрів — на dev, фінальні цифри — на test."""
from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import psutil
from tqdm import tqdm

from experiments import plots
from experiments.common import (init, load_questions, md_table, results_dir, write_section)
from experiments.metrics import retrieval_scores
from src import indexing
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever, Retriever

SHORT = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "MiniLM-L12",
    "intfloat/multilingual-e5-small": "e5-small",
    "intfloat/multilingual-e5-base": "e5-base",
    "BAAI/bge-m3": "bge-m3",
}
TYPE_UA = {"factual": "фактичні", "procedural": "процедурні", "multi_section": "кілька секцій"}


def evaluate(retriever: Retriever, questions: list[dict[str, Any]], ks: list[int],
             name: str) -> pd.DataFrame:
    retriever.retrieve("прогрів", 3)
    rows = []
    for q in tqdm(questions, desc=name, leave=False):
        found, timings = retriever.retrieve_timed(q["question"], max(ks))
        ranked = [r.chunk.section_ids for r in found]
        rows.append({"method": name, "qid": q["qid"], "type": q["type"],
                     **retrieval_scores(ranked, q["gold_sections"], q["type"] == "multi_section", ks),
                     "latency_ms": sum(timings.values()),
                     **{f"ms_{k}": v for k, v in timings.items()},
                     "top5": " ".join(ranked[i][0] for i in range(min(5, len(ranked))))})
    return pd.DataFrame(rows)


def main() -> None:
    started = time.time()
    cfg = init()
    out = results_dir(cfg)
    ks = cfg["experiments"]["e1"]["ks"]
    dev = load_questions(cfg, "dev", answerable_only=True)
    test = load_questions(cfg, "test", answerable_only=True)
    chunks = indexing.load_chunks(cfg, strategy="section")
    add_title = cfg["chunking"]["add_title"]
    k1, b = cfg["bm25"]["k1"], cfg["bm25"]["b"]

    def bm25(stem: int) -> BM25Retriever:
        return BM25Retriever(chunks, stem, add_title, k1, b)

    models = list(cfg["experiments"]["e1"]["dense_models"])
    if cfg["experiments"]["e1"]["include_bge_m3"]:
        models.append("BAAI/bge-m3")
    dense = {m: DenseRetriever(chunks, m, cfg, add_title) for m in models}

    dev_rows = []

    def dev_score(retriever: Retriever, name: str, **params: Any) -> tuple[float, float]:
        frame = evaluate(retriever, dev, ks, name)
        score = (frame["recall@5"].mean(), frame["mrr@10"].mean())
        dev_rows.append({"config": name, **params, "recall@5": score[0], "mrr@10": score[1]})
        return score

    stems = {s: dev_score(bm25(s), f"BM25 stem {s}", stem=s) for s in (0, 5, 6)}
    best_stem = max(stems, key=stems.get)
    dense_dev = {m: dev_score(dense[m], f"Dense {SHORT[m]}", model=m) for m in models}
    best_model = max(dense_dev, key=dense_dev.get)

    def hybrid(weight_dense: float) -> HybridRetriever:
        h = cfg["hybrid"]
        return HybridRetriever(bm25(best_stem), dense[best_model], h["rrf_k"], h["candidates"],
                               h["weight_bm25"], weight_dense)

    weights = {w: dev_score(hybrid(w), f"Hybrid w_dense={w}", weight_dense=w)
               for w in (0.5, 1.0, 2.0, 3.0)}
    best_weight = max(weights, key=weights.get)
    pd.DataFrame(dev_rows).to_csv(out / "e1_dev.csv", index=False, encoding="utf-8-sig")

    r = cfg["reranker"]
    reranked = RerankRetriever(hybrid(best_weight), r["model"], r["n_candidates"], r["max_length"],
                               add_title)

    configs: list[tuple[str, Retriever]] = [("BM25 (stem 0)", bm25(0)), ("BM25 (stem 5)", bm25(5))]
    configs += [(f"Dense {SHORT[m]}", dense[m]) for m in models]
    configs += [("Hybrid", hybrid(best_weight)), ("Hybrid + reranker", reranked)]
    frames = [evaluate(retriever, test, ks, name) for name, retriever in configs]
    per_query = pd.concat(frames, ignore_index=True)
    per_query.to_csv(out / "e1_per_query.csv", index=False, encoding="utf-8-sig")

    names = [n for n, _ in configs]
    metric_cols = [f"recall@{k}" for k in ks] + ["mrr@10", "ndcg@10"]
    grouped = per_query.groupby("method", sort=False)
    table = grouped[metric_cols].mean().loc[names]
    table["p50, мс"] = grouped["latency_ms"].median().loc[names]
    table["p95, мс"] = grouped["latency_ms"].quantile(0.95).loc[names]
    table = table.reset_index().rename(columns={"method": "метод"})
    table.to_csv(out / "e1_retrieval.csv", index=False, encoding="utf-8-sig")

    by_type = per_query.pivot_table(index="method", columns="type", values="recall@5").loc[names]
    by_type = by_type.rename(columns=TYPE_UA).reset_index().rename(columns={"method": "метод"})
    by_type.to_csv(out / "e1_by_type.csv", index=False, encoding="utf-8-sig")

    figures = out / "figures"
    plots.grouped_bars(figures / "e1_recall.png", names,
                       {f"Recall@{k}": table[f"recall@{k}"] for k in (1, 3, 5)},
                       "E1. Якість пошуку на тестовій вибірці", "Recall")
    plots.scatter(figures / "e1_quality_latency.png",
                  list(zip(names, table["p50, мс"].clip(lower=0.1), table["mrr@10"])),
                  "E1. Якість проти латентності", "Медіанна латентність запиту, мс (лог. шкала)",
                  "MRR@10")
    types = [c for c in by_type.columns if c != "метод"]
    plots.grouped_bars(figures / "e1_by_type.png", names, {t: by_type[t] for t in types},
                       "E1. Recall@5 за типом питання", "Recall@5")

    index_kb = {SHORT[m]: dense[m].index.ntotal * dense[m].index.d * 4 / 1024 for m in models}
    rss = psutil.Process().memory_info().rss / 2**20
    best = {"mode": "hybrid_rerank", "dense_model": best_model, "stem_prefix": best_stem,
            "weight_dense": best_weight}
    hybrid_dev = weights[best_weight]
    rerank_dev = evaluate(reranked, dev, ks, "rerank dev")
    rerank_score = (rerank_dev["recall@5"].mean(), rerank_dev["mrr@10"].mean())
    if rerank_score < hybrid_dev:
        best["mode"] = "hybrid"
    if dense_dev[best_model] > max(hybrid_dev, rerank_score):
        best["mode"] = "dense"
    (out / "best_retriever.json").write_text(json.dumps(best, ensure_ascii=False, indent=2),
                                             encoding="utf-8")

    top = table.loc[table["recall@5"].idxmax()]
    top_mrr = table.loc[table["mrr@10"].idxmax()]
    text = f"""## E1. Методи пошуку

Тестова вибірка: {len(test)} питань з відповіддю в базі; {len(chunks)} чанків (стратегія section).
Параметри підібрані на dev ({len(dev)} питань): stem BM25 = {best_stem}, dense = {SHORT[best_model]},
вага dense в RRF = {best_weight}; reranker = `{r['model']}`, кандидатів {r['n_candidates']}.

{md_table(table)}

Recall@5 за типом питання:

{md_table(by_type)}

Найвищий Recall@5 — {top['метод']} ({top['recall@5']:.3f}), найвищий MRR@10 — {top_mrr['метод']}
({top_mrr['mrr@10']:.3f}). BM25 зі stem 5: Recall@5 = {table.set_index('метод').at['BM25 (stem 5)', 'recall@5']:.3f}.
Медіанна латентність Hybrid + reranker на CPU — {table.set_index('метод').at['Hybrid + reranker', 'p50, мс']:.0f} мс.
Конфігурація для E4/E5 (обрана за dev): **{best['mode']}**.

Розмір FAISS-індексу, КіБ: {", ".join(f"{n} — {v:.0f}" for n, v in index_kb.items())}.
RSS процесу з усіма завантаженими моделями: {rss:.0f} МіБ.

Графіки: `figures/e1_recall.png` (Recall@1/3/5), `figures/e1_quality_latency.png`,
`figures/e1_by_type.png`."""
    write_section(cfg, "e1", text, started)
    print(table.to_string(index=False))
    print("best:", best)


if __name__ == "__main__":
    main()
