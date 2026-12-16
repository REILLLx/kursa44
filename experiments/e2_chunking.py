"""E2. Вплив чанкінгу: section проти fixed 64–512 слів, add_title увімк./вимк."""
from __future__ import annotations

import time

import pandas as pd
from tqdm import tqdm

from experiments import plots
from experiments.common import init, load_best, load_questions, md_table, results_dir, write_section
from experiments.metrics import retrieval_scores
from src import indexing
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever


def plot(test: pd.DataFrame, sizes: list[int], path) -> None:
    """Recall@5 на test: fixed за розмірами вікна + рівень чанкінгу за секціями."""
    series = {}
    for method in ("dense", "hybrid"):
        for add_title, label in ((True, "із заголовками"), (False, "без заголовків")):
            part = test[(test["strategy"] == "fixed") & (test["method"] == method)
                        & (test["add_title"] == add_title)]
            series[f"fixed, {method}, {label}"] = part["recall@5"].tolist()
    section = test[(test["strategy"] == "section") & test["add_title"]].set_index("method")["recall@5"]
    if abs(section["dense"] - section["hybrid"]) < 1e-9:
        baselines = {"за секціями (dense і hybrid однаково)": section["dense"]}
    else:
        baselines = {f"за секціями, {m}": section[m] for m in ("dense", "hybrid")}
    plots.lines(path, sizes, series, "E2. Recall@5 залежно від розміру чанка (test)",
                "Розмір вікна, слів", "Recall@5", xticks=sizes, baselines=baselines)


def main() -> None:
    started = time.time()
    cfg = init()
    out = results_dir(cfg)
    e2 = cfg["experiments"]["e2"]
    best = load_best(cfg)
    model = best["dense_model"] or cfg["embeddings"]["default"]
    stem = cfg["bm25"]["stem_prefix"] if best["stem_prefix"] is None else best["stem_prefix"]
    weight = cfg["hybrid"]["weight_dense"] if best["weight_dense"] is None else best["weight_dense"]
    questions = load_questions(cfg, answerable_only=True)
    k = cfg["retrieval"]["k"]

    variants = [("section", None)] + [("fixed", size) for size in e2["fixed_sizes"]]
    rows = []
    for strategy, size in tqdm(variants, desc="E2"):
        params = {"strategy": strategy}
        if size:
            params.update(fixed_size=size, overlap=e2["overlap"])
        chunks = indexing.load_chunks(cfg, **params)
        for add_title in (True, False):
            dense = DenseRetriever(chunks, model, cfg, add_title)
            bm25 = BM25Retriever(chunks, stem, add_title, cfg["bm25"]["k1"], cfg["bm25"]["b"])
            hybrid = HybridRetriever(bm25, dense, cfg["hybrid"]["rrf_k"], cfg["hybrid"]["candidates"],
                                     cfg["hybrid"]["weight_bm25"], weight)
            for method, retriever in (("dense", dense), ("hybrid", hybrid)):
                scored = []
                for q in questions:
                    found = retriever.retrieve(q["question"], 10)
                    ranked = [r.chunk.section_ids for r in found]
                    scored.append({
                        "split": q["split"],
                        **retrieval_scores(ranked, q["gold_sections"], q["type"] == "multi_section"),
                        "context_words": sum(len(r.chunk.text.split()) for r in found[:k])})
                means = pd.DataFrame(scored).groupby("split").mean()
                for split in ("dev", "test"):
                    rows.append({
                        "strategy": strategy, "size": size or "", "add_title": add_title,
                        "method": method, "split": split, "chunks": len(chunks),
                        "sections_per_chunk": sum(len(c.section_ids) for c in chunks) / len(chunks),
                        **means.loc[split].to_dict()})

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "e2_chunking.csv", index=False, encoding="utf-8-sig")

    def variant_name(row) -> str:
        return "section" if row["strategy"] == "section" else f"fixed {row['size']}"

    frame["варіант"] = frame.apply(variant_name, axis=1)
    dev, test = (frame[frame["split"] == s] for s in ("dev", "test"))
    chosen = dev.sort_values(["recall@5", "mrr@10"], ascending=False).iloc[0]
    final = test[(test["варіант"] == chosen["варіант"]) & (test["add_title"] == chosen["add_title"])
                 & (test["method"] == chosen["method"])].iloc[0]

    plot(test, e2["fixed_sizes"], out / "figures" / "e2_recall_by_size.png")

    table = test[["варіант", "add_title", "method", "chunks", "sections_per_chunk", "recall@1",
                  "recall@5", "mrr@10", "context_words"]].rename(columns={
                      "add_title": "заголовки", "method": "метод", "chunks": "чанків",
                      "sections_per_chunk": "секцій/чанк", "context_words": "слів у топ-k"})
    table = table.assign(заголовки=table["заголовки"].map({True: "так", False: "ні"}))
    best_dev = f"{chosen['варіант']}, {chosen['method']}, заголовки {'так' if chosen['add_title'] else 'ні'}"
    titles = test.groupby("add_title")["recall@5"].mean()
    text = f"""## E2. Чанкінг

Dense-модель: `{model}`; overlap {e2['overlap']:.0%}; питань з відповіддю: dev і test окремо.
Обрано за dev: **{best_dev}** (dev Recall@5 = {chosen['recall@5']:.3f}); на test для неї
Recall@5 = {final['recall@5']:.3f}, MRR@10 = {final['mrr@10']:.3f}.

{md_table(table)}

Середній Recall@5 на test із заголовками — {titles.get(True):.3f}, без заголовків — {titles.get(False):.3f}.
Застереження щодо порівняння: великі чанки покривають більше секцій (колонка «секцій/чанк») і
передають моделі більше тексту («слів у топ-k»), тому їхній Recall@{k} вищий частково з цієї причини.

Графік: `figures/e2_recall_by_size.png`."""
    write_section(cfg, "e2", text, started)
    print(table.to_string(index=False))
    print("обрано за dev:", best_dev)


if __name__ == "__main__":
    main()
