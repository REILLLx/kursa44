"""E3. Донавчання multilingual-e5-small на доменних парах (MultipleNegativesRankingLoss).

python -m experiments.e3_finetune_embeddings --generate-pairs [--force]   # пари через Gemini
python -m experiments.e3_finetune_embeddings                              # навчання та оцінювання

Навчання відновлюване: для seed'а з готовим train_log.json повторно не запускається (--force).
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from experiments import plots
from experiments.common import (best_retriever, init, load_best, load_questions, md_table,
                                results_dir, write_section)
from experiments.metrics import retrieval_scores
from src import indexing, prompts
from src.config import resolve, seed_everything
from src.kb import Section, load_sections
from src.llm import LLMClient
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from src.text_utils import normalize

log = logging.getLogger("e3")
SECTIONS_PER_CALL = 4
METRICS = ["recall@1", "recall@5", "mrr@10", "ndcg@10"]



def request_pairs(cfg: dict[str, Any], llm: LLMClient, sections: list[Section]) -> list[dict[str, str]]:
    per_section = cfg["experiments"]["e3"]["pairs_per_section"]
    rows: list[dict[str, str]] = []
    for start in tqdm(range(0, len(sections), SECTIONS_PER_CALL), desc="генерація пар"):
        batch = sections[start:start + SECTIONS_PER_CALL]
        text = "\n\n".join(f"### {s.section_id}\n{s.doc_title} — {s.heading}\n{s.text}" for s in batch)
        wanted = {s.section_id for s in batch}
        result = llm.generate(
            [{"role": "user", "content": text}], system=prompts.PAIRS_SYSTEM.format(n=per_section),
            temperature=0.9, seed=cfg["seed"], response_schema=prompts.PAIRS_SCHEMA)
        try:
            items = json.loads(result.text)["items"]
        except (json.JSONDecodeError, KeyError, TypeError):
            log.warning("Некоректна відповідь для %s…, пакет пропущено", batch[0].section_id)
            continue
        for item in items:
            if item.get("section_id") in wanted:
                rows += [{"query": q.strip(), "section_id": item["section_id"]}
                         for q in item.get("queries", [])[:per_section + 1] if q.strip()]
    return rows


def filter_leaks(cfg: dict[str, Any], rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Прибрати дублікати та запити, надто схожі на питання тестового набору."""
    e3 = cfg["experiments"]["e3"]
    model = e3["base_model"]
    query_prefix, _ = indexing.prefixes(cfg, model)
    questions = [q["question"] for q in load_questions(cfg)]
    pair_vectors = indexing.encode(model, [query_prefix + r["query"] for r in rows])
    question_vectors = indexing.encode(model, [query_prefix + q for q in questions])
    leak = (pair_vectors @ question_vectors.T).max(axis=1)
    question_texts = {normalize(q).strip(" ?!.") for q in questions}

    kept: list[int] = []
    seen: set[str] = set()
    stats = {"згенеровано": len(rows), "відфільтровано: схожі на тестові": 0,
             "відфільтровано: дублікати": 0}
    for i, row in enumerate(rows):
        key = normalize(row["query"]).strip(" ?!.")
        if leak[i] > e3["leak_threshold"] or key in question_texts:
            stats["відфільтровано: схожі на тестові"] += 1
        elif key in seen or (kept and float((pair_vectors[kept] @ pair_vectors[i]).max()) > 0.98):
            stats["відфільтровано: дублікати"] += 1
        else:
            kept.append(i)
            seen.add(key)
    stats["залишилось"] = len(kept)
    return [rows[i] for i in kept], stats


def generate_pairs(cfg: dict[str, Any], force: bool) -> None:
    path = resolve(cfg["paths"]["train_pairs"])
    if path.exists() and not force:
        log.info("%s уже існує — пропускаю генерацію (--force для повторної)", path)
        return
    llm = LLMClient(cfg, cache_enabled=True)
    rows = request_pairs(cfg, llm, load_sections(resolve(cfg["paths"]["kb_dir"])))
    rows, stats = filter_leaks(cfg, rows)
    val = set(random.Random(cfg["seed"]).sample(
        range(len(rows)), round(len(rows) * cfg["experiments"]["e3"]["val_ratio"])))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, row in enumerate(rows):
            fh.write(json.dumps({**row, "split": "val" if i in val else "train"}, ensure_ascii=False) + "\n")
    stats.update({"train": len(rows) - len(val), "val": len(val), "модель Gemini": llm.cfg["chat_model"],
                  "поріг косинусної схожості": cfg["experiments"]["e3"]["leak_threshold"]})
    (results_dir(cfg) / "e3_leak_filter.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Пари: %s", stats)



def make_batches(pairs: list[dict[str, str]], size: int, rng: random.Random) -> list[list[dict[str, str]]]:
    """Пакети без повторів секції: інакше in-batch negative збігався б з правильною відповіддю."""
    remaining = pairs[:]
    rng.shuffle(remaining)
    batches = []
    while remaining:
        batch, used, rest = [], set(), []
        for pair in remaining:
            if len(batch) < size and pair["section_id"] not in used:
                batch.append(pair)
                used.add(pair["section_id"])
            else:
                rest.append(pair)
        remaining = rest
        if len(batch) > 1:
            batches.append(batch)
    return batches


def val_recall(model: Any, pairs: list[dict[str, str]], chunk_texts: list[str],
               chunk_sections: list[str], prefixes: tuple[str, str], k: int = 5) -> float:
    query_prefix, passage_prefix = prefixes
    options = {"normalize_embeddings": True, "show_progress_bar": False, "batch_size": 32}
    corpus = model.encode([passage_prefix + t for t in chunk_texts], **options)
    queries = model.encode([query_prefix + p["query"] for p in pairs], **options)
    top = np.argsort(-(queries @ corpus.T), axis=1)[:, :k]
    return float(np.mean([p["section_id"] in {chunk_sections[i] for i in row}
                          for p, row in zip(pairs, top)]))


def train_seed(cfg: dict[str, Any], seed: int, folder: Path, train: list[dict[str, str]],
               val: list[dict[str, str]]) -> dict[str, Any]:
    import torch
    from sentence_transformers import SentenceTransformer, losses
    from transformers import get_linear_schedule_with_warmup

    e3 = cfg["experiments"]["e3"]
    seed_everything(seed)
    model = SentenceTransformer(e3["base_model"], device="cuda" if torch.cuda.is_available() else "cpu")
    prefixes = indexing.prefixes(cfg, e3["base_model"])
    query_prefix, passage_prefix = prefixes

    chunks = indexing.load_chunks(cfg, strategy="section")
    chunk_texts = [c.indexed_text(cfg["chunking"]["add_title"]) for c in chunks]
    chunk_sections = [c.section_ids[0] for c in chunks]
    passages: dict[str, str] = {}
    for sid, text in zip(chunk_sections, chunk_texts):
        passages.setdefault(sid, text)

    loss_fn = losses.MultipleNegativesRankingLoss(model)

    def batch_loss(batch: list[dict[str, str]]):
        features = [model.preprocess([query_prefix + p["query"] for p in batch]),
                    model.preprocess([passage_prefix + passages[p["section_id"]] for p in batch])]
        features = [{k: v.to(model.device) if hasattr(v, "to") else v for k, v in f.items()}
                    for f in features]
        return loss_fn(features, None)

    rng = random.Random(seed)
    val_batches = make_batches(val, e3["batch_size"], random.Random(cfg["seed"]))

    def validate(epoch: int) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            loss = float(np.mean([batch_loss(b).item() for b in val_batches]))
        return {"epoch": epoch, "val_loss": loss,
                "val_recall@5": val_recall(model, val, chunk_texts, chunk_sections, prefixes)}

    steps_per_epoch = len(make_batches(train, e3["batch_size"], random.Random(seed)))
    total = steps_per_epoch * e3["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(e3["lr"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * e3["warmup_ratio"]), total)

    started = time.time()
    epochs = [validate(0)]
    steps: list[dict[str, float]] = []
    best, stale = -1.0, 0
    for epoch in range(1, e3["epochs"] + 1):
        model.train()
        for batch in tqdm(make_batches(train, e3["batch_size"], rng), desc=f"seed {seed}, епоха {epoch}"):
            loss = batch_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            steps.append({"step": len(steps) + 1, "epoch": epoch, "train_loss": loss.item()})
        epochs.append(validate(epoch))
        log.info("seed %d: %s", seed, epochs[-1])
        score = epochs[-1]["val_recall@5"]
        if score >= best:
            stale = 0 if score > best else stale + 1
            best = score
            model.save(str(folder))
        else:
            stale += 1
        if stale >= e3["patience"]:
            log.info("Early stopping на епосі %d", epoch)
            break
    record = {"seed": seed, "best_val_recall@5": best, "train_time_s": time.time() - started,
              "steps": steps, "epochs": epochs, "train_pairs": len(train), "val_pairs": len(val)}
    (folder / "train_log.json").write_text(json.dumps(record), encoding="utf-8")
    return record



def evaluate(retriever: Retriever, questions: list[dict[str, Any]]) -> dict[str, float]:
    rows = []
    for q in questions:
        ranked = [r.chunk.section_ids for r in retriever.retrieve(q["question"], 10)]
        rows.append(retrieval_scores(ranked, q["gold_sections"], q["type"] == "multi_section"))
    return pd.DataFrame(rows)[METRICS].mean().to_dict()


def update_best(cfg: dict[str, Any], chunks: list) -> str:
    """Чи замінює донавчена модель вибір E1 (порівняння лише на dev)."""
    dev = load_questions(cfg, "dev", answerable_only=True)
    best = load_best(cfg)
    name = cfg["paths"]["finetuned_model"]
    if best["dense_model"] == name:
        return "Конфігурація E4/E5 уже використовує донавчену модель."
    current = evaluate(best_retriever(cfg, chunks), dev)
    previous = best["dense_model"] or cfg["embeddings"]["default"]
    path = results_dir(cfg) / "best_retriever.json"
    original = path.read_text(encoding="utf-8") if path.exists() else None
    path.write_text(json.dumps({**best, "dense_model": name}, ensure_ascii=False, indent=2), encoding="utf-8")
    candidate = evaluate(best_retriever(cfg, chunks), dev)
    old, new = ((m["recall@5"], m["mrr@10"]) for m in (current, candidate))
    verdict = (f"На dev ({best['mode']}): донавчена модель Recall@5 = {new[0]:.3f}, MRR@10 = {new[1]:.3f}; "
               f"`{previous}` — {old[0]:.3f} і {old[1]:.3f}. ")
    if new > old:
        return verdict + "Для E4/E5 обрано донавчену модель."
    if original is None:
        path.unlink()
    else:
        path.write_text(original, encoding="utf-8")
    return verdict + "Для E4/E5 залишено вибір E1."


def plot_train_loss(records: list[dict[str, Any]], path: Path) -> None:
    """Без останнього (неповного) пакета кожної епохи: з кількома парами loss там майже 0."""
    series = {}
    for record in records:
        last = {s["epoch"]: s["step"] for s in record["steps"]}
        series[f"seed {record['seed']}"] = [s["train_loss"] for s in record["steps"]
                                            if s["step"] != last[s["epoch"]]]
    longest = max(map(len, series.values()))
    plots.lines(path, list(range(1, longest + 1)), series, "E3. Функція втрат на навчанні",
                "Крок навчання (повні пакети)", "Train loss (MNRL)")


def run(cfg: dict[str, Any], force: bool) -> None:
    started = time.time()
    e3 = cfg["experiments"]["e3"]
    out = results_dir(cfg)
    pairs = [json.loads(line) for line in
             resolve(cfg["paths"]["train_pairs"]).read_text(encoding="utf-8").splitlines()]
    train = [p for p in pairs if p["split"] == "train"]
    val = [p for p in pairs if p["split"] == "val"]
    if e3["max_pairs"]:
        train = random.Random(cfg["seed"]).sample(train, min(e3["max_pairs"], len(train)))

    final = resolve(cfg["paths"]["finetuned_model"])
    base_prefixes = cfg["embeddings"]["models"][e3["base_model"]]
    records, folders = [], {}
    for seed in e3["seeds"]:
        folder = final.parent / f"{final.name}-seed{seed}"
        if (folder / "train_log.json").exists() and not force:
            records.append(json.loads((folder / "train_log.json").read_text(encoding="utf-8")))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            records.append(train_seed(cfg, seed, folder, train, val))
        folders[seed] = folder
        cfg["embeddings"]["models"][str(folder)] = base_prefixes

    chosen = max(records, key=lambda r: r["best_val_recall@5"])["seed"]
    shutil.rmtree(final, ignore_errors=True)
    shutil.copytree(folders[chosen], final)

    log_rows = []
    for record in records:
        log_rows += [{"seed": record["seed"], "kind": "step", **s} for s in record["steps"]]
        log_rows += [{"seed": record["seed"], "kind": "epoch", **e} for e in record["epochs"]]
    pd.DataFrame(log_rows).to_csv(out / "e3_training_log.csv", index=False, encoding="utf-8-sig")

    chunks = indexing.load_chunks(cfg, strategy="section")
    add_title = cfg["chunking"]["add_title"]
    best = load_best(cfg)
    stem = cfg["bm25"]["stem_prefix"] if best["stem_prefix"] is None else best["stem_prefix"]
    weight = cfg["hybrid"]["weight_dense"] if best["weight_dense"] is None else best["weight_dense"]
    bm25 = BM25Retriever(chunks, stem, add_title, cfg["bm25"]["k1"], cfg["bm25"]["b"])
    test = load_questions(cfg, "test", answerable_only=True)
    choice = update_best(cfg, chunks)

    models = [("e5-small (базова)", e3["base_model"], 0)]
    models += [("e5-small донавчена", str(folders[s]), s) for s in e3["seeds"]]
    models += [("e5-base (базова)", e3["compare_model"], 0)]
    rows = []
    for label, name, seed in models:
        dense = DenseRetriever(chunks, name, cfg, add_title)
        hybrid = HybridRetriever(bm25, dense, cfg["hybrid"]["rrf_k"], cfg["hybrid"]["candidates"],
                                 cfg["hybrid"]["weight_bm25"], weight)
        for method, retriever in (("dense", dense), ("hybrid", hybrid)):
            rows.append({"model": label, "method": method, "seed": seed, **evaluate(retriever, test)})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "e3_finetune_runs.csv", index=False, encoding="utf-8-sig")

    order = list(dict.fromkeys(frame["model"]))
    grouped = frame.groupby(["model", "method"], sort=False)[METRICS]
    mean, std = grouped.mean(), grouped.std().fillna(0)
    table = pd.concat([mean.add_suffix("_mean"), std.add_suffix("_std")], axis=1).reset_index()
    table.to_csv(out / "e3_finetune.csv", index=False, encoding="utf-8-sig")

    figures = out / "figures"
    plot_train_loss(records, figures / "e3_train_loss.png")
    for key, filename, title, ylabel in (
            ("val_loss", "e3_val_loss.png", "E3. Функція втрат на валідації", "Val loss"),
            ("val_recall@5", "e3_val_recall.png", "E3. Recall@5 на валідації по епохах", "Val Recall@5")):
        series = {f"seed {r['seed']}": [e[key] for e in r["epochs"]] for r in records}
        epochs = list(range(max(map(len, series.values()))))
        plots.lines(figures / filename, epochs, series, title, "Епоха (0 — до навчання)", ylabel,
                    xticks=epochs)
    for metric, filename, title in (("recall@5", "e3_recall5.png", "Recall@5"),
                                    ("mrr@10", "e3_mrr.png", "MRR@10")):
        plots.grouped_bars(
            figures / filename, order,
            {m: [mean.at[(o, m), metric] for o in order] for m in ("dense", "hybrid")},
            f"E3. Базові та донавчена моделі: {title} (test)", title,
            errors={m: [std.at[(o, m), metric] for o in order] for m in ("dense", "hybrid")},
            value_labels=True)

    shown = pd.DataFrame([{"модель": o, "метод": m, **{
        metric: f"{mean.at[(o, m), metric]:.3f}" + (f" ± {std.at[(o, m), metric]:.3f}"
                                                    if o == "e5-small донавчена" else "")
        for metric in METRICS}} for o in order for m in ("dense", "hybrid")])
    leak_path = out / "e3_leak_filter.json"
    leak = json.loads(leak_path.read_text(encoding="utf-8")) if leak_path.exists() else {}
    delta = {m: mean.at[("e5-small донавчена", "dense"), m] - mean.at[("e5-small (базова)", "dense"), m]
             for m in ("recall@5", "mrr@10")}
    gap = mean.at[("e5-small донавчена", "dense"), "recall@5"] - mean.at[("e5-base (базова)", "dense"), "recall@5"]
    minutes = ", ".join(f"{r['train_time_s'] / 60:.1f}" for r in records)
    text = f"""## E3. Донавчання ембедінг-моделі

База: `{e3['base_model']}`; MultipleNegativesRankingLoss, batch {e3['batch_size']} (без повторів секції),
lr {e3['lr']}, епох до {e3['epochs']}, warmup {e3['warmup_ratio']:.0%}, early stopping за val Recall@5
(patience {e3['patience']}), seed'и {', '.join(map(str, e3['seeds']))}. Пар: train {len(train)}, val {len(val)}.
Час навчання по seed'ах, хв: {minutes}.

Фільтрація навчальних пар (захист від витоку тестового набору): {", ".join(f"{k} — {v}" for k, v in leak.items())}.

Тестова вибірка ({len(test)} питань), для донавченої — середнє ± std по {len(records)} запусках:

{md_table(shown)}

Зміна dense після донавчання: Recall@5 {delta['recall@5']:+.3f}, MRR@10 {delta['mrr@10']:+.3f}.
Різниця донавченої e5-small і базової e5-base за Recall@5: {gap:+.3f}.
Для агента збережено запуск seed {chosen} (найкращий val Recall@5) у `{cfg['paths']['finetuned_model']}`.
{choice}

На графіку train loss пропущено останній, неповний пакет кожної епохи (у CSV він є).
Графіки: `figures/e3_train_loss.png`, `e3_val_loss.png`, `e3_val_recall.png`, `e3_recall5.png`, `e3_mrr.png`."""
    write_section(cfg, "e3", text, started)
    print(shown.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: донавчання ембедінг-моделі")
    parser.add_argument("--generate-pairs", action="store_true", help="лише згенерувати пари")
    parser.add_argument("--force", action="store_true", help="перегенерувати / перенавчити")
    args = parser.parse_args()
    cfg = init()
    if args.generate_pairs:
        generate_pairs(cfg, args.force)
    else:
        run(cfg, args.force)


if __name__ == "__main__":
    main()
