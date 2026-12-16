## Середовище

- Дата: 2026-12-15
- ОС: Windows 11 (10.0.26300); Python 3.13.0
- CPU: Intel64 Family 6 Model 170 Stepping 4, GenuineIntel, ядер 14 / потоків 18; RAM 31 ГБ
- GPU: немає (обчислення на CPU)
- Бібліотеки: torch 2.15.0, sentence-transformers 6.3.0, transformers 5.27.1, faiss-cpu 1.16.1, rank-bm25 0.2.2, google-genai 3.9.0, aiogram 3.34.0, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, scikit-learn 1.7.2
- Gemini: агент — `gemini-3.5-flash-lite`, суддя — `gemini-3.1-flash-lite`
- Ембедінги: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `intfloat/multilingual-e5-small`, `intfloat/multilingual-e5-base`; reranker `BAAI/bge-reranker-v2-m3`
- seed: 42

## Дані

Документів: 31; секцій: 196; чанків (стратегія section): 196; слів: 14171.

| тип | dev | test | разом |
|---|---|---|---|
| factual | 17 | 33 | 50 |
| procedural | 15 | 30 | 45 |
| multi_section | 7 | 13 | 20 |
| out_of_scope | 5 | 10 | 15 |
| no_answer | 6 | 14 | 20 |

## Графіки

- `figures/e1_recall.png` — Recall@1/3/5 за методами пошуку
- `figures/e1_quality_latency.png` — MRR@10 проти латентності
- `figures/e1_by_type.png` — Recall@5 за типом питання
- `figures/e2_recall_by_size.png` — Recall@5 від розміру чанка
- `figures/e3_train_loss.png` — train loss по кроках
- `figures/e3_val_loss.png` — val loss по епохах
- `figures/e3_val_recall.png` — val Recall@5 по епохах
- `figures/e3_recall5.png` — Recall@5: базові та донавчена моделі
- `figures/e3_mrr.png` — MRR@10: базові та донавчена моделі
- `figures/e4_correctness.png` — правильність відповідей
- `figures/e4_faithfulness.png` — faithfulness і citation_ok
- `figures/e4_hallucination.png` — галюцинації на no_answer
- `figures/e4_refusals.png` — правильність відмов
- `figures/e4_latency.png` — латентність
- `figures/e4_tokens.png` — токени

## Витрати

Унікальних викликів Gemini в кеші: 703; токени: вхід 991654, вихід 146512.

Час виконання кроків останнього запуску run_all (повторні кроки беруть відповіді з кешу):

- pairs: 0.0 хв
- e1: 17.9 хв
- e3: 11.8 хв
- e2: 1.2 хв
- e4: 63.8 хв
- e5: 6.5 хв
- validate: 0.0 хв
- mock_db: 0.0 хв
