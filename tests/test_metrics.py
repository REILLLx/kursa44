import math

import pandas as pd
import pytest

from experiments.e4_generation import add_metrics, error_category
from experiments.e5_dialogs import check_dialog
from experiments.metrics import cohen_kappa, mrr_at_k, ndcg_at_k, recall_at_k

RANKED = [["x"], ["a"], ["y"], ["b"], ["a"]]


def test_recall():
    assert recall_at_k(RANKED, ["a"], 1) == 0
    assert recall_at_k(RANKED, ["a"], 3) == 1
    assert recall_at_k(RANKED, ["a", "b"], 3, multi=True) == 0.5
    assert recall_at_k(RANKED, ["a", "b"], 5, multi=True) == 1
    assert recall_at_k(RANKED, ["a", "zz"], 3) == 1


def test_mrr_and_ndcg():
    assert mrr_at_k(RANKED, ["a"]) == 0.5
    assert mrr_at_k(RANKED, ["zz"]) == 0
    assert ndcg_at_k(RANKED, ["a"]) == pytest.approx(1 / math.log2(3))
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, ["a", "b"], multi=True) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0
    assert cohen_kappa([1, 1], [1, 1]) == 1


def row(**kwargs):
    base = {"type": "factual", "config": "rag", "gold": "a", "retrieved": "a b", "cited": "a",
            "status": "answered", "judge_correctness": 2, "judge_faithfulness": 1,
            "judge_refused": 0, "judge_fabricated": 0}
    return {**base, **kwargs}


def test_error_categories():
    cases = [row(), row(judge_correctness=0, retrieved="b"), row(judge_correctness=1),
             row(judge_correctness=0, status="no_info"), row(judge_faithfulness=0),
             row(type="no_answer", gold="", judge_fabricated=1),
             row(type="out_of_scope", gold="", judge_refused=1)]
    assert [error_category(pd.Series(c)) for c in cases] == [
        None, "retrieval_miss", "wrong_answer", "wrong_refusal", "fabrication", "fabrication", None]


def test_generation_metrics_apply_only_where_defined():
    frame = add_metrics(pd.DataFrame([
        row(config="no_rag", cited=""),
        row(type="no_answer", gold="", judge_refused=1),
    ]))
    assert pd.isna(frame.loc[0, "faithfulness"]) and pd.isna(frame.loc[0, "citation_ok"])
    assert frame.loc[1, "refusal_no_answer"] == 1 and frame.loc[1, "hallucination"] == 0
    assert pd.isna(frame.loc[1, "correctness"])


def test_dialog_checkpoints():
    checkpoints = {"expected_tools": ["check_outage"], "forbidden_tools": ["create_ticket"],
                   "must_mention": ["аварі"], "must_not": ["борщ"]}
    ok = check_dialog(checkpoints, ["check_outage"], "У районі Аварія")
    assert ok["success"] and ok["tool_precision"] == 1
    bad = check_dialog(checkpoints, ["create_ticket"], "борщ")
    assert not bad["success"] and bad["tool_recall"] == 0 and bad["forbidden_used"] == ["create_ticket"]


def test_refusal_on_answerable_question_scores_zero():
    from experiments.metrics import correctness_scores

    for qtype in ("factual", "procedural", "multi_section"):
        assert correctness_scores(qtype, 2, refused=1) == (0, 0)
        assert correctness_scores(qtype, 2, refused=0) == (2, 1)
        assert correctness_scores(qtype, 1, refused=0) == (1, 0)
    for qtype in ("no_answer", "out_of_scope"):
        assert correctness_scores(qtype, 2, refused=1) == (2, 1)
