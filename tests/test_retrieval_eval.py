from __future__ import annotations

import pytest

from wilddoc.retrieval import evaluate_retrieval_rows


def test_evaluate_retrieval_rows_basic():
    rows = [
        {
            "image_name": "img1",
            "topk_list": "['img1', 'img2', 'img3']",
        },
        {
            "image_name": "img2",
            "topk_list": "[('img3', 0.9), ('img2', 0.8), ('img1', 0.7)]",
        },
        {
            "image_name": "img3",
            "topk_list": "['img4', 'img5', 'img6']",
        },
    ]

    m = evaluate_retrieval_rows(rows, k=3)
    # top1 correct: only row1 => 1/3
    assert m["top1_acc"] == pytest.approx(1.0 / 3.0, rel=1e-6)
    # top3 correct: row1 + row2 => 2/3
    assert m["topk_acc"] == pytest.approx(2.0 / 3.0, rel=1e-6)
    assert m["total"] == 3.0


def test_evaluate_retrieval_rows_empty():
    m = evaluate_retrieval_rows([], k=5)
    assert m["top1_acc"] == 0.0
    assert m["topk_acc"] == 0.0
    assert m["total"] == 0.0

