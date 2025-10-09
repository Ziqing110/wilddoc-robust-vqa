from __future__ import annotations

import pytest

import torch

from wilddoc.retrieval import evaluate_retrieval_rows, run_retrieval_pipeline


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


def test_run_retrieval_pipeline_end_to_end():
    rows = [
        {"question": "q1", "image_name": "img1"},
        {"question": "q2", "image_name": "img2"},
    ]
    image_embeddings = {
        "img1": torch.tensor([1.0, 0.0]),
        "img2": torch.tensor([0.0, 1.0]),
    }

    def encode_text(question: str) -> torch.Tensor:
        return torch.tensor([1.0, 0.0]) if question == "q1" else torch.tensor([0.0, 1.0])

    pred_rows, metrics = run_retrieval_pipeline(
        rows=rows,
        encode_text=encode_text,
        image_embeddings=image_embeddings,
        question_key="question",
        image_name_key="image_name",
        k=2,
    )

    assert len(pred_rows) == 2
    assert pred_rows[0]["top1_pred"] == "img1"
    assert pred_rows[1]["top1_pred"] == "img2"
    assert metrics["top1_acc"] == pytest.approx(1.0, rel=1e-6)
    assert metrics["topk_acc"] == pytest.approx(1.0, rel=1e-6)

