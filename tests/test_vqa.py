from __future__ import annotations

from types import SimpleNamespace

import os
from pathlib import Path

import pytest

from wilddoc.vqa import VQAModel, evaluate_vqa_predictions


class FakeResponses:
    def __init__(self, text: str):
        self._text = text

    def create(self, model, input):
        # Return an object shaped like the OpenAI Responses API return used in the notebook
        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    content=[
                        SimpleNamespace(text=self._text),
                    ]
                )
            ]
        )


class FakeOpenAIClient:
    def __init__(self, text: str):
        self.responses = FakeResponses(text=text)


def test_vqa_answer_image_path_uses_client_and_returns_text(tmp_path):
    img_path = tmp_path / "img.jpg"
    img_path.write_bytes(b"fake")

    client = FakeOpenAIClient(text="Answer: 3")
    model = VQAModel(model_name="gpt-4o-mini", client=client)

    out = model.answer_image_path(img_path, "How many bars?")
    assert out == "3"


def test_vqa_from_env_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        VQAModel.from_env()


def test_evaluate_vqa_predictions_supports_list_gold():
    rows = [
        {"pred_answer": "Organizing committee", "answer": "['the organizing committee', 'Organizing committee']"},
        {"pred_answer": "No", "answer": "No"},
        {"pred_answer": "Wrong", "answer": "Right"},
    ]

    scores = evaluate_vqa_predictions(rows)
    assert scores["em"] == pytest.approx(2.0 / 3.0, rel=1e-6)
    assert 0.0 <= scores["f1"] <= 1.0

