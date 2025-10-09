from __future__ import annotations

from types import SimpleNamespace

import scripts.ask_doc as ask_doc


class FakeVQAModel:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def answer_image_path(self, image_path: str, question: str) -> str:
        return f"answer-for:{image_path}|{question}|{self.model_name}"


def test_ask_document_calls_vqa_from_env(monkeypatch):
    def fake_from_env(model_name: str = "gpt-4o-mini"):
        return FakeVQAModel(model_name=model_name)

    monkeypatch.setattr(ask_doc.VQAModel, "from_env", staticmethod(fake_from_env))

    out = ask_doc.ask_document(
        image_path="demo.jpg",
        question="What is the due date?",
        model_name="gpt-4o-mini",
    )
    assert out == "answer-for:demo.jpg|What is the due date?|gpt-4o-mini"


def test_main_prints_answer(monkeypatch, capsys):
    monkeypatch.setattr(
        ask_doc,
        "ask_document",
        lambda image_path, question, model_name: "42",
    )
    monkeypatch.setattr(
        ask_doc.argparse.ArgumentParser,
        "parse_args",
        lambda self: SimpleNamespace(
            image="x.jpg",
            question="How many items?",
            model="gpt-4o-mini",
        ),
    )

    ask_doc.main()
    captured = capsys.readouterr()
    assert captured.out.strip() == "42"

