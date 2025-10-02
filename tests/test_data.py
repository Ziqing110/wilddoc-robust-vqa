from __future__ import annotations

from pathlib import Path
from typing import Any

import os

from wilddoc import data as data_mod


class DummyImage:
    """Minimal stand-in for a PIL image with a .save method."""

    def save(self, path: os.PathLike[str] | str) -> None:  # type: ignore[override]
        Path(path).write_bytes(b"")  # create an empty file


def _make_fake_examples(n: int = 100) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for i in range(n):
        is_chart = (i % 2 == 0)
        idx = f"ChartQA-{i}" if is_chart else f"DocVQA-{i}"
        examples.append(
            {
                "index": idx,
                "image": DummyImage(),
                "question": f"question {i}",
                "answer": f"answer {i}",
            }
        )
    return examples


def test_prepare_wilddoc_subset_creates_csv_and_images(monkeypatch, tmp_path):
    examples = _make_fake_examples(120)

    def fake_load_dataset(name: str, split: str, streaming: bool):
        assert name == "ByteDance/WildDoc"
        assert split == "test"
        return examples

    # Patch the load_dataset symbol used inside wilddoc.data
    monkeypatch.setattr(data_mod, "load_dataset", fake_load_dataset)

    data_dir = tmp_path / "data"
    df = data_mod.prepare_wilddoc_subset(
        data_dir=data_dir,
        max_chart=3,
        max_doc=2,
        split="test",
        streaming=True,
    )

    # Basic shape checks
    assert len(df) == 5
    assert set(df.columns) == {"image_name", "index", "question", "answer"}

    # Check files on disk
    image_dir = data_dir / "images"
    csv_path = data_dir / "questions.csv"

    assert image_dir.is_dir()
    assert csv_path.is_file()

    # There should be 3 chart and 2 doc images, by naming convention
    chart_files = sorted(p for p in image_dir.iterdir() if p.name.startswith("chart_"))
    doc_files = sorted(p for p in image_dir.iterdir() if p.name.startswith("doc_"))

    assert len(chart_files) == 3
    assert len(doc_files) == 2

    # Make sure the CSV content matches the DataFrame returned
    import pandas as pd

    df_disk = pd.read_csv(csv_path)
    assert len(df_disk) == len(df)
    assert set(df_disk["image_name"]) == set(df["image_name"])

