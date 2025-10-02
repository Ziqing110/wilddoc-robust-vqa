from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import os

import pandas as pd
from datasets import load_dataset


def prepare_wilddoc_subset(
    data_dir: str | os.PathLike,
    max_chart: int = 500,
    max_doc: int = 500,
    split: str = "test",
    streaming: bool = True,
) -> pd.DataFrame:
    """
    Build a curated WildDoc subset and save images + questions CSV.

    This is a refactoring of the notebook logic that:
    - Streams the WildDoc split.
    - Selects up to `max_chart` ChartQA and `max_doc` DocVQA examples.
    - Saves images under ``data_dir / \"images\"``.
    - Writes a ``questions.csv`` file with image_name, index, question, answer.

    Args:
        data_dir: Base directory where images/ and questions.csv will be written.
        max_chart: Maximum number of ChartQA examples.
        max_doc: Maximum number of DocVQA examples.
        split: Dataset split to use (default: \"test\").
        streaming: Whether to use HuggingFace streaming mode.

    Returns:
        A pandas DataFrame containing the curated subset metadata.
    """
    data_path = Path(data_dir)
    image_dir = data_path / "images"
    csv_path = data_path / "questions.csv"

    os.makedirs(image_dir, exist_ok=True)

    # Load WildDoc; we only rely on the fact it is iterable over dict-like examples.
    ds_stream: Iterable[dict[str, Any]] = load_dataset(
        "ByteDance/WildDoc", split=split, streaming=streaming
    )

    rows: list[dict[str, Any]] = []
    chart_count = doc_count = 0
    chart_seen = doc_seen = 0

    for ex in ds_stream:
        idx = ex.get("index", "")
        is_chart = isinstance(idx, str) and idx.startswith("ChartQA")

        if is_chart and chart_count < max_chart:
            chart_seen += 1
            # Sample every 3rd to mimic notebook diversity heuristic.
            if chart_seen % 3 == 0:
                img_name = f"chart_{chart_count}.jpg"
                img_path = image_dir / img_name
                image = ex.get("image")
                if image is not None and hasattr(image, "save"):
                    image.save(img_path)  # type: ignore[call-arg]

                rows.append(
                    {
                        "image_name": img_name,
                        "index": idx,
                        "question": ex.get("question", ""),
                        "answer": ex.get("answer", ""),
                    }
                )
                chart_count += 1

        elif (not is_chart) and doc_count < max_doc:
            doc_seen += 1
            if doc_seen % 3 == 0:
                img_name = f"doc_{doc_count}.jpg"
                img_path = image_dir / img_name
                image = ex.get("image")
                if image is not None and hasattr(image, "save"):
                    image.save(img_path)  # type: ignore[call-arg]

                rows.append(
                    {
                        "image_name": img_name,
                        "index": idx,
                        "question": ex.get("question", ""),
                        "answer": ex.get("answer", ""),
                    }
                )
                doc_count += 1

        if chart_count >= max_chart and doc_count >= max_doc:
            break

    df = pd.DataFrame(rows)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


