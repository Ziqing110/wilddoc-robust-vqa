from __future__ import annotations

from typing import Dict

import math

import torch

from wilddoc.retrieval import (
    BruteForceRetriever,
    retrieve_topk_images,
)


def _make_embedding_dict() -> Dict[str, torch.Tensor]:
    """
    Create a small, deterministic embedding dictionary for testing.

    We place three points on the 2D plane so that ranking is unambiguous.
    """
    return {
        "img_a": torch.tensor([1.0, 0.0]),
        "img_b": torch.tensor([0.0, 1.0]),
        "img_c": torch.tensor([1.0, 1.0]),
    }


def test_bruteforce_retriever_ranking():
    image_embeddings = _make_embedding_dict()
    retriever = BruteForceRetriever(image_embeddings=image_embeddings)

    # Query roughly aligned with img_c (diagonal)
    query = torch.tensor([1.0, 1.0])
    results = retriever.retrieve(query, k=3)

    names = [name for name, _ in results]
    assert names[0] == "img_c"
    # img_a and img_b should have equal similarity; we only assert that they appear.
    assert set(names[1:]) == {"img_a", "img_b"}


def test_retrieve_topk_images_uses_encoder_callable():
    image_embeddings = _make_embedding_dict()

    # Dummy encoder that always returns a fixed vector (e.g., along x-axis).
    def dummy_encode(text: str) -> torch.Tensor:
        assert isinstance(text, str)
        return torch.tensor([1.0, 0.0])

    results = retrieve_topk_images(
        question="any question",
        image_embeddings=image_embeddings,
        encode_text=dummy_encode,
        k=2,
    )

    # With query [1, 0], img_a (aligned) should come first, img_c second.
    assert [name for name, _ in results] == ["img_a", "img_c"]
    # Similarity with img_a should be highest and positive.
    assert results[0][1] > results[1][1] > 0.0
    assert math.isclose(results[0][1], 1.0, rel_tol=1e-6)

