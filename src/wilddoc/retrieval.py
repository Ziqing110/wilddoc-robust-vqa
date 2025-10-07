from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

import ast

import torch

Tensor = torch.Tensor


EmbeddingDict = Dict[str, Tensor]


def _normalize_embedding(x: Tensor) -> Tensor:
    """
    L2-normalize a 2D tensor of shape [N, D] or [1, D].
    """
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@dataclass
class BruteForceRetriever:
    """
    Simple brute-force retriever over image embeddings.

    This mirrors the notebook retrieval logic:
    - image_embeddings: dict mapping image_name -> embedding tensor [1, D] (already normalized).
    - retrieve() takes a pre-computed, normalized text embedding and returns top-k matches.
    """

    image_embeddings: EmbeddingDict

    def retrieve(self, text_embedding: Tensor, k: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieve the top-k most similar images to the given text embedding.

        Args:
            text_embedding: Tensor of shape [1, D] or [D].
            k: number of top items to return.

        Returns:
            List of (image_name, similarity_score) sorted by similarity descending.
        """
        if text_embedding.ndim == 1:
            text_embedding = text_embedding.unsqueeze(0)

        text_embedding = _normalize_embedding(text_embedding)

        scores: List[Tuple[str, float]] = []
        for img_name, img_emb in self.image_embeddings.items():
            if img_emb.ndim == 1:
                img_emb = img_emb.unsqueeze(0)
            img_emb = _normalize_embedding(img_emb)
            sim = float(text_embedding @ img_emb.t())
            scores.append((img_name, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        if k <= 0:
            return []
        return scores[: min(k, len(scores))]


def retrieve_topk_images(
    question: str,
    image_embeddings: EmbeddingDict,
    encode_text: Callable[[str], Tensor],
    k: int = 5,
) -> List[Tuple[str, float]]:
    """
    Convenience function mirroring the notebook's `retrieve_topk_images`.

    Instead of depending directly on CLIP here, we accept an `encode_text`
    callable that returns a text embedding tensor. This keeps the core logic
    framework-agnostic and easily testable.

    Args:
        question: Text question / query.
        image_embeddings: Mapping from image_name to image embedding tensor.
        encode_text: Callable that maps question -> embedding tensor [1, D] or [D].
        k: Number of top images to return.
    """
    retriever = BruteForceRetriever(image_embeddings=image_embeddings)
    text_emb = encode_text(question)
    return retriever.retrieve(text_emb, k=k)


def build_clip_text_encoder(model: Any, device: str) -> Callable[[str], Tensor]:
    """
    Build a text encoder callable for CLIP-style models.

    This is a thin wrapper around `clip.tokenize` and `model.encode_text`.
    It is kept separate so tests can mock or bypass CLIP entirely.
    """
    # Local import to avoid hard dependency at module import time.
    import clip  # type: ignore[import]

    def encode(text: str) -> Tensor:
        tokens = clip.tokenize([text]).to(device)
        with torch.no_grad():
            emb = model.encode_text(tokens)
        return _normalize_embedding(emb)

    return encode


def _parse_topk_names(value: Any) -> list[str]:
    """
    Parse top-k predictions into a list of image names.

    Supported formats:
    - Python list/tuple objects: ["img1", "img2"] or [("img1", 0.9), ...]
    - Stringified Python list literals.
    """
    if isinstance(value, (list, tuple)):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            return []
    else:
        return []

    out: list[str] = []
    for item in parsed:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, (list, tuple)) and item:
            out.append(str(item[0]))
    return out


def evaluate_retrieval_rows(
    rows: Iterable[dict[str, Any]],
    k: int = 5,
    gt_image_key: str = "image_name",
    topk_key: str = "topk_list",
) -> dict[str, float]:
    """
    Evaluate retrieval predictions from row records.

    Each row is expected to contain:
    - ground truth image name under `gt_image_key`
    - top-k predictions under `topk_key` (list or stringified list)

    Returns:
        Dict with top1_acc, topk_acc, total.
    """
    total = 0
    top1_correct = 0
    topk_correct = 0

    for row in rows:
        gt = str(row.get(gt_image_key, ""))
        topk_names = _parse_topk_names(row.get(topk_key, []))
        if not gt:
            continue

        total += 1
        if topk_names and topk_names[0] == gt:
            top1_correct += 1
        if gt in topk_names[:k]:
            topk_correct += 1

    if total == 0:
        return {"top1_acc": 0.0, "topk_acc": 0.0, "total": 0.0}

    return {
        "top1_acc": float(top1_correct / total),
        "topk_acc": float(topk_correct / total),
        "total": float(total),
    }


def build_index_manifest(
    rows: Iterable[dict[str, Any]],
    image_dir: str | Path,
    image_name_key: str = "image_name",
) -> dict[str, Any]:
    """
    Build a simple index manifest from question rows and local images.

    The manifest records:
    - number of QA rows
    - number of unique image names referenced by rows
    - which images exist on disk in image_dir
    - which images are missing
    """
    records = list(rows)
    names = [str(r.get(image_name_key, "")) for r in records]
    names = [n for n in names if n]
    unique_names = sorted(set(names))

    image_root = Path(image_dir)
    existing = [n for n in unique_names if (image_root / n).exists()]
    missing = [n for n in unique_names if n not in set(existing)]

    return {
        "total_rows": len(records),
        "unique_images": len(unique_names),
        "existing_images": len(existing),
        "missing_images": len(missing),
        "image_names": unique_names,
        "missing_image_names": missing,
    }


def save_index_manifest(manifest: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_index_manifest(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


