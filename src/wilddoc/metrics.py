from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import re


def _normalize_text(s: str) -> str:
    """
    Normalize text for EM/F1 computation.

    This mirrors the notebook logic:
    - lowercase
    - strip leading/trailing whitespace
    - collapse multiple spaces into one
    """
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def exact_match(pred: str, gold: str) -> float:
    """
    Exact match between a single prediction and a single reference.
    """
    return float(_normalize_text(pred) == _normalize_text(gold))


def f1_score(pred: str, gold: str) -> float:
    """
    Token-level F1 between a single prediction and a single reference.
    """
    pred_tokens = _normalize_text(pred).split()
    gold_tokens = _normalize_text(gold).split()

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        # If both empty, treat as perfect match; otherwise 0.
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_em(predictions: Sequence[str], references: Sequence[str]) -> float:
    """
    Compute dataset-level Exact Match (EM) between predictions and references.

    Args:
        predictions: Iterable of predicted answer strings.
        references: Iterable of gold answer strings, same length as predictions.
    """
    preds = list(predictions)
    refs = list(references)
    if len(preds) != len(refs):
        raise ValueError("predictions and references must have the same length")
    if not preds:
        return 0.0

    scores = [exact_match(p, r) for p, r in zip(preds, refs)]
    return float(sum(scores) / len(scores))


def compute_f1(predictions: Sequence[str], references: Sequence[str]) -> float:
    """
    Compute dataset-level token-level F1 between predictions and references.

    Args:
        predictions: Iterable of predicted answer strings.
        references: Iterable of gold answer strings, same length as predictions.
    """
    preds = list(predictions)
    refs = list(references)
    if len(preds) != len(refs):
        raise ValueError("predictions and references must have the same length")
    if not preds:
        return 0.0

    scores = [f1_score(p, r) for p, r in zip(preds, refs)]
    return float(sum(scores) / len(scores))


