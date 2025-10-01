from collections.abc import Sequence


def compute_em(predictions: Sequence[str], references: Sequence[str]) -> float:
    """
    Compute Exact Match (EM) between predictions and references.
    """
    raise NotImplementedError


def compute_f1(predictions: Sequence[str], references: Sequence[str]) -> float:
    """
    Compute token-level F1 between predictions and references.
    """
    raise NotImplementedError

