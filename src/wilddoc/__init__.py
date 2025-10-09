"""
WildDoc: Multi-Modal Document Understanding Pipeline.

This package provides:
- Data loading and preprocessing utilities.
- Multi-modal retrieval components.
- Visual Question Answering (VQA) wrappers.
- Evaluation metrics (EM/F1) and robustness tools.
"""

from .data import prepare_wilddoc_subset
from .metrics import compute_em, compute_f1, exact_match, f1_score
from .retrieval import (
    BruteForceRetriever,
    build_index_manifest,
    evaluate_retrieval_rows,
    retrieve_topk_images,
)
from .robustness import apply_degradation, evaluate_robustness_rows
from .vqa import VQAModel, evaluate_vqa_predictions

__all__ = [
    "prepare_wilddoc_subset",
    "compute_em",
    "compute_f1",
    "exact_match",
    "f1_score",
    "BruteForceRetriever",
    "retrieve_topk_images",
    "evaluate_retrieval_rows",
    "build_index_manifest",
    "VQAModel",
    "evaluate_vqa_predictions",
    "apply_degradation",
    "evaluate_robustness_rows",
]

