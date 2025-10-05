from __future__ import annotations

import argparse
import json

import pandas as pd

from wilddoc.retrieval import evaluate_retrieval_rows


def main() -> None:
    """
    Evaluate retrieval accuracy from a prediction CSV.

    Required CSV columns:
    - image_name (ground-truth image name)
    - topk_list  (list or stringified list of predicted image names,
                  optionally list of tuples like [(name, score), ...])
    """
    parser = argparse.ArgumentParser(description="Run retrieval evaluation from CSV predictions.")
    parser.add_argument("--csv", required=True, help="Path to retrieval prediction CSV.")
    parser.add_argument("--k", type=int, default=5, help="K for Top-K accuracy.")
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional output JSON path for metrics.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metrics = evaluate_retrieval_rows(df.to_dict(orient="records"), k=args.k)

    print(f"Total questions: {int(metrics['total'])}")
    print(f"Top-1 Accuracy: {metrics['top1_acc']:.3f}")
    print(f"Top-{args.k} Accuracy: {metrics['topk_acc']:.3f}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

