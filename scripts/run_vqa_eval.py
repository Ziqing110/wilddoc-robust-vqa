from __future__ import annotations

import argparse
import json

import pandas as pd

from wilddoc.vqa import evaluate_vqa_predictions


def main() -> None:
    """
    Evaluate VQA predictions from a CSV with `answer` and `pred_answer`.
    """
    parser = argparse.ArgumentParser(description="Run VQA EM/F1 evaluation from CSV predictions.")
    parser.add_argument("--csv", required=True, help="Path to VQA prediction CSV.")
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional output JSON path for metrics.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    metrics = evaluate_vqa_predictions(df.to_dict(orient="records"))

    print(f"Overall EM: {metrics['em']:.3f}")
    print(f"Overall F1: {metrics['f1']:.3f}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

