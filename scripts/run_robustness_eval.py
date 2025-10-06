from __future__ import annotations

import argparse
import json

import pandas as pd

from wilddoc.robustness import evaluate_robustness_rows


def main() -> None:
    """
    Evaluate robustness from a prediction CSV containing:
    - answer
    - pred_answer
    - condition
    """
    parser = argparse.ArgumentParser(description="Run robustness EM/F1 evaluation from CSV.")
    parser.add_argument("--csv", required=True, help="Path to robustness prediction CSV.")
    parser.add_argument(
        "--condition-col",
        default="condition",
        help="Name of condition column in CSV.",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional output JSON path for metrics.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    report = evaluate_robustness_rows(
        df.to_dict(orient="records"),
        condition_key=args.condition_col,
    )

    print(f"Overall EM: {report['overall']['em']:.3f}")
    print(f"Overall F1: {report['overall']['f1']:.3f}")
    print("Per condition:")
    for condition, metrics in report["by_condition"].items():
        print(f"  {condition}: EM={metrics['em']:.3f}, F1={metrics['f1']:.3f}")

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

